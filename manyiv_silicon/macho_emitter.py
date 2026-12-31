"""Standalone Apple Silicon ARM64 + NEON Mach-O executable emitter for `manyiv-silicon`.

Emits a self-contained 64-bit ARM64 Mach-O binary (`codesign -s -`) containing hand-assembled
L1D-cache-tiled, 4-column register-blocked NEON FP64 SIMD kernels (fmla.2d, fadd.2d, fsub.2d,
fmul.2d, fdiv.2d, faddp, fcmgt.2d, fmax.2d, dup.2d, ld1/st1) and raw Darwin syscalls (open,
read, write, close, mmap, munmap) with zero external runtime dependencies or libc calls.

Computes the full zero-(N x N) Many-IV silicon pipeline:
  1. L1D-tiled 4-col blocked Gram matrix G = Z' Z (NEON fmla.2d)
  2. Cholesky G = L L' and lower-triangular inversion L^{-1}
  3. Orthonormal basis U = Z L^{-T} (4x-unrolled NEON axpy)
  4. Leverage diagonals P_ii = ||u_i||^2 and projections Py, Px (fused NEON)
  5. OLS, 2SLS, JIVE1, JIVE2, HLIM, HFUL + exact CSHNW (2012) many-IV HC SEs
  6. Mikusheva-Sun (2022) F_JK pre-test and exact quartic Jackknife-AR coefficients
     via L1D-tiled pre-scaled triple weighted-Gram NEON Frobenius traces (O(N K^2)).
"""

from __future__ import annotations

import os
import struct
import subprocess
import uuid
from pathlib import Path

from manyiv_silicon.aarch64_asm import AArch64Asm

MAGIC_CORE = 0x4D414E5949563031  # "MANYIV01"
OUT_BYTES = 200  # 1 x u64 (elapsed_ns) + 24 x f64 scalars
TILE_SIZE = 1024  # 8 KiB per FP64 column

# Workspace scratchpad offsets (relative to x27 = ws_base)
S_Y_PTR = 0
S_X_PTR = 8
S_Z_PTR = 16
S_U_PTR = 24
S_G_PTR = 32
S_L_PTR = 40
S_LINV_PTR = 48
S_CY_PTR = 56
S_CX_PTR = 64
S_PDIAG_PTR = 72
S_PY_PTR = 80
S_PX_PTR = 88
S_W0_PTR = 96
S_W1_PTR = 104
S_W2_PTR = 112
S_XP_PTR = 120
S_PXP_PTR = 128
S_ERR_PTR = 136
S_WCR_PTR = 144
S_FULLER_C = 152
S_T0 = 160
S_T1 = 168
S_FREQ = 176
S_YY = 184
S_XY = 192
S_XX = 200
S_DYY = 208
S_DXY = 216
S_DXX = 224
S_J1_NUM = 232
S_J1_DEN = 240
S_MAX_LEV = 248
S_D00 = 256
S_D01 = 264
S_D11 = 272
S_D02 = 280
S_D12 = 288
S_D22 = 296
S_F00 = 304
S_F01 = 312
S_F11 = 320
S_F02 = 328
S_F12 = 336
S_F22 = 344
S_CY2 = 352
S_CXCY = 360
S_CX2 = 368
S_WS_SIZE = 376
S_IN_BASE = 384
S_IN_SIZE = 392
S_Q_YY = 400
S_Q_XY = 408
S_Q_XX = 416
S_BETA_HLIM = 424
S_BETA_HFUL = 432
S_H_HLIM = 440
S_H_HFUL = 448
S_TILE_T = 456
S_TILE_LEN = 464
S_TILE_OFF = 472
S_TMP_PTR = 480  # 3 * TILE_SIZE * 8 bytes (24 KB L1D scratch for pre-scaled u_r * w_m)
S_OUT_BUF = 512  # 200 bytes output + scratch at +208, +216, +224


def _emit_full_kernel() -> bytes:
    a = AArch64Asm()

    # =========================================================================
    # _main(argc=x0, argv=x1)
    # =========================================================================
    a.label("main")
    a.stp_x_pre(29, 30, 31, -16)
    a.stp_x_pre(19, 20, 31, -16)
    a.stp_x_pre(21, 22, 31, -16)
    a.stp_x_pre(23, 24, 31, -16)
    a.stp_x_pre(25, 26, 31, -16)
    a.stp_x_pre(27, 28, 31, -16)
    a.stp_d_pre(8, 9, 31, -16)
    a.stp_d_pre(10, 11, 31, -16)
    a.stp_d_pre(12, 13, 31, -16)
    a.stp_d_pre(14, 15, 31, -16)
    a.sub_imm(31, 31, 64)

    a.cmp_imm(0, 3)
    a.b_cond("ge", "args_ok")
    a.mov_imm64(0, 2)
    a.b("epilogue")

    a.label("args_ok")
    a.ldr_x(20, 1, 8)   # argv[1]
    a.ldr_x(21, 1, 16)  # argv[2]

    a.mov_reg(0, 20)
    a.mov_imm64(1, 0)
    a.mov_imm64(2, 0)
    a.mov_imm64(16, 5)  # SYS_open
    a.svc(0x80)
    a.b_cond("cc", "open_in_ok")
    a.mov_imm64(0, 3)
    a.b("epilogue")

    a.label("open_in_ok")
    a.mov_reg(22, 0)

    a.mov_reg(0, 22)
    a.mov_reg(1, 31)
    a.mov_imm64(2, 64)
    a.mov_imm64(16, 3)  # SYS_read
    a.svc(0x80)

    a.b_cond("cs", "bad_header")
    a.cmp_imm(0, 64)
    a.b_cond("ne", "bad_header")
    a.ldr_x(1, 31, 0)
    a.mov_imm64(2, MAGIC_CORE)
    a.cmp_reg(1, 2)
    a.b_cond("ne", "bad_header")
    a.ldr_x(23, 31, 8)   # N
    a.ldr_x(24, 31, 16)  # K
    a.ldr_x(25, 31, 24)  # N_pad (multiple of 8)
    a.cbz(24, "bad_header")
    a.cmp_reg(23, 24)
    a.b_cond("le", "bad_header")
    a.add_imm(1, 23, 7)
    a.lsr_imm(1, 1, 3)
    a.lsl_imm(1, 1, 3)
    a.cmp_reg(1, 25)
    a.b_cond("eq", "header_ok")
    a.label("bad_header")
    a.mov_imm64(0, 4)
    a.b("epilogue")
    a.label("header_ok")
    a.ldr_d(8, 31, 32)   # fuller_c
    a.lsl_imm(26, 25, 3)  # col_bytes = N_pad * 8

    a.add_imm(1, 24, 2)
    a.mul(1, 1, 26)
    a.add_imm(1, 1, 64)
    a.mov_reg(19, 1)  # in_size

    a.mov_imm64(0, 0)
    a.mov_reg(1, 19)
    a.mov_imm64(2, 1)
    a.mov_imm64(3, 2)
    a.mov_reg(4, 22)
    a.mov_imm64(5, 0)
    a.mov_imm64(16, 197)  # SYS_mmap
    a.svc(0x80)
    a.b_cond("cc", "mmap_in_ok")
    a.mov_imm64(0, 4)
    a.b("epilogue")

    a.label("mmap_in_ok")
    a.mov_reg(28, 0)

    a.mov_reg(0, 22)
    a.mov_imm64(16, 6)  # SYS_close
    a.svc(0x80)

    # Workspace size: 1024 + 3*TILE_SIZE*8 + (K+10)*col_bytes + 3*K*K*8 + 2*K*8 + 16384
    a.add_imm(1, 24, 10)
    a.mul(1, 1, 26)
    a.mul(2, 24, 24)
    a.lsl_imm(2, 2, 3)
    a.add_reg(1, 1, 2)
    a.add_reg(1, 1, 2)
    a.add_reg(1, 1, 2)
    a.lsl_imm(3, 24, 4)
    a.add_reg(1, 1, 3)
    a.mov_imm64(4, 16384 + 3 * TILE_SIZE * 8)
    a.add_reg(1, 1, 4)
    a.mov_reg(22, 1)

    a.mov_imm64(0, 0)
    a.mov_reg(1, 22)
    a.mov_imm64(2, 3)
    a.mov_imm64(3, 0x1002)
    a.mov_imm64(4, -1)
    a.mov_imm64(5, 0)
    a.mov_imm64(16, 197)
    a.svc(0x80)
    a.b_cond("cc", "mmap_ws_ok")
    a.mov_imm64(0, 5)
    a.b("epilogue")

    a.label("mmap_ws_ok")
    a.mov_reg(27, 0)

    a.str_x(21, 27, S_OUT_BUF + 208)
    a.str_d(8, 27, S_FULLER_C)
    a.str_x(22, 27, S_WS_SIZE)
    a.str_x(28, 27, S_IN_BASE)
    a.str_x(19, 27, S_IN_SIZE)

    a.add_imm(0, 28, 64)
    a.str_x(0, 27, S_Y_PTR)
    a.add_reg(0, 0, 26)
    a.str_x(0, 27, S_X_PTR)
    a.add_reg(0, 0, 26)
    a.str_x(0, 27, S_Z_PTR)

    # Place 24 KB L1D tile scratch at ws + 1024
    a.add_imm(0, 27, 1024)
    a.str_x(0, 27, S_TMP_PTR)
    a.mov_imm64(1, 3 * TILE_SIZE * 8)
    a.add_reg(0, 0, 1)

    a.str_x(0, 27, S_U_PTR)
    a.mul(1, 24, 26)
    a.add_reg(0, 0, 1)

    for slot in (
        S_PDIAG_PTR, S_PY_PTR, S_PX_PTR, S_W0_PTR, S_W1_PTR,
        S_W2_PTR, S_XP_PTR, S_PXP_PTR, S_ERR_PTR, S_WCR_PTR,
    ):
        a.str_x(0, 27, slot)
        a.add_reg(0, 0, 26)

    a.mul(1, 24, 24)
    a.lsl_imm(1, 1, 3)
    a.add_imm(1, 1, 63)
    a.lsr_imm(1, 1, 6)
    a.lsl_imm(1, 1, 6)
    for slot in (S_G_PTR, S_L_PTR, S_LINV_PTR):
        a.str_x(0, 27, slot)
        a.add_reg(0, 0, 1)

    a.lsl_imm(1, 24, 3)
    a.add_imm(1, 1, 63)
    a.lsr_imm(1, 1, 6)
    a.lsl_imm(1, 1, 6)
    a.str_x(0, 27, S_CY_PTR)
    a.add_reg(0, 0, 1)
    a.str_x(0, 27, S_CX_PTR)

    # =========================================================================
    # START HARDWARE TIMER
    # =========================================================================
    a.mrs_cntfrq(0)
    a.str_x(0, 27, S_FREQ)
    a.mrs_cntvct(0)
    a.str_x(0, 27, S_T0)

    # =========================================================================
    # STAGE 1: L1D-Tiled 4-Column Blocked Gram Matrix G = Z' Z (NEON fmla.2d)
    # =========================================================================
    a.mov_imm64(0, 0)
    a.str_x(0, 27, S_TILE_T)
    a.label("gram_tile_loop")
    a.ldr_x(0, 27, S_TILE_T)
    a.cmp_reg(0, 25)
    a.b_cond("ge", "gram_mirror")
    a.sub_reg(1, 25, 0)
    a.mov_imm64(2, TILE_SIZE)
    a.cmp_reg(1, 2)
    a.b_cond("le", "gram_tlen_ok")
    a.mov_reg(1, 2)
    a.label("gram_tlen_ok")
    a.str_x(1, 27, S_TILE_LEN)
    a.lsl_imm(2, 0, 3)
    a.str_x(2, 27, S_TILE_OFF)

    a.ldr_x(19, 27, S_Z_PTR)
    a.add_reg(19, 19, 2)  # Z_tile = Z_ptr + tile_off
    a.ldr_x(28, 27, S_G_PTR)

    a.mov_imm64(20, 0)  # a = 0
    a.label("gram_a_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "gram_tile_next")

    a.mov_reg(21, 20)   # b = a
    a.label("gram_b4_loop")
    a.add_imm(0, 21, 4)
    a.cmp_reg(0, 24)
    a.b_cond("gt", "gram_b1_loop")

    # 4-column blocked dot4_neon(Z[a], Z[b], Z[b+1], Z[b+2], Z[b+3], tile_len) -> d0..d3
    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)
    a.mul(1, 21, 26)
    a.add_reg(1, 19, 1)
    a.add_reg(2, 1, 26)
    a.add_reg(3, 2, 26)
    a.add_reg(4, 3, 26)
    a.ldr_x(5, 27, S_TILE_LEN)
    a.bl("dot4_neon")

    a.madd(6, 20, 24, 21)
    for k_off in range(4):
        a.ldr_d_idx(4, 28, 6)
        a.fadd_d(4, 4, k_off)
        a.str_d_idx(4, 28, 6)
        if k_off < 3:
            a.add_imm(6, 6, 1)

    a.add_imm(21, 21, 4)
    a.b("gram_b4_loop")

    a.label("gram_b1_loop")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "gram_a_next")
    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)
    a.mul(1, 21, 26)
    a.add_reg(1, 19, 1)
    a.ldr_x(2, 27, S_TILE_LEN)
    a.bl("dot_neon")
    a.madd(6, 20, 24, 21)
    a.ldr_d_idx(4, 28, 6)
    a.fadd_d(4, 4, 0)
    a.str_d_idx(4, 28, 6)
    a.add_imm(21, 21, 1)
    a.b("gram_b1_loop")

    a.label("gram_a_next")
    a.add_imm(20, 20, 1)
    a.b("gram_a_loop")

    a.label("gram_tile_next")
    a.ldr_x(0, 27, S_TILE_T)
    a.mov_imm64(1, TILE_SIZE)
    a.add_reg(0, 0, 1)
    a.str_x(0, 27, S_TILE_T)
    a.b("gram_tile_loop")

    # Mirror upper triangle of G to lower triangle
    a.label("gram_mirror")
    a.ldr_x(28, 27, S_G_PTR)
    a.mov_imm64(20, 0)
    a.label("gm_a")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "gram_done")
    a.add_imm(21, 20, 1)
    a.label("gm_b")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "gm_a_next")
    a.madd(0, 20, 24, 21)
    a.ldr_d_idx(0, 28, 0)
    a.madd(1, 21, 24, 20)
    a.str_d_idx(0, 28, 1)
    a.add_imm(21, 21, 1)
    a.b("gm_b")
    a.label("gm_a_next")
    a.add_imm(20, 20, 1)
    a.b("gm_a")
    a.label("gram_done")

    # =========================================================================
    # STAGE 2A: Cholesky G = L L'
    # =========================================================================
    a.ldr_x(19, 27, S_G_PTR)
    a.ldr_x(28, 27, S_L_PTR)
    a.mov_imm64(20, 0)
    a.label("chol_j_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "chol_done")

    a.madd(0, 20, 24, 20)
    a.ldr_d_idx(0, 19, 0)
    a.mul(1, 20, 24)
    a.mov_imm64(2, 0)
    a.label("chol_diag_p")
    a.cmp_reg(2, 20)
    a.b_cond("ge", "chol_diag_done")
    a.add_reg(3, 1, 2)
    a.ldr_d_idx(1, 28, 3)
    a.fmsub_d(0, 1, 1, 0)
    a.add_imm(2, 2, 1)
    a.b("chol_diag_p")
    a.label("chol_diag_done")

    a.mov_f64_const(2, 3, 1e-15)
    a.fmax_d(0, 0, 2)
    a.fsqrt_d(8, 0)
    a.madd(0, 20, 24, 20)
    a.str_d_idx(8, 28, 0)
    a.mov_f64_const(2, 3, 1.0)
    a.fdiv_d(9, 2, 8)

    a.add_imm(21, 20, 1)
    a.label("chol_i_loop")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "chol_j_next")
    a.madd(0, 21, 24, 20)
    a.ldr_d_idx(0, 19, 0)
    a.mul(1, 21, 24)
    a.mul(4, 20, 24)
    a.mov_imm64(2, 0)
    a.label("chol_sub_p")
    a.cmp_reg(2, 20)
    a.b_cond("ge", "chol_sub_done")
    a.add_reg(3, 1, 2)
    a.ldr_d_idx(1, 28, 3)
    a.add_reg(5, 4, 2)
    a.ldr_d_idx(2, 28, 5)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(2, 2, 1)
    a.b("chol_sub_p")
    a.label("chol_sub_done")
    a.fmul_d(0, 0, 9)
    a.madd(3, 21, 24, 20)
    a.str_d_idx(0, 28, 3)
    a.add_imm(21, 21, 1)
    a.b("chol_i_loop")

    a.label("chol_j_next")
    a.add_imm(20, 20, 1)
    a.b("chol_j_loop")
    a.label("chol_done")

    # =========================================================================
    # STAGE 2B: Invert L -> L_inv
    # =========================================================================
    a.ldr_x(19, 27, S_L_PTR)
    a.ldr_x(28, 27, S_LINV_PTR)
    a.mov_imm64(20, 0)
    a.label("linv_i_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "linv_done")

    a.madd(0, 20, 24, 20)
    a.ldr_d_idx(1, 19, 0)
    a.mov_f64_const(2, 3, 1.0)
    a.fdiv_d(8, 2, 1)
    a.str_d_idx(8, 28, 0)

    a.mov_imm64(21, 0)
    a.label("linv_j_loop")
    a.cmp_reg(21, 20)
    a.b_cond("ge", "linv_i_next")
    a.eor_16b(0, 0, 0)
    a.mul(1, 20, 24)
    a.mov_reg(2, 21)
    a.label("linv_p_loop")
    a.cmp_reg(2, 20)
    a.b_cond("ge", "linv_p_done")
    a.add_reg(3, 1, 2)
    a.ldr_d_idx(1, 19, 3)
    a.madd(4, 2, 24, 21)
    a.ldr_d_idx(2, 28, 4)
    a.fmadd_d(0, 1, 2, 0)
    a.add_imm(2, 2, 1)
    a.b("linv_p_loop")
    a.label("linv_p_done")
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 8)
    a.madd(3, 20, 24, 21)
    a.str_d_idx(0, 28, 3)
    a.add_imm(21, 21, 1)
    a.b("linv_j_loop")

    a.label("linv_i_next")
    a.add_imm(20, 20, 1)
    a.b("linv_i_loop")
    a.label("linv_done")

    # =========================================================================
    # STAGE 3: L1D-Tiled U = Z * L^{-T} (NEON 4x axpy inside 1024-row tiles)
    # =========================================================================
    a.mov_imm64(0, 0)
    a.str_x(0, 27, S_TILE_T)
    a.label("u_tile_loop")
    a.ldr_x(0, 27, S_TILE_T)
    a.cmp_reg(0, 25)
    a.b_cond("ge", "u_done")
    a.sub_reg(1, 25, 0)
    a.mov_imm64(2, TILE_SIZE)
    a.cmp_reg(1, 2)
    a.b_cond("le", "u_tlen_ok")
    a.mov_reg(1, 2)
    a.label("u_tlen_ok")
    a.str_x(1, 27, S_TILE_LEN)
    a.lsl_imm(2, 0, 3)

    a.ldr_x(19, 27, S_Z_PTR)
    a.add_reg(19, 19, 2)
    a.ldr_x(28, 27, S_U_PTR)
    a.add_reg(28, 28, 2)
    a.ldr_x(22, 27, S_LINV_PTR)

    a.mov_imm64(20, 0)
    a.label("u_j_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "u_tile_next")
    a.mov_imm64(21, 0)
    a.label("u_p_loop")
    a.cmp_reg(21, 20)
    a.b_cond("gt", "u_j_next")
    a.madd(3, 20, 24, 21)
    a.ldr_d_idx(0, 22, 3)
    a.mul(1, 20, 26)
    a.add_reg(0, 28, 1)
    a.mul(2, 21, 26)
    a.add_reg(1, 19, 2)
    a.ldr_x(2, 27, S_TILE_LEN)
    # Fuse adjacent triangular terms. Each destination cache line is read and
    # written once per pair, with the original accumulation order.
    a.cmp_reg(21, 20)
    a.b_cond("eq", "u_tail")
    a.add_imm(3, 3, 1)
    a.ldr_d_idx(1, 22, 3)
    a.dup_2d(16, 0)
    a.dup_2d(17, 1)
    a.add_reg(5, 1, 26)
    a.lsr_imm(3, 2, 3)
    a.label("u_pair")
    a.mov_reg(4, 0)
    a.ld1_2d_4_post(0, 0)
    a.ld1_2d_4_post(4, 1)
    a.ld1_2d_4_post(18, 5)
    for lane in range(4):
        a.fmla_2d(lane, 4 + lane, 16)
    for lane in range(4):
        a.fmla_2d(lane, 18 + lane, 17)
    a.st1_2d_4_post(0, 4)
    a.sub_imm(3, 3, 1)
    a.cbnz(3, "u_pair")
    a.add_imm(21, 21, 2)
    a.b("u_p_loop")
    a.label("u_tail")
    a.bl("axpy_neon")
    a.add_imm(21, 21, 1)
    a.b("u_p_loop")
    a.label("u_j_next")
    a.add_imm(20, 20, 1)
    a.b("u_j_loop")

    a.label("u_tile_next")
    a.ldr_x(0, 27, S_TILE_T)
    a.mov_imm64(1, TILE_SIZE)
    a.add_reg(0, 0, 1)
    a.str_x(0, 27, S_TILE_T)
    a.b("u_tile_loop")
    a.label("u_done")

    # =========================================================================
    # STAGE 4: cy, cx, and fused P_diag, Py, Px
    # =========================================================================
    a.ldr_x(19, 27, S_U_PTR)
    a.ldr_x(28, 27, S_CY_PTR)
    a.ldr_x(22, 27, S_CX_PTR)
    a.eor_16b(8, 8, 8)
    a.eor_16b(9, 9, 9)
    a.eor_16b(10, 10, 10)

    a.mov_imm64(20, 0)
    a.label("proj_k_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "proj_done")

    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)
    a.ldr_x(1, 27, S_Y_PTR)
    a.mov_reg(2, 25)
    a.bl("dot_neon")
    a.fmov_d(11, 0)
    a.str_d_idx(11, 28, 20)

    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)
    a.ldr_x(1, 27, S_X_PTR)
    a.mov_reg(2, 25)
    a.bl("dot_neon")
    a.fmov_d(12, 0)
    a.str_d_idx(12, 22, 20)

    a.fmadd_d(8, 11, 11, 8)
    a.fmadd_d(9, 12, 11, 9)
    a.fmadd_d(10, 12, 12, 10)

    a.dup_2d(16, 11)
    a.dup_2d(17, 12)
    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)
    a.ldr_x(1, 27, S_PDIAG_PTR)
    a.ldr_x(2, 27, S_PY_PTR)
    a.ldr_x(3, 27, S_PX_PTR)
    a.lsr_imm(4, 25, 2)

    a.label("fused_p_loop")
    a.cbz(4, "fused_p_done")
    a.ldr_q(0, 0, 0)
    a.ldr_q(1, 0, 16)
    a.add_imm(0, 0, 32)

    a.ldr_q(2, 1, 0)
    a.ldr_q(3, 1, 16)
    a.fmla_2d(2, 0, 0)
    a.fmla_2d(3, 1, 1)
    a.str_q(2, 1, 0)
    a.str_q(3, 1, 16)
    a.add_imm(1, 1, 32)

    a.ldr_q(4, 2, 0)
    a.ldr_q(5, 2, 16)
    a.fmla_2d(4, 0, 16)
    a.fmla_2d(5, 1, 16)
    a.str_q(4, 2, 0)
    a.str_q(5, 2, 16)
    a.add_imm(2, 2, 32)

    a.ldr_q(6, 3, 0)
    a.ldr_q(7, 3, 16)
    a.fmla_2d(6, 0, 17)
    a.fmla_2d(7, 1, 17)
    a.str_q(6, 3, 0)
    a.str_q(7, 3, 16)
    a.add_imm(3, 3, 32)

    a.sub_imm(4, 4, 1)
    a.b("fused_p_loop")
    a.label("fused_p_done")

    a.add_imm(20, 20, 1)
    a.b("proj_k_loop")
    a.label("proj_done")

    a.str_d(8, 27, S_CY2)
    a.str_d(9, 27, S_CXCY)
    a.str_d(10, 27, S_CX2)

    # =========================================================================
    # STAGE 5: Fused Jackknife & Cross-Fit Vector Pass
    # =========================================================================
    for r in range(8, 23):
        a.eor_16b(r, r, r)
    a.mov_f64_const(0, 0, 1.0)
    a.dup_2d(23, 0)
    a.mov_f64_const(0, 0, 1e-10)
    a.dup_2d(24, 0)

    a.ldr_x(0, 27, S_Y_PTR)
    a.ldr_x(1, 27, S_X_PTR)
    a.ldr_x(2, 27, S_PDIAG_PTR)
    a.ldr_x(3, 27, S_PY_PTR)
    a.ldr_x(4, 27, S_PX_PTR)
    a.ldr_x(5, 27, S_W0_PTR)
    a.ldr_x(6, 27, S_W1_PTR)
    a.ldr_x(7, 27, S_W2_PTR)
    a.lsr_imm(9, 25, 1)

    a.label("stage5_loop")
    a.cbz(9, "stage5_done")

    a.ld1_2d_1_post(0, 0)
    a.ld1_2d_1_post(1, 1)
    a.ld1_2d_1_post(2, 2)
    a.ld1_2d_1_post(3, 3)
    a.ld1_2d_1_post(4, 4)

    a.fmla_2d(8, 0, 0)
    a.fmla_2d(9, 1, 0)
    a.fmla_2d(10, 1, 1)
    a.fmax_2d(16, 16, 2)

    a.fmul_2d(25, 2, 0)
    a.fmla_2d(11, 25, 0)
    a.fmla_2d(12, 25, 1)
    a.fmul_2d(26, 2, 1)
    a.fmla_2d(13, 26, 1)

    a.fsub_2d(27, 23, 2)
    a.fcmgt_2d(28, 27, 24)
    a.fdiv_2d(29, 23, 27)
    a.and_16b(29, 29, 28)

    a.fsub_2d(25, 4, 26)
    a.fmul_2d(25, 25, 29)
    a.fmla_2d(14, 25, 0)
    a.fmla_2d(15, 25, 1)

    a.fsub_2d(30, 0, 3)
    a.fsub_2d(31, 1, 4)

    a.fmul_2d(25, 0, 30)
    a.fmul_2d(25, 25, 29)
    a.st1_2d_1_post(25, 5)

    a.fmul_2d(26, 0, 31)
    a.fmla_2d(26, 1, 30)
    a.fmul_2d(26, 26, 29)
    a.st1_2d_1_post(26, 6)

    a.fmul_2d(27, 1, 31)
    a.fmul_2d(27, 27, 29)
    a.st1_2d_1_post(27, 7)

    a.fmul_2d(28, 2, 2)
    a.fmul_2d(29, 28, 25)
    a.fmul_2d(30, 28, 26)
    a.fmul_2d(31, 28, 27)

    a.fmla_2d(17, 29, 25)
    a.fmla_2d(18, 29, 26)
    a.fmla_2d(19, 30, 26)
    a.fmla_2d(20, 29, 27)
    a.fmla_2d(21, 30, 27)
    a.fmla_2d(22, 31, 27)

    a.sub_imm(9, 9, 1)
    a.b("stage5_loop")
    a.label("stage5_done")

    for vreg, slot in (
        (8, S_YY), (9, S_XY), (10, S_XX),
        (11, S_DYY), (12, S_DXY), (13, S_DXX),
        (14, S_J1_NUM), (15, S_J1_DEN),
        (17, S_D00), (18, S_D01), (19, S_D11),
        (20, S_D02), (21, S_D12), (22, S_D22),
    ):
        a.faddp_d(0, vreg)
        a.str_d(0, 27, slot)
    a.fmaxp_d(0, 16)
    a.str_d(0, 27, S_MAX_LEV)

    # =========================================================================
    # STAGE 6: L1D-Tiled Pre-Scaled Triple Weighted Gram A0, A1, A2
    # Reuses dead G, L, L_inv K x K buffers! Zero extra DRAM!
    # For each 1024-row tile and each r:
    #   Pre-scale rw0 = u_r * w0, rw1 = u_r * w1, rw2 = u_r * w2 (24 KB in L1D!)
    #   Then for s = r..K-1 (in blocks of 2 or 4): pure dot_neon(rw_m, u_s)!
    # =========================================================================
    # Zero A0 (S_G_PTR), A1 (S_L_PTR), A2 (S_LINV_PTR)
    a.mul(0, 24, 24)  # K * K
    a.eor_16b(0, 0, 0)
    for slot in (S_G_PTR, S_L_PTR, S_LINV_PTR):
        a.ldr_x(1, 27, slot)
        a.mov_reg(2, 0)
        lbl_z = f"zero_a_{slot}"
        lbl_zd = f"zero_a_done_{slot}"
        a.label(lbl_z)
        a.cbz(2, lbl_zd)
        a.sub_imm(2, 2, 1)
        a.str_d_idx(0, 1, 2)
        a.b(lbl_z)
        a.label(lbl_zd)

    a.mov_imm64(0, 0)
    a.str_x(0, 27, S_TILE_T)
    a.label("wg3_tile_loop")
    a.ldr_x(0, 27, S_TILE_T)
    a.cmp_reg(0, 25)
    a.b_cond("ge", "wg3_frob_reduce")
    a.sub_reg(1, 25, 0)
    a.mov_imm64(2, TILE_SIZE)
    a.cmp_reg(1, 2)
    a.b_cond("le", "wg3_tlen_ok")
    a.mov_reg(1, 2)
    a.label("wg3_tlen_ok")
    a.str_x(1, 27, S_TILE_LEN)
    a.lsl_imm(2, 0, 3)
    a.str_x(2, 27, S_TILE_OFF)

    a.ldr_x(19, 27, S_U_PTR)
    a.add_reg(19, 19, 2)  # U_tile
    a.ldr_x(28, 27, S_TMP_PTR)  # rw0 = tmp, rw1 = tmp + 8192, rw2 = tmp + 16384

    a.mov_imm64(20, 0)  # r = 0
    a.label("wg3_r_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "wg3_tile_next")

    # Pre-scale rw0 = u_r * w0, rw1 = u_r * w1, rw2 = u_r * w2 for current tile (8 doubles/iter!)
    a.mul(0, 20, 26)
    a.add_reg(0, 19, 0)  # u_r_tile
    a.ldr_x(6, 27, S_TILE_OFF)
    a.ldr_x(1, 27, S_W0_PTR); a.add_reg(1, 1, 6)
    a.ldr_x(2, 27, S_W1_PTR); a.add_reg(2, 2, 6)
    a.ldr_x(3, 27, S_W2_PTR); a.add_reg(3, 3, 6)
    a.mov_reg(4, 28)
    a.mov_imm64(7, TILE_SIZE * 8)
    a.add_reg(5, 4, 7)
    a.add_reg(6, 5, 7)
    a.ldr_x(7, 27, S_TILE_LEN)
    a.lsr_imm(7, 7, 2)  # tile_len / 4
    a.label("prescale3_loop")
    a.cbz(7, "prescale3_done")
    a.ldr_q(0, 0, 0); a.ldr_q(1, 0, 16); a.add_imm(0, 0, 32)
    a.ldr_q(2, 1, 0); a.ldr_q(3, 1, 16); a.add_imm(1, 1, 32)
    a.fmul_2d(2, 0, 2); a.fmul_2d(3, 1, 3)
    a.str_q(2, 4, 0); a.str_q(3, 4, 16); a.add_imm(4, 4, 32)
    a.ldr_q(4, 2, 0); a.ldr_q(5, 2, 16); a.add_imm(2, 2, 32)
    a.fmul_2d(4, 0, 4); a.fmul_2d(5, 1, 5)
    a.str_q(4, 5, 0); a.str_q(5, 5, 16); a.add_imm(5, 5, 32)
    a.ldr_q(6, 3, 0); a.ldr_q(7, 3, 16); a.add_imm(3, 3, 32)
    a.fmul_2d(6, 0, 6); a.fmul_2d(7, 1, 7)
    a.str_q(6, 6, 0); a.str_q(7, 6, 16); a.add_imm(6, 6, 32)
    a.sub_imm(7, 7, 1)
    a.b("prescale3_loop")
    a.label("prescale3_done")

    # Inner loop over s = r..K-1 using 2-column fused dot (u_s0, u_s1 vs rw0, rw1, rw2 -> 6 fmla per step!)
    a.mov_reg(21, 20)
    a.label("wg3_s2_loop")
    a.add_imm(0, 21, 2)
    a.cmp_reg(0, 24)
    a.b_cond("gt", "wg3_s1_loop")

    a.mul(0, 21, 26)
    a.add_reg(0, 19, 0)       # u_s0
    a.add_reg(1, 0, 26)       # u_s1
    a.mov_reg(2, 28)          # rw0
    a.mov_imm64(6, TILE_SIZE * 8)
    a.add_reg(3, 2, 6)        # rw1
    a.add_reg(4, 3, 6)        # rw2
    a.ldr_x(5, 27, S_TILE_LEN)
    a.bl("dot2x3_neon")       # returns (d0=s0*rw0, d1=s0*rw1, d2=s0*rw2, d3=s1*rw0, d4=s1*rw1, d5=s1*rw2)

    a.madd(6, 20, 24, 21)
    a.add_imm(7, 6, 1)
    for d_s0, d_s1, slot in ((0, 3, S_G_PTR), (1, 4, S_L_PTR), (2, 5, S_LINV_PTR)):
        a.ldr_x(8, 27, slot)
        a.ldr_d_idx(6, 8, 6); a.fadd_d(6, 6, d_s0); a.str_d_idx(6, 8, 6)
        a.ldr_d_idx(7, 8, 7); a.fadd_d(7, 7, d_s1); a.str_d_idx(7, 8, 7)

    a.add_imm(21, 21, 2)
    a.b("wg3_s2_loop")

    a.label("wg3_s1_loop")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "wg3_r_next")
    a.mul(0, 21, 26)
    a.add_reg(0, 19, 0)
    a.mov_reg(1, 28)
    a.mov_imm64(6, TILE_SIZE * 8)
    a.add_reg(2, 1, 6)
    a.add_reg(3, 2, 6)
    a.ldr_x(4, 27, S_TILE_LEN)
    a.bl("dot1x3_neon")       # returns (d0, d1, d2)
    a.madd(6, 20, 24, 21)
    for d_s0, slot in ((0, S_G_PTR), (1, S_L_PTR), (2, S_LINV_PTR)):
        a.ldr_x(8, 27, slot)
        a.ldr_d_idx(6, 8, 6); a.fadd_d(6, 6, d_s0); a.str_d_idx(6, 8, 6)
    a.add_imm(21, 21, 1)
    a.b("wg3_s1_loop")

    a.label("wg3_r_next")
    a.add_imm(20, 20, 1)
    a.b("wg3_r_loop")

    a.label("wg3_tile_next")
    a.ldr_x(0, 27, S_TILE_T)
    a.mov_imm64(1, TILE_SIZE)
    a.add_reg(0, 0, 1)
    a.str_x(0, 27, S_TILE_T)
    a.b("wg3_tile_loop")

    # Reduce upper triangles of A0, A1, A2 -> F00..F22
    a.label("wg3_frob_reduce")
    for r in range(8, 14):
        a.eor_16b(r, r, r)  # d8=f00, d9=f01, d10=f11, d11=f02, d12=f12, d13=f22
    a.ldr_x(19, 27, S_G_PTR)
    a.ldr_x(28, 27, S_L_PTR)
    a.ldr_x(22, 27, S_LINV_PTR)

    a.mov_imm64(20, 0)
    a.label("fr_r")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "fr_done")
    a.mov_reg(21, 20)
    a.label("fr_s")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "fr_r_next")
    a.madd(0, 20, 24, 21)
    a.ldr_d_idx(0, 19, 0)  # a0
    a.ldr_d_idx(1, 28, 0)  # a1
    a.ldr_d_idx(2, 22, 0)  # a2
    a.cmp_reg(20, 21)
    a.b_cond("eq", "fr_diag")
    a.mov_f64_const(3, 1, 2.0)
    a.b("fr_acc")
    a.label("fr_diag")
    a.mov_f64_const(3, 1, 1.0)
    a.label("fr_acc")
    a.fmul_d(4, 3, 0)
    a.fmul_d(5, 3, 1)
    a.fmul_d(6, 3, 2)
    a.fmadd_d(8, 4, 0, 8)
    a.fmadd_d(9, 4, 1, 9)
    a.fmadd_d(10, 5, 1, 10)
    a.fmadd_d(11, 4, 2, 11)
    a.fmadd_d(12, 5, 2, 12)
    a.fmadd_d(13, 6, 2, 13)
    a.add_imm(21, 21, 1)
    a.b("fr_s")
    a.label("fr_r_next")
    a.add_imm(20, 20, 1)
    a.b("fr_r")
    a.label("fr_done")

    for dreg, slot in ((8, S_F00), (9, S_F01), (10, S_F11), (11, S_F02), (12, S_F12), (13, S_F22)):
        a.str_d(dreg, 27, slot)

    # =========================================================================
    # STAGE 7: Estimators, F_JK, Quartic AR & CSHNW SEs
    # =========================================================================
    out_base = S_OUT_BUF + 8

    a.ldr_d(0, 27, S_XY)
    a.ldr_d(1, 27, S_XX)
    a.fdiv_d(2, 0, 1)
    a.str_d(2, 27, out_base + 0 * 8)

    a.ldr_d(0, 27, S_CXCY)
    a.ldr_d(1, 27, S_CX2)
    a.fdiv_d(2, 0, 1)
    a.str_d(2, 27, out_base + 1 * 8)

    a.ldr_d(0, 27, S_J1_NUM)
    a.ldr_d(1, 27, S_J1_DEN)
    a.fdiv_d(2, 0, 1)
    a.str_d(2, 27, out_base + 2 * 8)

    a.ldr_d(0, 27, S_CY2)
    a.ldr_d(1, 27, S_DYY)
    a.fsub_d(8, 0, 1)
    a.str_d(8, 27, S_Q_YY)
    a.str_d(8, 27, out_base + 10 * 8)

    a.ldr_d(0, 27, S_CXCY)
    a.ldr_d(1, 27, S_DXY)
    a.fsub_d(9, 0, 1)
    a.str_d(9, 27, S_Q_XY)
    a.str_d(9, 27, out_base + 11 * 8)

    a.ldr_d(0, 27, S_CX2)
    a.ldr_d(1, 27, S_DXX)
    a.fsub_d(10, 0, 1)
    a.str_d(10, 27, S_Q_XX)
    a.str_d(10, 27, out_base + 12 * 8)

    a.fdiv_d(2, 9, 10)
    a.str_d(2, 27, out_base + 3 * 8)

    a.ldr_d(11, 27, S_YY)
    a.ldr_d(12, 27, S_XY)
    a.ldr_d(13, 27, S_XX)

    a.fmul_d(0, 11, 13)
    a.fmsub_d(0, 12, 12, 0)

    a.fmul_d(1, 11, 10)
    a.fmadd_d(1, 13, 8, 1)
    a.fmul_d(2, 12, 9)
    a.fsub_d(1, 1, 2)
    a.fsub_d(1, 1, 2)
    a.fneg_d(1, 1)

    a.fmul_d(2, 8, 10)
    a.fmsub_d(2, 9, 9, 2)

    a.fmul_d(3, 1, 1)
    a.mov_f64_const(4, 0, 4.0)
    a.fmul_d(5, 4, 0)
    a.fmsub_d(3, 5, 2, 3)
    a.eor_16b(4, 4, 4)
    a.fmax_d(3, 3, 4)
    a.fsqrt_d(3, 3)
    a.fneg_d(4, 1)
    a.fsub_d(4, 4, 3)
    a.fadd_d(5, 0, 0)
    a.fdiv_d(14, 4, 5)
    a.str_d(14, 27, out_base + 6 * 8)

    a.fmsub_d(0, 14, 13, 10)
    a.fmsub_d(1, 14, 12, 9)
    a.fdiv_d(2, 1, 0)
    a.str_d(2, 27, S_BETA_HLIM)
    a.str_d(0, 27, S_H_HLIM)
    a.str_d(2, 27, out_base + 4 * 8)

    a.mov_f64_const(3, 0, 1.0)
    a.fsub_d(4, 3, 14)
    a.ldr_d(5, 27, S_FULLER_C)
    a.fmul_d(4, 4, 5)
    a.scvtf_d_x(6, 23)
    a.fdiv_d(4, 4, 6)
    a.fsub_d(5, 14, 4)
    a.fsub_d(6, 3, 4)
    a.fdiv_d(15, 5, 6)
    a.str_d(15, 27, out_base + 7 * 8)

    a.fmsub_d(0, 15, 13, 10)
    a.fmsub_d(1, 15, 12, 9)
    a.fdiv_d(2, 1, 0)
    a.str_d(2, 27, S_BETA_HFUL)
    a.str_d(0, 27, S_H_HFUL)
    a.str_d(2, 27, out_base + 5 * 8)

    a.scvtf_d_x(11, 24)
    a.fsqrt_d(12, 11)
    a.mov_f64_const(0, 0, 1.0)
    a.fdiv_d(13, 0, 12)
    a.mov_f64_const(1, 0, 2.0)
    a.fdiv_d(14, 1, 11)

    a.fmul_d(0, 8, 13)
    a.str_d(0, 27, out_base + 13 * 8)
    a.fmul_d(0, 9, 13)
    a.fadd_d(0, 0, 0)
    a.fneg_d(0, 0)
    a.str_d(0, 27, out_base + 14 * 8)
    a.fmul_d(0, 10, 13)
    a.str_d(0, 27, out_base + 15 * 8)

    a.ldr_d(0, 27, S_F00); a.ldr_d(1, 27, S_D00); a.fsub_d(0, 0, 1); a.fmul_d(0, 0, 14)
    a.str_d(0, 27, out_base + 16 * 8)

    a.ldr_d(0, 27, S_F01); a.ldr_d(1, 27, S_D01); a.fsub_d(0, 0, 1); a.fmul_d(0, 0, 14)
    a.fadd_d(0, 0, 0); a.fneg_d(0, 0)
    a.str_d(0, 27, out_base + 17 * 8)

    a.ldr_d(0, 27, S_F11); a.ldr_d(1, 27, S_D11); a.fsub_d(0, 0, 1)
    a.ldr_d(2, 27, S_F02); a.ldr_d(3, 27, S_D02); a.fsub_d(2, 2, 3)
    a.fadd_d(0, 0, 2); a.fadd_d(0, 0, 2); a.fmul_d(0, 0, 14)
    a.str_d(0, 27, out_base + 18 * 8)

    a.ldr_d(0, 27, S_F12); a.ldr_d(1, 27, S_D12); a.fsub_d(0, 0, 1); a.fmul_d(0, 0, 14)
    a.fadd_d(0, 0, 0); a.fneg_d(0, 0)
    a.str_d(0, 27, out_base + 19 * 8)

    a.ldr_d(0, 27, S_F22); a.ldr_d(1, 27, S_D22); a.fsub_d(0, 0, 1); a.fmul_d(15, 0, 14)
    a.str_d(15, 27, out_base + 20 * 8)
    a.str_d(15, 27, out_base + 9 * 8)

    a.fmul_d(0, 11, 15); a.fsqrt_d(0, 0); a.fdiv_d(1, 10, 0)
    a.str_d(1, 27, out_base + 8 * 8)

    a.ldr_d(0, 27, S_MAX_LEV)
    a.str_d(0, 27, out_base + 21 * 8)

    a.ldr_d(0, 27, S_BETA_HLIM); a.ldr_d(1, 27, S_H_HLIM)
    a.bl("compute_cshnw_se")
    a.str_d(0, 27, out_base + 22 * 8)

    a.ldr_d(0, 27, S_BETA_HFUL); a.ldr_d(1, 27, S_H_HFUL)
    a.bl("compute_cshnw_se")
    a.str_d(0, 27, out_base + 23 * 8)

    # =========================================================================
    # STOP HARDWARE TIMER & WRITE 200-BYTE OUTPUT
    # =========================================================================
    a.mrs_cntvct(0)
    a.ldr_x(1, 27, S_T0)
    a.sub_reg(0, 0, 1)
    # Convert ticks using the user-visible counter frequency, which can
    # differ from the Darwin timebase. FCVTZS x0,d0 truncates to nanoseconds.
    a.ldr_x(1, 27, S_FREQ)
    a.scvtf_d_x(0, 0)
    a.scvtf_d_x(1, 1)
    a.mov_f64_const(2, 2, 1e9)
    a.fdiv_d(2, 2, 1)
    a.fmul_d(0, 0, 2)
    a.emit(0x9E780000)
    a.str_x(0, 27, S_OUT_BUF)

    a.ldr_x(0, 27, S_OUT_BUF + 208)
    a.mov_imm64(1, 0x601)
    a.mov_imm64(2, 0o644)
    a.mov_imm64(16, 5)
    a.svc(0x80)
    a.b_cond("cc", "open_out_ok")
    a.mov_imm64(0, 6)
    a.b("epilogue")

    a.label("open_out_ok")
    a.mov_reg(19, 0)
    a.add_imm(1, 27, S_OUT_BUF)
    a.mov_imm64(2, OUT_BYTES)
    a.mov_imm64(16, 4)
    a.svc(0x80)
    a.b_cond("cs", "write_error")
    a.cmp_imm(0, OUT_BYTES)
    a.b_cond("eq", "write_ok")
    a.label("write_error")
    a.mov_imm64(0, 7)
    a.b("epilogue")
    a.label("write_ok")

    a.mov_reg(0, 19)
    a.mov_imm64(16, 6)
    a.svc(0x80)

    a.ldr_x(0, 27, S_IN_BASE)
    a.ldr_x(1, 27, S_IN_SIZE)
    a.mov_imm64(16, 73)
    a.svc(0x80)

    a.mov_reg(0, 27)
    a.ldr_x(1, 27, S_WS_SIZE)
    a.mov_imm64(16, 73)
    a.svc(0x80)

    a.mov_imm64(0, 0)
    a.label("epilogue")
    a.add_imm(31, 31, 64)
    a.ldp_d_post(14, 15, 31, 16)
    a.ldp_d_post(12, 13, 31, 16)
    a.ldp_d_post(10, 11, 31, 16)
    a.ldp_d_post(8, 9, 31, 16)
    a.ldp_x_post(27, 28, 31, 16)
    a.ldp_x_post(25, 26, 31, 16)
    a.ldp_x_post(23, 24, 31, 16)
    a.ldp_x_post(21, 22, 31, 16)
    a.ldp_x_post(19, 20, 31, 16)
    a.ldp_x_post(29, 30, 31, 16)
    a.ret()

    # =========================================================================
    # SUBROUTINE: dot_neon(x0=a, x1=b, x2=n_pad) -> d0
    # 4x-unrolled NEON FP64 dot product (8 doubles/iter). Only uses caller-saved v0..v7, v16..v19.
    # =========================================================================
    a.label("dot_neon")
    a.eor_16b(0, 0, 0); a.eor_16b(1, 1, 1); a.eor_16b(2, 2, 2); a.eor_16b(3, 3, 3)
    a.lsr_imm(3, 2, 3)
    a.label("dot_neon_loop")
    a.ld1_2d_4_post(4, 0)
    a.ld1_2d_4_post(16, 1)
    a.fmla_2d(0, 4, 16); a.fmla_2d(1, 5, 17); a.fmla_2d(2, 6, 18); a.fmla_2d(3, 7, 19)
    a.sub_imm(3, 3, 1)
    a.cbnz(3, "dot_neon_loop")
    a.label("dot_neon_done")
    a.fadd_2d(0, 0, 1); a.fadd_2d(2, 2, 3); a.fadd_2d(0, 0, 2); a.faddp_d(0, 0)
    a.ret()

    # =========================================================================
    # SUBROUTINE: dot4_neon(x0=a, x1=b0, x2=b1, x3=b2, x4=b3, x5=len) -> (d0, d1, d2, d3)
    # 4-column register-blocked NEON FP64 dot product (8 accumulators v0..v7, 4 doubles/iter).
    # Only uses caller-saved v0..v7, v16..v25.
    # =========================================================================
    a.label("dot4_neon")
    for r in range(8):
        a.eor_16b(r, r, r)
    a.lsr_imm(6, 5, 2)  # len / 4
    a.label("dot4_loop")
    a.ldr_q(16, 0, 0); a.ldr_q(17, 0, 16); a.add_imm(0, 0, 32)
    a.ldr_q(18, 1, 0); a.ldr_q(19, 1, 16); a.add_imm(1, 1, 32)
    a.fmla_2d(0, 16, 18); a.fmla_2d(1, 17, 19)
    a.ldr_q(20, 2, 0); a.ldr_q(21, 2, 16); a.add_imm(2, 2, 32)
    a.fmla_2d(2, 16, 20); a.fmla_2d(3, 17, 21)
    a.ldr_q(22, 3, 0); a.ldr_q(23, 3, 16); a.add_imm(3, 3, 32)
    a.fmla_2d(4, 16, 22); a.fmla_2d(5, 17, 23)
    a.ldr_q(24, 4, 0); a.ldr_q(25, 4, 16); a.add_imm(4, 4, 32)
    a.fmla_2d(6, 16, 24); a.fmla_2d(7, 17, 25)
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "dot4_loop")
    a.label("dot4_done")
    a.fadd_2d(0, 0, 1); a.faddp_d(0, 0)
    a.fadd_2d(2, 2, 3); a.faddp_d(1, 2)
    a.fadd_2d(4, 4, 5); a.faddp_d(2, 4)
    a.fadd_2d(6, 6, 7); a.faddp_d(3, 6)
    a.ret()

    # =========================================================================
    # SUBROUTINE: dot2x3_neon(x0=s0, x1=s1, x2=rw0, x3=rw1, x4=rw2, x5=len) -> d0..d5
    # 2x3 register-blocked NEON FP64 micro-kernel: 6 FMAs per 5 loads!
    # Uses caller-saved v0..v5 (accumulators) and v16..v27 (loads + 2nd accumulators).
    # =========================================================================
    a.label("dot2x3_neon")
    for r in (0, 1, 2, 3, 4, 5, 22, 23, 24, 25, 26, 27):
        a.eor_16b(r, r, r)
    a.lsr_imm(6, 5, 2)  # len / 4
    a.label("d2x3_loop")
    # Load s0 (v16, v17), s1 (v18, v19)
    a.ldr_q(16, 0, 0); a.ldr_q(17, 0, 16); a.add_imm(0, 0, 32)
    a.ldr_q(18, 1, 0); a.ldr_q(19, 1, 16); a.add_imm(1, 1, 32)
    # rw0 (v20, v21)
    a.ldr_q(20, 2, 0); a.ldr_q(21, 2, 16); a.add_imm(2, 2, 32)
    a.fmla_2d(0, 16, 20); a.fmla_2d(22, 17, 21)
    a.fmla_2d(3, 18, 20); a.fmla_2d(25, 19, 21)
    # rw1 (v20, v21)
    a.ldr_q(20, 3, 0); a.ldr_q(21, 3, 16); a.add_imm(3, 3, 32)
    a.fmla_2d(1, 16, 20); a.fmla_2d(23, 17, 21)
    a.fmla_2d(4, 18, 20); a.fmla_2d(26, 19, 21)
    # rw2 (v20, v21)
    a.ldr_q(20, 4, 0); a.ldr_q(21, 4, 16); a.add_imm(4, 4, 32)
    a.fmla_2d(2, 16, 20); a.fmla_2d(24, 17, 21)
    a.fmla_2d(5, 18, 20); a.fmla_2d(27, 19, 21)
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "d2x3_loop")
    a.label("d2x3_done")
    for idx in range(6):
        a.fadd_2d(idx, idx, 22 + idx)
        a.faddp_d(idx, idx)
    a.ret()

    # =========================================================================
    # SUBROUTINE: dot1x3_neon(x0=s0, x1=rw0, x2=rw1, x3=rw2, x4=len) -> d0, d1, d2
    # =========================================================================
    a.label("dot1x3_neon")
    for r in range(6):
        a.eor_16b(r, r, r)
    a.lsr_imm(5, 4, 2)
    a.label("d1x3_loop")
    a.ldr_q(16, 0, 0); a.ldr_q(17, 0, 16); a.add_imm(0, 0, 32)
    a.ldr_q(18, 1, 0); a.ldr_q(19, 1, 16); a.add_imm(1, 1, 32)
    a.fmla_2d(0, 16, 18); a.fmla_2d(1, 17, 19)
    a.ldr_q(20, 2, 0); a.ldr_q(21, 2, 16); a.add_imm(2, 2, 32)
    a.fmla_2d(2, 16, 20); a.fmla_2d(3, 17, 21)
    a.ldr_q(22, 3, 0); a.ldr_q(23, 3, 16); a.add_imm(3, 3, 32)
    a.fmla_2d(4, 16, 22); a.fmla_2d(5, 17, 23)
    a.sub_imm(5, 5, 1)
    a.cbnz(5, "d1x3_loop")
    a.label("d1x3_done")
    a.fadd_2d(0, 0, 1); a.faddp_d(0, 0)
    a.fadd_2d(2, 2, 3); a.faddp_d(1, 2)
    a.fadd_2d(4, 4, 5); a.faddp_d(2, 4)
    a.ret()

    # =========================================================================
    # SUBROUTINE: axpy_neon(x0=dst, x1=src, x2=len, d0=alpha)
    # =========================================================================
    a.label("axpy_neon")
    a.dup_2d(16, 0)
    a.lsr_imm(3, 2, 3)
    a.label("axpy_neon_loop")
    a.mov_reg(4, 0)
    a.ld1_2d_4_post(0, 0)
    a.ld1_2d_4_post(4, 1)
    a.fmla_2d(0, 4, 16); a.fmla_2d(1, 5, 16); a.fmla_2d(2, 6, 16); a.fmla_2d(3, 7, 16)
    a.st1_2d_4_post(0, 4)
    a.sub_imm(3, 3, 1)
    a.cbnz(3, "axpy_neon_loop")
    a.label("axpy_neon_done")
    a.ret()

    # =========================================================================
    # SUBROUTINE: compute_cshnw_se(d0=beta, d1=denom_h) -> d0
    # Uses L1D-tiled pre-scaled 4-column blocked dot4_neon for ||U' diag(w_cross) U||_F^2!
    # =========================================================================
    a.label("compute_cshnw_se")
    a.stp_x_pre(29, 30, 31, -16)
    a.stp_x_pre(19, 20, 31, -16)
    a.stp_x_pre(21, 22, 31, -16)
    a.stp_x_pre(27, 28, 31, -16)
    a.stp_d_pre(8, 9, 31, -16)
    a.stp_d_pre(10, 11, 31, -16)

    a.fmov_d(8, 0)   # beta
    a.fmov_d(9, 1)   # denom_h

    # Pass 1: e = y - beta * x
    a.dup_2d(16, 8)
    a.eor_16b(17, 17, 17); a.eor_16b(18, 18, 18)
    a.ldr_x(0, 27, S_Y_PTR); a.ldr_x(1, 27, S_X_PTR); a.ldr_x(2, 27, S_ERR_PTR)
    a.lsr_imm(3, 25, 1)
    a.label("cshnw_p1")
    a.cbz(3, "cshnw_p1_done")
    a.ld1_2d_1_post(0, 0); a.ld1_2d_1_post(1, 1)
    a.fmul_2d(2, 16, 1); a.fsub_2d(2, 0, 2); a.st1_2d_1_post(2, 2)
    a.fmla_2d(17, 2, 2); a.fmla_2d(18, 1, 2)
    a.sub_imm(3, 3, 1)
    a.b("cshnw_p1")
    a.label("cshnw_p1_done")
    a.faddp_d(0, 17); a.faddp_d(1, 18); a.fdiv_d(10, 1, 0)

    # Pass 2: x_perp = x - gamma * e, w_cross = e * x_perp, zero px_perp
    a.dup_2d(16, 10)
    a.eor_16b(19, 19, 19)
    a.ldr_x(0, 27, S_X_PTR); a.ldr_x(1, 27, S_ERR_PTR)
    a.ldr_x(2, 27, S_XP_PTR); a.ldr_x(3, 27, S_WCR_PTR); a.ldr_x(4, 27, S_PXP_PTR)
    a.lsr_imm(5, 25, 1)
    a.label("cshnw_p2")
    a.cbz(5, "cshnw_p2_done")
    a.ld1_2d_1_post(0, 0); a.ld1_2d_1_post(1, 1)
    a.fmul_2d(2, 16, 1); a.fsub_2d(2, 0, 2); a.st1_2d_1_post(2, 2)
    a.fmul_2d(3, 1, 2); a.st1_2d_1_post(3, 3)
    a.st1_2d_1_post(19, 4)
    a.sub_imm(5, 5, 1)
    a.b("cshnw_p2")
    a.label("cshnw_p2_done")

    # Pass 3: px_perp = U (U' x_perp)
    a.ldr_x(19, 27, S_U_PTR)
    a.mov_imm64(20, 0)
    a.label("cshnw_proj")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "cshnw_proj_done")
    a.mul(0, 20, 26); a.add_reg(0, 19, 0)
    a.ldr_x(1, 27, S_XP_PTR); a.mov_reg(2, 25)
    a.bl("dot_neon")
    a.ldr_x(0, 27, S_PXP_PTR)
    a.mul(1, 20, 26); a.add_reg(1, 19, 1); a.mov_reg(2, 25)
    a.bl("axpy_neon")
    a.add_imm(20, 20, 1)
    a.b("cshnw_proj")
    a.label("cshnw_proj_done")

    # Pass 4: term1 & diag2
    a.eor_16b(17, 17, 17); a.eor_16b(18, 18, 18)
    a.ldr_x(0, 27, S_PXP_PTR); a.ldr_x(1, 27, S_PDIAG_PTR)
    a.ldr_x(2, 27, S_XP_PTR); a.ldr_x(3, 27, S_ERR_PTR); a.ldr_x(4, 27, S_WCR_PTR)
    a.lsr_imm(5, 25, 1)
    a.label("cshnw_p4")
    a.cbz(5, "cshnw_p4_done")
    a.ld1_2d_1_post(0, 0); a.ld1_2d_1_post(1, 1); a.ld1_2d_1_post(2, 2)
    a.ld1_2d_1_post(3, 3); a.ld1_2d_1_post(4, 4)
    a.fmul_2d(5, 1, 2); a.fsub_2d(5, 0, 5); a.fmul_2d(5, 5, 3); a.fmla_2d(17, 5, 5)
    a.fmul_2d(6, 1, 4); a.fmla_2d(18, 6, 6)
    a.sub_imm(5, 5, 1)
    a.b("cshnw_p4")
    a.label("cshnw_p4_done")
    a.faddp_d(10, 17); a.faddp_d(11, 18)
    a.str_d(10, 27, S_OUT_BUF + 216)
    a.str_d(11, 27, S_OUT_BUF + 224)

    # Pass 5: L1D-tiled 4-col blocked A_cr = U' diag(w_cross) U (reusing S_G_PTR!)
    a.mul(0, 24, 24)
    a.eor_16b(0, 0, 0)
    a.ldr_x(1, 27, S_G_PTR)
    a.label("cshnw_zero_g")
    a.cbz(0, "cshnw_zero_g_done")
    a.sub_imm(0, 0, 1)
    a.str_d_idx(0, 1, 0)
    a.b("cshnw_zero_g")
    a.label("cshnw_zero_g_done")

    a.mov_imm64(0, 0)
    a.str_x(0, 27, S_TILE_T)
    a.label("cshnw_tile_loop")
    a.ldr_x(0, 27, S_TILE_T)
    a.cmp_reg(0, 25)
    a.b_cond("ge", "cshnw_frob_reduce")
    a.sub_reg(1, 25, 0)
    a.mov_imm64(2, TILE_SIZE)
    a.cmp_reg(1, 2)
    a.b_cond("le", "cshnw_tlen_ok")
    a.mov_reg(1, 2)
    a.label("cshnw_tlen_ok")
    a.str_x(1, 27, S_TILE_LEN)
    a.lsl_imm(2, 0, 3)
    a.str_x(2, 27, S_TILE_OFF)

    a.ldr_x(19, 27, S_U_PTR); a.add_reg(19, 19, 2)
    a.ldr_x(28, 27, S_G_PTR)
    a.ldr_x(22, 27, S_TMP_PTR)  # rw buffer (8 KB L1D)

    a.mov_imm64(20, 0)  # r = 0
    a.label("cshnw_r_loop")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "cshnw_tile_next")

    # Pre-scale rw = u_r * w_cross for current tile
    a.mul(0, 20, 26); a.add_reg(0, 19, 0)
    a.ldr_x(3, 27, S_TILE_OFF)
    a.ldr_x(1, 27, S_WCR_PTR); a.add_reg(1, 1, 3)
    a.mov_reg(2, 22)
    a.ldr_x(4, 27, S_TILE_LEN); a.lsr_imm(4, 4, 2)
    a.label("cshnw_ps_loop")
    a.cbz(4, "cshnw_ps_done")
    a.ldr_q(0, 0, 0); a.ldr_q(1, 0, 16); a.add_imm(0, 0, 32)
    a.ldr_q(2, 1, 0); a.ldr_q(3, 1, 16); a.add_imm(1, 1, 32)
    a.fmul_2d(0, 0, 2); a.fmul_2d(1, 1, 3)
    a.str_q(0, 2, 0); a.str_q(1, 2, 16); a.add_imm(2, 2, 32)
    a.sub_imm(4, 4, 1)
    a.b("cshnw_ps_loop")
    a.label("cshnw_ps_done")

    # 4-col blocked dot4_neon(rw, u_s0..u_s3)
    a.mov_reg(21, 20)
    a.label("cshnw_s4_loop")
    a.add_imm(0, 21, 4)
    a.cmp_reg(0, 24)
    a.b_cond("gt", "cshnw_s1_loop")
    a.mov_reg(0, 22)
    a.mul(1, 21, 26); a.add_reg(1, 19, 1)
    a.add_reg(2, 1, 26); a.add_reg(3, 2, 26); a.add_reg(4, 3, 26)
    a.ldr_x(5, 27, S_TILE_LEN)
    a.bl("dot4_neon")
    a.madd(6, 20, 24, 21)
    for k_off in range(4):
        a.ldr_d_idx(4, 28, 6); a.fadd_d(4, 4, k_off); a.str_d_idx(4, 28, 6)
        if k_off < 3:
            a.add_imm(6, 6, 1)
    a.add_imm(21, 21, 4)
    a.b("cshnw_s4_loop")

    a.label("cshnw_s1_loop")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "cshnw_r_next")
    a.mov_reg(0, 22)
    a.mul(1, 21, 26); a.add_reg(1, 19, 1)
    a.ldr_x(2, 27, S_TILE_LEN)
    a.bl("dot_neon")
    a.madd(6, 20, 24, 21)
    a.ldr_d_idx(4, 28, 6); a.fadd_d(4, 4, 0); a.str_d_idx(4, 28, 6)
    a.add_imm(21, 21, 1)
    a.b("cshnw_s1_loop")

    a.label("cshnw_r_next")
    a.add_imm(20, 20, 1)
    a.b("cshnw_r_loop")

    a.label("cshnw_tile_next")
    a.ldr_x(0, 27, S_TILE_T)
    a.mov_imm64(1, TILE_SIZE)
    a.add_reg(0, 0, 1)
    a.str_x(0, 27, S_TILE_T)
    a.b("cshnw_tile_loop")

    # Frobenius norm squared of upper triangle of A_cr (S_G_PTR)
    a.label("cshnw_frob_reduce")
    a.eor_16b(10, 10, 10)
    a.ldr_x(28, 27, S_G_PTR)
    a.mov_imm64(20, 0)
    a.label("cf_r")
    a.cmp_reg(20, 24)
    a.b_cond("ge", "cshnw_frob_done")
    a.mov_reg(21, 20)
    a.label("cf_s")
    a.cmp_reg(21, 24)
    a.b_cond("ge", "cf_r_next")
    a.madd(0, 20, 24, 21)
    a.ldr_d_idx(0, 28, 0)
    a.fmul_d(0, 0, 0)
    a.cmp_reg(20, 21)
    a.b_cond("eq", "cf_diag")
    a.fadd_d(0, 0, 0)
    a.label("cf_diag")
    a.fadd_d(10, 10, 0)
    a.add_imm(21, 21, 1)
    a.b("cf_s")
    a.label("cf_r_next")
    a.add_imm(20, 20, 1)
    a.b("cf_r")
    a.label("cshnw_frob_done")

    a.ldr_d(0, 27, S_OUT_BUF + 216)
    a.ldr_d(1, 27, S_OUT_BUF + 224)
    a.fsub_d(2, 10, 1)
    a.fadd_d(2, 0, 2)
    a.mov_f64_const(3, 0, 0.1)
    a.fmul_d(3, 0, 3)
    a.fmax_d(2, 2, 3)
    a.eor_16b(3, 3, 3)
    a.fmax_d(2, 2, 3)
    a.fsqrt_d(2, 2)
    a.fabs_d(3, 9)
    a.fdiv_d(0, 2, 3)

    a.ldp_d_post(10, 11, 31, 16)
    a.ldp_d_post(8, 9, 31, 16)
    a.ldp_x_post(27, 28, 31, 16)
    a.ldp_x_post(21, 22, 31, 16)
    a.ldp_x_post(19, 20, 31, 16)
    a.ldp_x_post(29, 30, 31, 16)
    a.ret()

    return a.finalize()


def emit_macho_executable(out_path: str | Path, sign: bool = True) -> Path:
    """Emit and ad-hoc codesign the standalone Apple Silicon ARM64+NEON Mach-O executable."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    code = _emit_full_kernel()
    page = 0x4000
    code_off = 0x1000
    text_size = ((code_off + len(code) + page - 1) // page) * page
    le_data = b"\x00" * 16

    seg_pz = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0
    )
    seg_txt = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72 + 80, b"__TEXT", 0x100000000, text_size, 0, text_size, 5, 5, 1, 0,
    )
    sec_txt = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", 0x100000000 + code_off, len(code),
        code_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    seg_le = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT", 0x100000000 + text_size, page, text_size, len(le_data),
        1, 1, 0, 0,
    )

    dyld_name = b"/usr/lib/dyld\x00"
    dyld_pad = (8 - ((12 + len(dyld_name)) % 8)) % 8
    lc_dyld = struct.pack("<III", 0xE, 12 + len(dyld_name) + dyld_pad, 12) + dyld_name + b"\x00" * dyld_pad

    lib_name = b"/usr/lib/libSystem.B.dylib\x00"
    lib_pad = (8 - ((24 + len(lib_name)) % 8)) % 8
    lc_dylib = (
        struct.pack("<IIIIII", 0xC, 24 + len(lib_name) + lib_pad, 24, 2, 0x054F0000, 0x00010000)
        + lib_name
        + b"\x00" * lib_pad
    )

    lc_main = struct.pack("<IIQQ", 0x80000028, 24, code_off, 0)
    lc_bv = struct.pack("<IIIIII", 0x32, 24, 1, 0x000F0000, 0x000F0000, 0)
    lc_uuid = struct.pack("<II16s", 0x1B, 24, uuid.uuid4().bytes)
    lc_sym = struct.pack("<IIIIII", 0x2, 24, text_size, 0, text_size, 0)
    lc_dysym = struct.pack("<II18I", 0xB, 80, *([0] * 18))
    lc_exp = struct.pack("<IIII", 0x80000033, 16, text_size, 8)

    cmds = (
        seg_pz + seg_txt + sec_txt + seg_le
        + lc_exp + lc_sym + lc_dysym + lc_dyld
        + lc_uuid + lc_bv + lc_main + lc_dylib
    )
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 11, len(cmds), 0x00200085, 0)
    assert len(hdr) + len(cmds) <= code_off, "Load commands overflowed code_off"

    blob = (
        hdr
        + cmds
        + b"\x00" * (code_off - len(hdr) - len(cmds))
        + code
        + b"\x00" * (text_size - code_off - len(code))
        + le_data
    )

    out_path.write_bytes(blob)
    os.chmod(out_path, 0o755)
    if sign:
        subprocess.run(["codesign", "-s", "-", "-f", str(out_path)], check=True, capture_output=True)
    return out_path
