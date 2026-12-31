"""Minimal, exact ARM64 + NEON FP64 machine-code assembler for Apple Silicon Mach-O emission.

Encodes real AArch64 scalar and NEON Advanced SIMD instructions (fmla.2d, fadd.2d, fsub.2d,
fmul.2d, fdiv.2d, faddp, fcmgt.2d, dup.2d, ld1/st1, fmadd, fmsub, fsqrt, mrs cntvct_el0,
and Darwin svc #0x80 syscalls) directly to 32-bit little-endian instruction words.
"""

from __future__ import annotations

import struct


COND_CODES = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


class AArch64Asm:
    """Two-pass label-resolving ARM64 + NEON FP64 instruction emitter."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []  # (idx, kind, label, extra)

    def pc(self) -> int:
        return len(self.words)

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words)

    def finalize(self) -> bytes:
        for idx, kind, name, extra in self.fixups:
            if name not in self.labels:
                raise KeyError(f"Undefined label: {name}")
            diff = self.labels[name] - idx  # in instructions
            if kind == "b":
                assert -(1 << 25) <= diff < (1 << 25), f"b out of range: {diff}"
                self.words[idx] = 0x14000000 | (diff & 0x03FFFFFF)
            elif kind == "bl":
                assert -(1 << 25) <= diff < (1 << 25), f"bl out of range: {diff}"
                self.words[idx] = 0x94000000 | (diff & 0x03FFFFFF)
            elif kind == "b_cond":
                assert -(1 << 18) <= diff < (1 << 18), f"b.cond out of range: {diff}"
                self.words[idx] = 0x54000000 | ((diff & 0x7FFFF) << 5) | extra
            elif kind == "cbz":
                assert -(1 << 18) <= diff < (1 << 18), f"cbz out of range: {diff}"
                self.words[idx] = 0xB4000000 | ((diff & 0x7FFFF) << 5) | extra
            elif kind == "cbnz":
                assert -(1 << 18) <= diff < (1 << 18), f"cbnz out of range: {diff}"
                self.words[idx] = 0xB5000000 | ((diff & 0x7FFFF) << 5) | extra
            else:
                raise ValueError(f"Unknown fixup kind: {kind}")
        return struct.pack(f"<{len(self.words)}I", *self.words)

    # --- Control flow & system ---

    def b(self, label: str) -> None:
        self.fixups.append((len(self.words), "b", label, 0))
        self.emit(0)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.words), "bl", label, 0))
        self.emit(0)

    def b_cond(self, cond: str, label: str) -> None:
        self.fixups.append((len(self.words), "b_cond", label, COND_CODES[cond]))
        self.emit(0)

    def cbz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.words), "cbz", label, rt & 31))
        self.emit(0)

    def cbnz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.words), "cbnz", label, rt & 31))
        self.emit(0)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def mrs_cntvct(self, rt: int) -> None:
        """mrs Xt, cntvct_el0 (Apple Silicon hardware virtual counter)."""
        self.emit(0xD53BE040 | (rt & 31))

    def mrs_cntfrq(self, rt: int) -> None:
        """mrs Xt, cntfrq_el0."""
        self.emit(0xD53BE000 | (rt & 31))

    # --- Integer ALU & moves ---

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert hw in (0, 1, 2, 3)
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert hw in (0, 1, 2, 3)
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert hw in (0, 1, 2, 3)
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31))

    def mov_imm64(self, rd: int, val: int) -> None:
        uval = val & 0xFFFFFFFFFFFFFFFF
        if val < 0 and (~uval & 0xFFFFFFFFFFFFFFFF) <= 0xFFFF:
            self.movn(rd, (~uval) & 0xFFFF, 0)
            return
        self.movz(rd, uval & 0xFFFF, 0)
        for sh in (16, 32, 48):
            chunk = (uval >> sh) & 0xFFFF
            if chunk != 0:
                self.movk(rd, chunk, sh)

    def mov_f64_const(self, dd: int, xtmp: int, val: float) -> None:
        bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
        self.mov_imm64(xtmp, bits)
        self.fmov_d_x(dd, xtmp)

    def mov_reg(self, rd: int, rm: int) -> None:
        if rd == 31 or rm == 31:
            # SP move uses add rd, rm, #0
            self.add_imm(rd, rm, 0)
        else:
            # orr rd, xzr, rm
            self.emit(0xAA0003E0 | ((rm & 31) << 16) | (rd & 31))

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31))

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31))

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | ((rm & 31) << 16) | (lsl << 10) | ((rn & 31) << 5) | (rd & 31))

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | ((rm & 31) << 16) | (lsl << 10) | ((rn & 31) << 5) | (rd & 31))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        """mul rd, rn, rm  (madd rd, rn, rm, xzr)."""
        self.emit(0x9B007C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | ((rn & 31) << 5) | (rd & 31))

    def cmp_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | ((rm & 31) << 16) | ((rn & 31) << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF100001F | (imm12 << 10) | ((rn & 31) << 5))

    # --- Memory load/store (scalar X and D) ---

    def ldr_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | ((rn & 31) << 5) | (rt & 31))

    def str_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | ((rn & 31) << 5) | (rt & 31))

    def ldr_d(self, dt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | ((rn & 31) << 5) | (dt & 31))

    def str_d(self, dt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | ((rn & 31) << 5) | (dt & 31))

    def ldr_d_idx(self, dt: int, rn: int, rm: int) -> None:
        """ldr dt, [rn, rm, lsl #3]."""
        self.emit(0xFC607800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (dt & 31))

    def str_d_idx(self, dt: int, rn: int, rm: int) -> None:
        """str dt, [rn, rm, lsl #3]."""
        self.emit(0xFC207800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (dt & 31))

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31))

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31))

    def stp_d_pre(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(0x6D800000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31))

    def ldp_d_post(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(0x6CC00000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31))

    # --- Scalar FP64 ---

    def fmov_d_x(self, dd: int, xn: int) -> None:
        self.emit(0x9E670000 | ((xn & 31) << 5) | (dd & 31))

    def fmov_x_d(self, xd: int, dn: int) -> None:
        self.emit(0x9E660000 | ((dn & 31) << 5) | (xd & 31))

    def fmov_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E604000 | ((dn & 31) << 5) | (dd & 31))

    def scvtf_d_x(self, dd: int, xn: int) -> None:
        self.emit(0x9E620000 | ((xn & 31) << 5) | (dd & 31))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31))

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """dd = da + dn * dm."""
        self.emit(0x1F400000 | ((dm & 31) << 16) | ((da & 31) << 10) | ((dn & 31) << 5) | (dd & 31))

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """dd = da - dn * dm."""
        self.emit(0x1F408000 | ((dm & 31) << 16) | ((da & 31) << 10) | ((dn & 31) << 5) | (dd & 31))

    def fsqrt_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E61C000 | ((dn & 31) << 5) | (dd & 31))

    def fneg_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E614000 | ((dn & 31) << 5) | (dd & 31))

    def fabs_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E60C000 | ((dn & 31) << 5) | (dd & 31))

    def fmax_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E604800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | ((dm & 31) << 16) | ((dn & 31) << 5))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | ((dn & 31) << 5))

    # --- NEON Advanced SIMD FP64 (128-bit v0.2d .. v31.2d) ---

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def dup_2d(self, vd: int, vn: int) -> None:
        """dup vd.2d, vn.d[0] — broadcast FP64 lane 0 to both lanes."""
        self.emit(0x4E080400 | ((vn & 31) << 5) | (vd & 31))

    def ld1_2d_1_post(self, vt: int, rn: int) -> None:
        """ld1 {vt.2d}, [rn], #16."""
        self.emit(0x4CDF7C00 | ((rn & 31) << 5) | (vt & 31))

    def ld1_2d_4_post(self, vt: int, rn: int) -> None:
        """ld1 {vt.2d, vt+1.2d, vt+2.2d, vt+3.2d}, [rn], #64."""
        self.emit(0x4CDF2C00 | ((rn & 31) << 5) | (vt & 31))

    def st1_2d_1_post(self, vt: int, rn: int) -> None:
        """st1 {vt.2d}, [rn], #16."""
        self.emit(0x4C9F7C00 | ((rn & 31) << 5) | (vt & 31))

    def st1_2d_4_post(self, vt: int, rn: int) -> None:
        """st1 {vt.2d, vt+1.2d, vt+2.2d, vt+3.2d}, [rn], #64."""
        self.emit(0x4C9F2C00 | ((rn & 31) << 5) | (vt & 31))

    def ldr_q(self, qt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) < 4096
        self.emit(0x3DC00000 | ((byte_off // 16) << 10) | ((rn & 31) << 5) | (qt & 31))

    def str_q(self, qt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) < 4096
        self.emit(0x3D800000 | ((byte_off // 16) << 10) | ((rn & 31) << 5) | (qt & 31))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        """fmla vd.2d, vn.2d, vm.2d."""
        self.emit(0x4E60CC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        """fadd vd.2d, vn.2d, vm.2d."""
        self.emit(0x4E60D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        """fsub vd.2d, vn.2d, vm.2d."""
        self.emit(0x4EE0D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        """fmul vd.2d, vn.2d, vm.2d."""
        self.emit(0x6E60DC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        """fdiv vd.2d, vn.2d, vm.2d."""
        self.emit(0x6E60FC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        """fmax vd.2d, vn.2d, vm.2d."""
        self.emit(0x4E60F400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))

    def fmaxp_d(self, dd: int, vn: int) -> None:
        """fmaxp dd, vn.2d — horizontal pairwise max."""
        self.emit(0x7E70F800 | ((vn & 31) << 5) | (dd & 31))

    def faddp_d(self, dd: int, vn: int) -> None:
        """faddp dd, vn.2d — horizontal pairwise sum of two FP64 lanes."""
        self.emit(0x7E70D800 | ((vn & 31) << 5) | (dd & 31))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        """fcmgt vd.2d, vn.2d, vm.2d — 64-bit all-ones mask where vn > vm."""
        self.emit(0x6EE0E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
