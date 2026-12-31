//! Standalone CLI for `manyiv-silicon` (zero external dependencies).
//!
//! Subcommands:
//!   manyiv-cli bench-bin <input.bin> <output.bin>
//!     Reads binary Many-IV dataset (same format as Apple Silicon NEON Mach-O kernel),
//!     runs core kernel (Gram, Cholesky, P_ii, OLS, 2SLS, JIVE1, JIVE2, HLIM, HFUL, F_JK,
//!     exact quartic Jackknife-AR), and writes binary result + elapsed nanoseconds.
//!
//!   manyiv-cli full-json <input.bin>
//!     Reads extended binary dataset (with optional controls W and HDFE groups) and prints
//!     JSON summary covering OLS, 2SLS, JIVE1, JIVE2, IJIVE, UJIVE, HLIM, HFUL, F_JK,
//!     Jackknife AR confidence sets, BCCH Lasso-IV / Post-Lasso-IV, and Ridge-JK-IV.

use manyiv_silicon::{
    bcch_lasso_iv, fit_all_core, jackknife_ar_inversion, mikusheva_sun_f_jk, ridge_jackknife_iv,
    ArTopology, ColMat, HdfeConfig, HfulConfig, LassoIvConfig,
};
use std::env;
use std::fs::File;
use std::io::{Read, Write};
use std::time::Instant;

const MAGIC_CORE: u64 = 0x4D414E5949563031; // "MANYIV01"
const MAGIC_EXT: u64 = 0x4D414E5949563032; // "MANYIV02"

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_f64_slice(buf: &[u8], off: usize, count: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(count);
    for i in 0..count {
        v.push(read_f64_le(buf, off + i * 8));
    }
    v
}

fn run_bench_bin(in_path: &str, out_path: &str) {
    let mut f = File::open(in_path).expect("failed to open input binary");
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).expect("failed to read input");

    let magic = read_u64_le(&bytes, 0);
    assert_eq!(magic, MAGIC_CORE, "Invalid binary magic");
    let n = read_u64_le(&bytes, 8) as usize;
    let k = read_u64_le(&bytes, 16) as usize;
    let n_pad = read_u64_le(&bytes, 24) as usize;
    let fuller_c = read_f64_le(&bytes, 32);

    let mut off = 64usize;
    let y_padded = read_f64_slice(&bytes, off, n_pad);
    off += n_pad * 8;
    let x_padded = read_f64_slice(&bytes, off, n_pad);
    off += n_pad * 8;
    let mut z_data = Vec::with_capacity(n * k);
    for col in 0..k {
        let col_off = off + col * n_pad * 8;
        for i in 0..n {
            z_data.push(read_f64_le(&bytes, col_off + i * 8));
        }
    }
    let y = &y_padded[..n];
    let x = &x_padded[..n];
    let z = ColMat::from_col_major(n, k, z_data);

    let t0 = Instant::now();
    let core = fit_all_core(
        y,
        x,
        &z,
        None,
        &[],
        HfulConfig { fuller_c },
        &HdfeConfig::default(),
    );
    let fjk = mikusheva_sun_f_jk(&core.basis, &core.x_tilde, 0);
    let ar = jackknife_ar_inversion(&core.basis, &core.y_tilde, &core.x_tilde, 0.05);
    let elapsed_ns = t0.elapsed().as_nanos() as u64;

    // Emit exact 200-byte binary output matching NEON Mach-O kernel layout:
    // 0: elapsed_ns (u64)
    // 1..25: 24 f64 scalars
    let vals: [f64; 24] = [
        core.ols.beta,
        core.tsls.beta,
        core.jive1.beta,
        core.jive2.beta,
        core.hlim.beta,
        core.hful.beta,
        core.hlim.aux_alpha.unwrap_or(0.0),
        core.hful.aux_alpha.unwrap_or(0.0),
        fjk.f_jk,
        fjk.upsilon_hat,
        core.basis.q_yy,
        core.basis.q_xy,
        core.basis.q_xx,
        ar.q_coeffs[0],
        ar.q_coeffs[1],
        ar.q_coeffs[2],
        ar.phi_coeffs[0],
        ar.phi_coeffs[1],
        ar.phi_coeffs[2],
        ar.phi_coeffs[3],
        ar.phi_coeffs[4],
        core.basis.max_leverage,
        core.hlim.se,
        core.hful.se,
    ];

    let mut out = File::create(out_path).expect("failed to create output binary");
    out.write_all(&elapsed_ns.to_le_bytes()).unwrap();
    for v in vals {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{:.16e}", v)
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "\"Infinity\"".to_string()
        } else {
            "\"-Infinity\"".to_string()
        }
    } else {
        "null".to_string()
    }
}

fn fmt_topo(t: ArTopology) -> &'static str {
    match t {
        ArTopology::Bounded => "bounded",
        ArTopology::DisjointUnbounded => "disjoint_unbounded",
        ArTopology::UnboundedAll => "unbounded_all",
        ArTopology::Empty => "empty",
    }
}

fn run_full_json(in_path: &str) {
    let mut f = File::open(in_path).expect("failed to open input binary");
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).expect("failed to read input");

    let magic = read_u64_le(&bytes, 0);
    assert_eq!(magic, MAGIC_EXT, "Invalid extended binary magic");
    let n = read_u64_le(&bytes, 8) as usize;
    let k = read_u64_le(&bytes, 16) as usize;
    let l = read_u64_le(&bytes, 24) as usize;
    let n_fe = read_u64_le(&bytes, 32) as usize;
    let fuller_c = read_f64_le(&bytes, 40);
    let alpha = read_f64_le(&bytes, 48);

    let mut off = 64usize;
    let y = read_f64_slice(&bytes, off, n);
    off += n * 8;
    let x = read_f64_slice(&bytes, off, n);
    off += n * 8;
    let z_data = read_f64_slice(&bytes, off, n * k);
    off += n * k * 8;
    let z = ColMat::from_col_major(n, k, z_data);

    let w = if l > 0 {
        let w_data = read_f64_slice(&bytes, off, n * l);
        off += n * l * 8;
        Some(ColMat::from_col_major(n, l, w_data))
    } else {
        None
    };

    let mut fe_groups = Vec::with_capacity(n_fe);
    for _ in 0..n_fe {
        let mut g = Vec::with_capacity(n);
        for i in 0..n {
            g.push(read_u64_le(&bytes, off + i * 8) as usize);
        }
        off += n * 8;
        fe_groups.push(g);
    }

    let t0 = Instant::now();
    let core = fit_all_core(
        &y,
        &x,
        &z,
        w.as_ref(),
        &fe_groups,
        HfulConfig { fuller_c },
        &HdfeConfig::default(),
    );
    let fjk = mikusheva_sun_f_jk(&core.basis, &core.x_tilde, core.absorbed_dof);
    let ar = jackknife_ar_inversion(&core.basis, &core.y_tilde, &core.x_tilde, alpha);
    let lasso = bcch_lasso_iv(
        &core.y_tilde,
        &core.x_tilde,
        &core.z_tilde,
        &LassoIvConfig::default(),
    );
    let ridge = ridge_jackknife_iv(&core.y_tilde, &core.x_tilde, &core.z_tilde);
    let elapsed_ns = t0.elapsed().as_nanos() as u64;

    let ivs_1s: Vec<String> = ar
        .cs_one_sided
        .intervals
        .iter()
        .map(|iv| format!("[{}, {}]", fmt_f64(iv.low), fmt_f64(iv.high)))
        .collect();
    let ivs_2s: Vec<String> = ar
        .cs_two_sided
        .intervals
        .iter()
        .map(|iv| format!("[{}, {}]", fmt_f64(iv.low), fmt_f64(iv.high)))
        .collect();
    let sel_str: Vec<String> = lasso
        .selected_indices
        .iter()
        .map(|idx| idx.to_string())
        .collect();

    println!("{{");
    println!("  \"n\": {},", core.n);
    println!("  \"k_eff\": {},", core.k_eff);
    println!("  \"absorbed_dof\": {},", core.absorbed_dof);
    println!("  \"elapsed_ns\": {},", elapsed_ns);
    println!("  \"n_singleton_leverage\": {},", core.basis.n_singleton_leverage);
    println!("  \"max_leverage\": {},", fmt_f64(core.max_leverage));
    println!("  \"ols\": {{\"beta\": {}, \"se\": {}}},", fmt_f64(core.ols.beta), fmt_f64(core.ols.se));
    println!("  \"tsls\": {{\"beta\": {}, \"se\": {}}},", fmt_f64(core.tsls.beta), fmt_f64(core.tsls.se));
    println!("  \"jive1\": {{\"beta\": {}, \"se\": {}, \"se_ehw\": {}}},", fmt_f64(core.jive1.beta), fmt_f64(core.jive1.se), fmt_f64(core.jive1.se_ehw));
    println!("  \"jive2\": {{\"beta\": {}, \"se\": {}, \"se_ehw\": {}}},", fmt_f64(core.jive2.beta), fmt_f64(core.jive2.se), fmt_f64(core.jive2.se_ehw));
    println!("  \"ijive\": {{\"beta\": {}, \"se\": {}, \"se_ehw\": {}}},", fmt_f64(core.ijive.beta), fmt_f64(core.ijive.se), fmt_f64(core.ijive.se_ehw));
    println!("  \"ujive\": {{\"beta\": {}, \"se\": {}, \"se_ehw\": {}}},", fmt_f64(core.ujive.beta), fmt_f64(core.ujive.se), fmt_f64(core.ujive.se_ehw));
    println!("  \"hlim\": {{\"beta\": {}, \"se\": {}, \"alpha\": {}}},", fmt_f64(core.hlim.beta), fmt_f64(core.hlim.se), fmt_f64(core.hlim.aux_alpha.unwrap_or(0.0)));
    println!("  \"hful\": {{\"beta\": {}, \"se\": {}, \"alpha\": {}}},", fmt_f64(core.hful.beta), fmt_f64(core.hful.se), fmt_f64(core.hful.aux_alpha.unwrap_or(0.0)));
    println!("  \"f_jk\": {{\"f_jk\": {}, \"upsilon_hat\": {}, \"f_classic\": {}, \"strong_for_jive_wald\": {}}},", fmt_f64(fjk.f_jk), fmt_f64(fjk.upsilon_hat), fmt_f64(fjk.f_classic), fjk.strong_for_jive_wald);
    println!("  \"ar_jk\": {{");
    println!("    \"q_coeffs\": [{}, {}, {}],", fmt_f64(ar.q_coeffs[0]), fmt_f64(ar.q_coeffs[1]), fmt_f64(ar.q_coeffs[2]));
    println!("    \"phi_coeffs\": [{}, {}, {}, {}, {}],", fmt_f64(ar.phi_coeffs[0]), fmt_f64(ar.phi_coeffs[1]), fmt_f64(ar.phi_coeffs[2]), fmt_f64(ar.phi_coeffs[3]), fmt_f64(ar.phi_coeffs[4]));
    println!("    \"one_sided_topology\": \"{}\",", fmt_topo(ar.cs_one_sided.topology));
    println!("    \"one_sided_intervals\": [{}],", ivs_1s.join(", "));
    println!("    \"two_sided_topology\": \"{}\",", fmt_topo(ar.cs_two_sided.topology));
    println!("    \"two_sided_intervals\": [{}]", ivs_2s.join(", "));
    println!("  }},");
    println!("  \"lasso_iv\": {{\"bcch_iters\": {}, \"pi_lasso\": [{}], \"p_value_lasso\": {}, \"p_value_post_lasso\": {}, \"beta_post_lasso\": {}, \"se_post_lasso\": {}, \"beta_lasso\": {}, \"se_lasso\": {}, \"lambda\": {}, \"f_selected\": {}, \"selected_indices\": [{}]}},", lasso.bcch_iters, lasso.pi_lasso.iter().map(|&v| fmt_f64(v)).collect::<Vec<_>>().join(", "), fmt_f64(lasso.p_value_lasso), fmt_f64(lasso.p_value_post_lasso), fmt_f64(lasso.beta_post_lasso), fmt_f64(lasso.se_post_lasso), fmt_f64(lasso.beta_lasso), fmt_f64(lasso.se_lasso), fmt_f64(lasso.lambda), fmt_f64(lasso.f_selected), sel_str.join(", "));
    println!("  \"ridge_iv\": {{\"min_loo_press\": {}, \"p_value_ridge_jk\": {}, \"beta_ridge_jk\": {}, \"se_ridge_jk\": {}, \"beta_ridge_plugin\": {}, \"lambda_opt\": {}, \"effective_df\": {}}}", fmt_f64(ridge.min_loo_press), fmt_f64(ridge.p_value_ridge_jk), fmt_f64(ridge.beta_ridge_jk), fmt_f64(ridge.se_ridge_jk), fmt_f64(ridge.beta_ridge_plugin), fmt_f64(ridge.lambda_opt), fmt_f64(ridge.effective_df));
    println!("}}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage:");
        eprintln!("  {} bench-bin <input.bin> <output.bin>", args[0]);
        eprintln!("  {} full-json <input.bin>", args[0]);
        std::process::exit(2);
    }
    match args[1].as_str() {
        "bench-bin" => {
            if args.len() != 4 {
                eprintln!("bench-bin requires <input.bin> <output.bin>");
                std::process::exit(2);
            }
            run_bench_bin(&args[2], &args[3]);
        }
        "full-json" => {
            run_full_json(&args[2]);
        }
        other => {
            eprintln!("Unknown command: {}", other);
            std::process::exit(2);
        }
    }
}
