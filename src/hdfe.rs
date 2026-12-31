//! Sparse High-Dimensional Fixed Effects (HDFE) Absorption.
//!
//! Absorbs arbitrary multi-way categorical fixed effects (e.g., court x year, judge cohort,
//! firm x worker) in O(M * N) per iteration with ZERO dense dummy matrix materialization.
//!
//! - 1-way FE: exact single-pass demeaning in O(N) plus exact leverage P_{F,ii} = 1 / n_{g(i)}.
//! - Multi-way FE (M >= 2): Jacobi-preconditioned Conjugate Gradient on the sparse normal
//!   equations (D' D) alpha = D' v, guaranteed monotone convergence in energy norm.

use crate::linalg::{dot, orthonormal_basis, ColMat};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct HdfeConfig {
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for HdfeConfig {
    fn default() -> Self {
        Self {
            tol: 1e-13,
            max_iter: 2000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HdfeIndexer {
    pub n: usize,
    pub n_dims: usize,
    /// Re-indexed 0..n_levels[d] group id per observation for each FE dimension d.
    pub groups: Vec<Vec<usize>>,
    /// Number of unique levels per FE dimension.
    pub n_levels: Vec<usize>,
    /// Cumulative offset into flattened parameter vector alpha.
    pub offsets: Vec<usize>,
    /// Total number of FE levels across all dimensions.
    pub total_levels: usize,
    /// Cell counts for each flattened level index.
    pub counts: Vec<f64>,
    /// Effective absorbed degrees of freedom (exact for 1-way and 2-way via connected components).
    pub absorbed_dof: usize,
    components: Vec<usize>,
}

impl HdfeIndexer {
    pub fn build(raw_fe_groups: &[Vec<usize>]) -> Self {
        let n_dims = raw_fe_groups.len();
        if n_dims == 0 {
            return Self {
                n: 0,
                n_dims: 0,
                groups: vec![],
                n_levels: vec![],
                offsets: vec![],
                total_levels: 0,
                counts: vec![],
                absorbed_dof: 0,
                components: vec![],
            };
        }
        let n = raw_fe_groups[0].len();
        for g in raw_fe_groups {
            assert_eq!(g.len(), n, "All FE columns must have length N");
        }

        let mut groups = Vec::with_capacity(n_dims);
        let mut n_levels = Vec::with_capacity(n_dims);
        let mut offsets = Vec::with_capacity(n_dims);
        let mut counts = Vec::new();
        let mut offset = 0usize;

        for raw in raw_fe_groups {
            let mut map: HashMap<usize, usize> = HashMap::new();
            let mut reidx = Vec::with_capacity(n);
            let mut local_counts: Vec<f64> = Vec::new();
            for &g in raw {
                let id = match map.get(&g) {
                    Some(&id) => id,
                    None => {
                        let id = local_counts.len();
                        map.insert(g, id);
                        local_counts.push(0.0);
                        id
                    }
                };
                local_counts[id] += 1.0;
                reidx.push(id);
            }
            let nl = local_counts.len();
            offsets.push(offset);
            n_levels.push(nl);
            offset += nl;
            counts.extend_from_slice(&local_counts);
            groups.push(reidx);
        }

        let mut components = Vec::new();
        let absorbed_dof = if n_dims == 1 {
            n_levels[0]
        } else if n_dims == 2 {
            // Exact rank = L1 + L2 - (# connected components in bipartite graph)
            let l1 = n_levels[0];
            let l2 = n_levels[1];
            let total = l1 + l2;
            let mut parent: Vec<usize> = (0..total).collect();
            fn find(parent: &mut [usize], mut x: usize) -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            }
            for i in 0..n {
                let u = groups[0][i];
                let v = l1 + groups[1][i];
                let ru = find(&mut parent, u);
                let rv = find(&mut parent, v);
                if ru != rv {
                    parent[ru] = rv;
                }
            }
            let mut comps = 0usize;
            for node in 0..total {
                if find(&mut parent, node) == node {
                    comps += 1;
                }
            }
            components = parent;
            total.saturating_sub(comps)
        } else {
            // Upper-bound DoF for M >= 3: sum(L_d) - (M - 1)
            offset.saturating_sub(n_dims - 1)
        };

        Self {
            n,
            n_dims,
            groups,
            n_levels,
            offsets,
            total_levels: offset,
            counts,
            absorbed_dof,
            components,
        }
    }

    /// Exact leverage diagonal P_{F,ii} = 1 / n_{g(i)} for 1-way FE.
    pub fn one_way_leverage(&self) -> Option<Vec<f64>> {
        if self.n_dims != 1 {
            return None;
        }
        let g = &self.groups[0];
        let mut pii = Vec::with_capacity(self.n);
        for i in 0..self.n {
            pii.push(1.0 / self.counts[g[i]]);
        }
        Some(pii)
    }

    /// Apply D' v (sum within each FE level across all dimensions).
    fn apply_dt(&self, v: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for d in 0..self.n_dims {
            let off = self.offsets[d];
            let gd = &self.groups[d];
            for i in 0..self.n {
                out[off + gd[i]] += v[i];
            }
        }
    }

    /// Apply D alpha (fitted FE value per observation).
    fn apply_d(&self, alpha: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for d in 0..self.n_dims {
            let off = self.offsets[d];
            let gd = &self.groups[d];
            for i in 0..self.n {
                out[i] += alpha[off + gd[i]];
            }
        }
    }

    /// Absorb all FE dimensions from a single vector v, returning (residual M_F v, iterations).
    pub fn absorb_vec(&self, v: &[f64], cfg: &HdfeConfig) -> (Vec<f64>, usize) {
        if self.n_dims == 0 {
            return (v.to_vec(), 0);
        }
        assert_eq!(v.len(), self.n);
        // Fast exact 1-way demeaning
        if self.n_dims == 1 {
            let nl = self.n_levels[0];
            let g = &self.groups[0];
            let mut sums = vec![0.0; nl];
            for i in 0..self.n {
                sums[g[i]] += v[i];
            }
            for l in 0..nl {
                sums[l] /= self.counts[l];
            }
            let mut resid = vec![0.0; self.n];
            for i in 0..self.n {
                resid[i] = v[i] - sums[g[i]];
            }
            return (resid, 1);
        }

        // Multi-way FE: Jacobi-preconditioned Conjugate Gradient on (D' D) alpha = D' v
        let m = self.total_levels;
        let mut rhs = vec![0.0; m];
        self.apply_dt(v, &mut rhs);

        let (mut fitted, iters) = self.solve_fitted(rhs, cfg);
        for (f, &value) in fitted.iter_mut().zip(v) {
            *f = value - *f;
        }
        (fitted, iters)
    }

    // For D = [A, B], split the projector into P_A and P_(M_A B).
    // One contrast solve per non-reference level of the smaller dimension
    // yields the dual columns of M_A B, including disconnected panels.
    fn two_way_leverage(&self, cfg: &HdfeConfig) -> Option<Vec<f64>> {
        let b = usize::from(self.n_levels[1] <= self.n_levels[0]);
        let a = 1 - b;
        let ga = &self.groups[a];
        let gb = &self.groups[b];
        let mut h: Vec<_> = ga
            .iter()
            .map(|&i| self.counts[self.offsets[a] + i].recip())
            .collect();
        let mut refs = HashMap::new();
        let mut share = vec![0.0; self.n_levels[a]];
        for j in 0..self.n_levels[b] {
            let node = self.offsets[b] + j;
            let root = *refs.entry(self.components[node]).or_insert(node);
            if node == root {
                continue;
            }
            let mut rhs = vec![0.0; self.total_levels];
            rhs[node] = 1.0;
            rhs[root] = -1.0;
            let (dual, _) = self.solve_fitted(rhs, cfg);
            share.fill(0.0);
            for i in 0..self.n {
                if gb[i] == j {
                    share[ga[i]] += 1.0;
                }
            }
            for i in 0..self.n {
                let mean = share[ga[i]] / self.counts[self.offsets[a] + ga[i]];
                let indicator = if gb[i] == j { 1.0 } else { 0.0 };
                h[i] += (indicator - mean) * dual[i];
            }
        }
        Some(h)
    }

    fn solve_fitted(&self, rhs: Vec<f64>, cfg: &HdfeConfig) -> (Vec<f64>, usize) {
        let m = self.total_levels;
        let rhs_norm = dot(&rhs, &rhs).sqrt();
        if rhs_norm <= 1e-15 {
            return (vec![0.0; self.n], 0);
        }

        let inv_diag: Vec<f64> = self
            .counts
            .iter()
            .map(|&c| if c > 0.0 { 1.0 / c } else { 0.0 })
            .collect();

        let mut alpha = vec![0.0; m];
        let mut r = rhs;
        let mut z_pre = vec![0.0; m];
        for j in 0..m {
            z_pre[j] = inv_diag[j] * r[j];
        }
        let mut p = z_pre.clone();
        let mut rz_old = dot(&r, &z_pre);
        let mut dp = vec![0.0; self.n];
        let mut ap = vec![0.0; m];

        let mut iters = 0usize;
        let target = cfg.tol * rhs_norm;

        for it in 1..=cfg.max_iter {
            iters = it;
            self.apply_d(&p, &mut dp);
            self.apply_dt(&dp, &mut ap);

            let pap = dot(&p, &ap);
            if pap <= 1e-30 {
                break;
            }
            let step = rz_old / pap;
            for j in 0..m {
                alpha[j] += step * p[j];
                r[j] -= step * ap[j];
            }
            let r_norm = dot(&r, &r).sqrt();
            if r_norm <= target {
                break;
            }
            for j in 0..m {
                z_pre[j] = inv_diag[j] * r[j];
            }
            let rz_new = dot(&r, &z_pre);
            let beta = rz_new / rz_old.max(1e-300);
            for j in 0..m {
                p[j] = z_pre[j] + beta * p[j];
            }
            rz_old = rz_new;
        }

        assert!(dot(&r, &r).sqrt() <= target, "FE solver failed to converge");
        let mut fitted = vec![0.0; self.n];
        self.apply_d(&alpha, &mut fitted);
        (fitted, iters)
    }
}

#[derive(Debug, Clone)]
pub struct HdfeResult {
    pub y_tilde: Vec<f64>,
    pub x_tilde: Vec<f64>,
    pub z_tilde: ColMat,
    pub absorbed_dof: usize,
    pub max_cg_iters: usize,
    /// Leverage diagonals P_{W,ii} when exact (dense W and up to two FE dimensions).
    pub p_w_diag: Option<Vec<f64>>,
    /// Fitted values P_W y and P_W x (available when controls/FE present).
    pub p_w_y: Vec<f64>,
    pub p_w_x: Vec<f64>,
}

/// Absorb sparse multi-way HDFE from (y, x, Z).
pub fn absorb_hdfe(
    y: &[f64],
    x: &[f64],
    z: &ColMat,
    fe_groups: &[Vec<usize>],
    cfg: &HdfeConfig,
) -> HdfeResult {
    let n = y.len();
    assert_eq!(x.len(), n);
    assert_eq!(z.nrows, n);

    if fe_groups.is_empty() {
        return HdfeResult {
            y_tilde: y.to_vec(),
            x_tilde: x.to_vec(),
            z_tilde: z.clone(),
            absorbed_dof: 0,
            max_cg_iters: 0,
            p_w_diag: Some(vec![0.0; n]),
            p_w_y: vec![0.0; n],
            p_w_x: vec![0.0; n],
        };
    }

    let idx = HdfeIndexer::build(fe_groups);
    let (y_tilde, iy) = idx.absorb_vec(y, cfg);
    let (x_tilde, ix) = idx.absorb_vec(x, cfg);
    let mut max_it = iy.max(ix);

    let mut z_tilde = ColMat::zeros(n, z.ncols);
    for k in 0..z.ncols {
        let (col_res, ik) = idx.absorb_vec(z.col(k), cfg);
        max_it = max_it.max(ik);
        if dot(&col_res, &col_res) > 1e-24 * dot(z.col(k), z.col(k)) {
            z_tilde.col_mut(k).copy_from_slice(&col_res);
        }
    }

    let mut p_w_y = vec![0.0; n];
    let mut p_w_x = vec![0.0; n];
    for i in 0..n {
        p_w_y[i] = y[i] - y_tilde[i];
        p_w_x[i] = x[i] - x_tilde[i];
    }

    HdfeResult {
        y_tilde,
        x_tilde,
        z_tilde,
        absorbed_dof: idx.absorbed_dof,
        max_cg_iters: max_it,
        p_w_diag: if idx.n_dims == 2 {
            idx.two_way_leverage(cfg)
        } else {
            idx.one_way_leverage()
        },
        p_w_y,
        p_w_x,
    }
}

/// Partial out both sparse HDFE and optional dense exogenous controls W from (y, x, Z).
/// Also computes exact P_{W+F, ii} whenever FE has at most two dimensions (orthogonal decomposition).
pub fn partial_out_controls(
    y: &[f64],
    x: &[f64],
    z: &ColMat,
    w: Option<&ColMat>,
    fe_groups: &[Vec<usize>],
    cfg: &HdfeConfig,
) -> HdfeResult {
    let n = y.len();
    let mut res = absorb_hdfe(y, x, z, fe_groups, cfg);

    let Some(w_mat) = w else {
        return res;
    };
    if w_mat.ncols == 0 {
        return res;
    }
    assert_eq!(w_mat.nrows, n);

    // First absorb HDFE from dense W so col(W_tilde) is orthogonal to col(F)
    let w_tilde = if fe_groups.is_empty() {
        w_mat.clone()
    } else {
        let idx = HdfeIndexer::build(fe_groups);
        let mut wt = ColMat::zeros(n, w_mat.ncols);
        for j in 0..w_mat.ncols {
            let (col_res, it) = idx.absorb_vec(w_mat.col(j), cfg);
            res.max_cg_iters = res.max_cg_iters.max(it);
            if dot(&col_res, &col_res) > 1e-24 * dot(w_mat.col(j), w_mat.col(j)) {
                wt.col_mut(j).copy_from_slice(&col_res);
            }
        }
        wt
    };

    let qw = orthonormal_basis(&w_tilde, 1e-10);
    let r_w = qw.ncols;
    res.absorbed_dof += r_w;

    // Project y_tilde, x_tilde, z_tilde orthogonal to Q_W
    let project_out = |v: &mut [f64]| -> Vec<f64> {
        let mut proj = vec![0.0; n];
        for j in 0..r_w {
            let qj = qw.col(j);
            let c = dot(qj, v);
            for i in 0..n {
                proj[i] += c * qj[i];
            }
        }
        for i in 0..n {
            v[i] -= proj[i];
        }
        proj
    };

    let py_w = project_out(&mut res.y_tilde);
    let px_w = project_out(&mut res.x_tilde);
    for i in 0..n {
        res.p_w_y[i] += py_w[i];
        res.p_w_x[i] += px_w[i];
    }
    for k in 0..res.z_tilde.ncols {
        let residual = res.z_tilde.col_mut(k);
        project_out(residual);
        if dot(residual, residual) <= 1e-24 * dot(z.col(k), z.col(k)) {
            residual.fill(0.0);
        }
    }

    // Update exact P_{W+F, ii} = P_{F, ii} + ||Q_W[i, :]||^2
    if let Some(ref mut pw_diag) = res.p_w_diag {
        for j in 0..r_w {
            let qj = qw.col(j);
            for i in 0..n {
                pw_diag[i] += qj[i] * qj[i];
            }
        }
    }

    res
}
