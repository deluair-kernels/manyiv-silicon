"""Complete-case file interface and scalar regression sandwich inference."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .engine import _orthonormal_basis, fit_manyiv

METHODS = ("HC0", "HC1", "HC2", "HC3", "CRV1", "CRV2", "CRV3", "HAC", "bootstrap")


def _components(y, x, z, w):
    q = _orthonormal_basis(w)
    design = np.column_stack((y, x, z))
    residual = design - q @ (q.T @ design)
    y, x, z = residual[:, 0], residual[:, 1], residual[:, 2:]
    z[:, np.linalg.norm(z, axis=0) <= 1e-12 * np.linalg.norm(design[:, 2:], axis=0)] = 0
    u = _orthonormal_basis(z)
    px = u @ (u.T @ x)
    if (
        np.linalg.norm(px) <= 1e-13 * np.linalg.norm(design[:, 1])
        or len(y) <= q.shape[1] + u.shape[1]
    ):
        raise ValueError("Unidentified or saturated first stage")
    return q, y, x, px


def iv_inference(
    y, x, z, w=None, *, method="HC1", clusters=None, lags=0, draws=999, seed=0
):
    """OLS and 2SLS SEs. W must include any desired intercept. HAC uses input order."""
    if method not in METHODS:
        raise ValueError("Unknown covariance method")
    y, x = (np.asarray(v, dtype=float).ravel() for v in (y, x))
    n = len(y)
    w = np.empty((n, 0)) if w is None else np.asarray(w, dtype=float)
    z = np.asarray(z, dtype=float)
    w = w[:, None] if w.ndim == 1 else w
    z = z[:, None] if z.ndim == 1 else z
    if (
        not 0 < z.shape[1] < n
        or w.shape[1] >= n
        or not np.isfinite(np.column_stack((y, x, z, w))).all()
    ):
        raise ValueError("Invalid design or missing data")
    q, yr, xr, px = _components(y, x, z, w)
    df = n - q.shape[1] - 1
    if method == "bootstrap":
        if draws < 2:
            raise ValueError("Require at least two bootstrap draws")
        rng = np.random.default_rng(seed)
        estimates = np.empty((draws, 2))
        for j in range(draws):
            idx = rng.integers(n, size=n)
            _, yb, xb, pb = _components(y[idx], x[idx], z[idx], w[idx])
            estimates[j] = (xb @ yb / (xb @ xb), pb @ yb / (pb @ xb))
        return dict(zip(("ols", "tsls"), estimates.std(axis=0, ddof=1)))
    if method.startswith("CRV"):
        if clusters is None or np.shape(clusters) != (n,):
            raise ValueError("Provide one cluster ID per row")
        levels, ids, counts = np.unique(
            clusters, return_inverse=True, return_counts=True
        )
        g = len(levels)
        if g < 2:
            raise ValueError("Need at least two clusters")
        groups = np.split(np.argsort(ids), counts.cumsum()[:-1])

    result = {}
    for name, d in (("ols", xr), ("tsls", px)):
        den = d @ xr
        e = yr - xr * ((d @ yr) / den)
        score = d * e
        if method in ("HC0", "HC1"):
            meat = (score @ score) * (n / df if method == "HC1" else 1)
        elif method in ("HC2", "HC3"):
            m = 1 - (q * q).sum(axis=1) - d * d / (d @ d)
            if np.min(m) <= 1e-10:
                raise ValueError("Unit leverage prevents HC adjustment")
            meat = np.sum(score**2 / m ** (1 if method == "HC2" else 2))
        elif method == "HAC":
            if not 0 <= lags < n:
                raise ValueError("Require 0 <= HAC lags < N")
            meat = score @ score
            for lag in range(1, lags + 1):
                meat += 2 * (1 - lag / (lags + 1)) * (score[lag:] @ score[:-lag])
        elif method == "CRV1":
            sums = np.bincount(ids, weights=score)
            meat = (sums @ sums) * g / (g - 1) * (n - 1) / df
        else:
            # Apply (I-H_gg)^(-p) via thin SVD of the projected design.
            basis = np.column_stack([q, d / np.linalg.norm(d)])
            power = -0.5 if method == "CRV2" else -1
            meat = 0.0
            for idx in groups:
                u, s, _ = np.linalg.svd(basis[idx], full_matrices=False)
                m = 1 - s * s
                if np.min(m) <= 1e-10:
                    raise ValueError("Cluster deletion is singular")
                adjusted = e[idx] + u @ ((m**power - 1) * (u.T @ e[idx]))
                meat += (d[idx] @ adjusted) ** 2
            if method == "CRV3":
                meat *= (g - 1) / g
        result[name] = float(np.sqrt(meat) / abs(den))
    return result


def _read(path, names, cluster):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        if ".json" in path.suffixes:
            rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError("Expected JSON array of records")
        else:
            rows = csv.DictReader(f)
            if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
                raise ValueError("Missing or duplicate CSV headers")
        data, labels, dropped = [], [], 0
        for i, row in enumerate(rows, 1):
            if (
                not isinstance(row, dict)
                or None in row
                or any(k not in row for k in names)
            ):
                raise ValueError(f"Missing column or malformed record {i}")
            values = [row[k] for k in names]
            if any(
                v is None
                or str(v).strip().lower() in {"", "na", "n/a", "null", "nan", "."}
                for v in values
            ):
                dropped += 1
                continue
            if cluster:
                labels.append(str(values.pop()))
            numeric = [float(v) for v in values]
            if not np.isfinite(numeric).all():
                raise ValueError(f"Non-finite input at record {i}")
            data.append(numeric)
    if not data:
        raise ValueError("No complete observations")
    return np.asarray(data), labels, dropped


def _json_value(v):
    if isinstance(v, dict):
        return {k: _json_value(x) for k, x in v.items()}
    if isinstance(v, (tuple, list, np.ndarray)):
        return [_json_value(x) for x in v]
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None if np.isnan(v) else str(float(v))
    return v.item() if isinstance(v, np.generic) else v


def fit_file(
    path,
    *,
    y,
    x,
    z,
    controls=(),
    intercept=True,
    cluster=None,
    method="HC1",
    lags=0,
    draws=999,
    seed=0,
    variance_mode="factorized",
    backend="numpy",
):
    """Fit from named CSV or JSON columns. Return a strict JSON-compatible report."""
    if isinstance(z, str):
        z = [z]
    if isinstance(controls, str):
        controls = [controls]
    if not z or len({y, x, *z, *controls}) != 2 + len(z) + len(controls):
        raise ValueError(
            "Specify distinct outcome, treatment, instruments and controls"
        )
    if method not in METHODS or bool(cluster) != method.startswith("CRV"):
        raise ValueError("Select a supported method and supply cluster only for CRV")
    a, labels, dropped = _read(
        path, [y, x, *z, *controls] + ([cluster] if cluster else []), cluster
    )
    w = a[:, 2 + len(z) :]
    if intercept:
        w = np.column_stack((np.ones(len(a)), w))
    inputs = (a[:, 0], a[:, 1], a[:, 2 : 2 + len(z)], w if w.shape[1] else None)
    fit = fit_manyiv(*inputs, backend=backend, variance_mode=variance_mode)
    se = iv_inference(
        *inputs, method=method, clusters=labels, lags=lags, draws=draws, seed=seed
    )
    covariance = {"method": method, "standard_errors": se}
    if cluster:
        covariance.update(column=cluster, clusters=len(set(labels)))
    if method == "HAC":
        covariance.update(lags=lags)
    if method == "bootstrap":
        covariance.update(draws=draws, seed=seed)
    return _json_value(
        dict(
            fit=asdict(fit),
            dropped_rows=dropped,
            excluded_rank_loss=len(z) - fit.k_eff,
            covariance=covariance,
        )
    )
