"""Paper 2, phase 7 (brief v6 §6.6, H5): wavelet coherence between metrics with an IAAFT null.

Coherence (Torrence & Webster 1999; Grinsted et al. 2004):
    R²(s, t) = |S(W_xy / s)|² / (S(|W_x|² / s) · S(|W_y|² / s)),
S = Gaussian smoothing in time with σ = 0.6 · scale (Morlet ω₀ = 6), plus a 3-point boxcar across scales.

Statistic per pair and band: mean R² over COI-valid points in the band (Kuznets 15–30 y, K 30–80 y) and the
circular mean phase there (positive = x leads y). Null: independent IAAFT surrogates of each series
(``src.nullmodels.iaaft``) keep each series' own spectrum — including a cycle if it has one — and destroy
only the link between them, which is exactly what H5 asks. p = share of surrogate pairs with a statistic
≥ the observed one.

Real series are analysed only after registration (``analyze.registration_url``); functions are tested on
simulations.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from src.cwt import coi_mask, cwt_batch, periods_to_scales
from src.nullmodels import iaaft

OMEGA0 = 6.0
PERIODS = np.geomspace(8, 120, 40)
BANDS = {"kuz": (15.0, 30.0), "kw": (30.0, 80.0)}


def _smooth(A: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """A (..., P, N), complex or real; Gaussian in time with σ = 0.6·scale, boxcar(3) over scales."""
    out = np.empty_like(A)
    for j, s in enumerate(scales):
        sig = max(0.6 * s, 0.5)
        if np.iscomplexobj(A):
            out[..., j, :] = gaussian_filter1d(A[..., j, :].real, sig, axis=-1, mode="constant") + \
                1j * gaussian_filter1d(A[..., j, :].imag, sig, axis=-1, mode="constant")
        else:
            out[..., j, :] = gaussian_filter1d(A[..., j, :], sig, axis=-1, mode="constant")
    if np.iscomplexobj(out):
        return uniform_filter1d(out.real, 3, axis=-2) + 1j * uniform_filter1d(out.imag, 3, axis=-2)
    return uniform_filter1d(out, 3, axis=-2)


def coherence(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batch coherence of rows of X and Y (B, N) → (R² (B, P, N), phase (B, P, N))."""
    X, Y = np.atleast_2d(X), np.atleast_2d(Y)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    Y = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    scales = periods_to_scales(PERIODS, OMEGA0)
    Wx = cwt_batch(X, PERIODS, OMEGA0).astype(np.complex128)
    Wy = cwt_batch(Y, PERIODS, OMEGA0).astype(np.complex128)
    inv_s = (1 / scales)[None, :, None]
    Sxy = _smooth(Wx * np.conj(Wy) * inv_s, scales)
    Sxx = _smooth(np.abs(Wx) ** 2 * inv_s, scales)
    Syy = _smooth(np.abs(Wy) ** 2 * inv_s, scales)
    R2 = np.abs(Sxy) ** 2 / np.maximum(Sxx * Syy, 1e-300)
    return np.clip(R2, 0, 1), np.angle(Sxy)


def band_stats(R2: np.ndarray, phase: np.ndarray, N: int) -> dict[str, np.ndarray]:
    valid = coi_mask(N, PERIODS, OMEGA0, "efolding")
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = valid & ((PERIODS >= lo) & (PERIODS <= hi))[:, None]
        if not m.any():
            out[f"R2_{name}"] = np.full(R2.shape[0], np.nan)
            out[f"phase_{name}"] = np.full(R2.shape[0], np.nan)
            continue
        out[f"R2_{name}"] = (R2 * m).sum((1, 2)) / m.sum()
        out[f"phase_{name}"] = np.angle((np.exp(1j * phase) * R2 * m).sum((1, 2)))
    return out


def coherence_test(x: np.ndarray, y: np.ndarray, B: int = 1000, seed: int = 0) -> dict[str, float]:
    """Observed band coherence of a pair and its p-value against independent IAAFT surrogates."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) == len(y)
    N = len(x)
    obs = band_stats(*coherence(x, y), N)
    rng = np.random.default_rng(seed)
    SX = np.vstack([iaaft(x, rng)[0] for _ in range(B)])
    SY = np.vstack([iaaft(y, rng)[0] for _ in range(B)])
    null = {k: [] for k in obs}
    for i in range(0, B, 100):
        st = band_stats(*coherence(SX[i:i + 100], SY[i:i + 100]), N)
        for k in null:
            null[k].append(st[k])
    res = {"N": N}
    for name in BANDS:
        o = float(obs[f"R2_{name}"][0])
        nl = np.concatenate(null[f"R2_{name}"])
        res[f"R2_{name}"] = o
        res[f"p_{name}"] = float((np.sum(nl >= o) + 1) / (len(nl) + 1)) if np.isfinite(o) else np.nan
        res[f"phase_{name}_deg"] = float(np.degrees(obs[f"phase_{name}"][0]))
    return res
