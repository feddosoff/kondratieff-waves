"""Paper 2, phase 3 (brief v6 §6.1): summary statistics for simulation-based inference.

The same function computes the feature vector of a simulated batch and of a real series. Input rows are
already passed through the artefact model (simulations) or are the real stationary component on its window.

Preprocessing: standardise each row, remove an OLS linear trend (main detrending of brief §5.2; for growth
rates it removes a slow drift of the mean).

Feature blocks (names are prefixes):
* ``gws_*``    log global wavelet spectrum outside the COI (Morlet ω₀ = 6, e-folding COI, 24 periods 8–120 y)
* ``wpk_*``    peak of GWS over the fitted AR(1) background in the Kuznets (15–30 y) and K (30–120 y) bands:
               log ratio and period; ``wsig_*`` share of COI-valid points above the 95 % AR(1) level;
               ``ridge_*`` slope of the band ridge (log period per 100 y) and its spread
* ``ar_*``, ``lw_d``  AR(1)/AR(2) Yule–Walker coefficients, local Whittle d (m = N^0.65)
* ``pg_*``     share of periodogram variance in period bins
* ``ssa_*``    Toeplitz SSA (L = min(N/3, 200)): eigenvalue shares 1–10, strongest oscillatory pair in each band
* ``acf_*``, ``vr_*``, ``skew``, ``kurt``   time domain
* ``dur_*``    turning-point statistics of FFT band-pass components (15–30, 30–80 y): mean peak-to-peak length,
               its CV, log(rise/fall duration), steepness asymmetry
* ``reg_*``    regimes: bimodality of 15-y rolling means, binary-segmentation breaks (min size 20),
               largest standardised mean shift, R² of the piecewise-constant mean

CEEMDAN (brief §6.1) is not included: ~100× slower than all other blocks together; its information
(local frequency and its drift) is covered by the wavelet ridge and SSA blocks. Recorded in the registration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.cwt import coi_mask, cwt_batch

OMEGA0 = 6.0
PERIODS = np.geomspace(8, 120, 24)
BANDS = {"kuz": (15.0, 30.0), "kw": (30.0, 120.0)}
DUR_BANDS = {"kuz": (15.0, 30.0), "kw": (30.0, 80.0)}
ACF_LAGS = (1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60)
VR_Q = (2, 5, 10, 20, 30, 40, 60)
PG_BINS = ((2, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 120))
CHI2_95 = stats.chi2.ppf(0.95, 2) / 2


def preprocess(Z: np.ndarray) -> np.ndarray:
    Z = np.atleast_2d(np.asarray(Z, float))
    N = Z.shape[1]
    t = np.arange(N) - (N - 1) / 2
    X = Z - Z.mean(1, keepdims=True)
    X = X - np.outer(X @ t / (t @ t), t)
    return X / X.std(1, keepdims=True)


def _acf(X: np.ndarray, lags) -> np.ndarray:
    B, N = X.shape
    out = np.full((B, len(lags)), np.nan)
    v = (X * X).sum(1)
    for j, k in enumerate(lags):
        if k < N / 3:
            out[:, j] = (X[:, :-k] * X[:, k:]).sum(1) / v
    return out


def _ar1_spectrum(phi: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Normalised AR(1) spectrum (mean over frequency = variance = 1) at given periods: (B, P)."""
    c = np.cos(2 * np.pi / periods)[None, :]
    p = phi[:, None]
    return (1 - p**2) / (1 + p**2 - 2 * p * c)


def wavelet_features(X: np.ndarray, phi: np.ndarray) -> dict[str, np.ndarray]:
    B, N = X.shape
    W = cwt_batch(X, PERIODS, OMEGA0)
    P = (W.real**2 + W.imag**2).astype(np.float64)            # (B, P, N)
    valid = coi_mask(N, PERIODS, OMEGA0, "efolding")           # (P, N)
    nvalid = valid.sum(1)
    f = {}
    gws = np.where(nvalid[None, :] > 0, (P * valid[None]).sum(2) / np.maximum(nvalid, 1)[None, :], np.nan)
    for j, per in enumerate(PERIODS):
        f[f"gws_{per:.0f}"] = np.log(gws[:, j])
    bg = _ar1_spectrum(phi, PERIODS)                           # (B, P)
    ratio = gws / bg
    for name, (lo, hi) in BANDS.items():
        sel = (PERIODS >= lo) & (PERIODS <= hi) & (nvalid > 0)
        if not sel.any():
            for k in ("wpk_ratio_", "wpk_period_", "wsig_", "ridge_slope_", "ridge_sd_"):
                f[k + name] = np.full(B, np.nan)
            continue
        r = ratio[:, sel]
        f[f"wpk_ratio_{name}"] = np.log(np.nanmax(r, 1))
        f[f"wpk_period_{name}"] = np.log(PERIODS[sel][np.nanargmax(r, 1)])
        thr = bg[:, sel][:, :, None] * CHI2_95
        Ps, Vs = P[:, sel, :], valid[sel][None]
        f[f"wsig_{name}"] = ((Ps > thr) & Vs).sum((1, 2)) / Vs.sum()
        # ridge: period of max power among valid periods at each time (≥ 2 valid periods there)
        okt = Vs[0].sum(0) >= 2
        if okt.sum() >= 5:
            Pm = np.where(Vs, Ps, -np.inf)[:, :, okt]
            lp = np.log(PERIODS[sel])[Pm.argmax(1)]            # (B, n_t)
            tt = np.flatnonzero(okt) / 100.0
            tc = tt - tt.mean()
            f[f"ridge_slope_{name}"] = (lp - lp.mean(1, keepdims=True)) @ tc / (tc @ tc)
            f[f"ridge_sd_{name}"] = lp.std(1)
        else:
            f[f"ridge_slope_{name}"] = np.full(B, np.nan)
            f[f"ridge_sd_{name}"] = np.full(B, np.nan)
    return f


def local_whittle(X: np.ndarray, grid: np.ndarray = np.linspace(-0.49, 0.99, 75)) -> np.ndarray:
    B, N = X.shape
    m = int(N**0.65)
    I = np.abs(np.fft.rfft(X, axis=1)[:, 1:m + 1]) ** 2
    lam = 2 * np.pi * np.arange(1, m + 1) / N
    loglam = np.log(lam)
    G = np.exp(2 * grid[:, None] * loglam[None, :])            # (G, m)
    R = np.log((I[:, None, :] * G[None]).mean(2)) - 2 * grid[None, :] * loglam.mean()
    return grid[R.argmin(1)]


def spectral_features(X: np.ndarray, acf: np.ndarray) -> dict[str, np.ndarray]:
    B, N = X.shape
    r1, r2 = acf[:, 0], acf[:, 1]
    phi2 = (r2 - r1**2) / (1 - r1**2)
    f = {"ar1_phi": r1, "ar2_phi1": r1 * (1 - phi2), "ar2_phi2": phi2, "lw_d": local_whittle(X)}
    I = np.abs(np.fft.rfft(X, axis=1)[:, 1:]) ** 2
    per = N / np.arange(1, I.shape[1] + 1)
    tot = I.sum(1)
    for lo, hi in PG_BINS:
        sel = (per >= lo) & (per < hi)
        f[f"pg_{lo}_{hi}"] = np.log(I[:, sel].sum(1) / tot + 1e-12) if sel.any() else np.full(B, np.nan)
    # periodogram residual after the AR(1) fit: max log ratio over periods 15–120 (smoothed over 3 bins)
    sel = (per >= 15) & (per <= 120)
    if sel.sum() >= 3:
        bg = _ar1_spectrum(r1, per[sel])
        Is = I[:, sel] / I.mean(1, keepdims=True)
        k = np.ones(3) / 3
        sm = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, Is / bg)
        f["pg_peak_ratio"] = np.log(sm.max(1))
        f["pg_peak_period"] = np.log(per[sel][sm.argmax(1)])
    else:
        f["pg_peak_ratio"] = f["pg_peak_period"] = np.full(B, np.nan)
    return f


def _dominant_period(V: np.ndarray) -> np.ndarray:
    """Dominant period of eigenvector columns V (B, L, k) → (B, k)."""
    L = V.shape[1]
    n = max(256, 2 ** int(np.ceil(np.log2(4 * L))))
    S = np.abs(np.fft.rfft(V, n=n, axis=1)) ** 2
    S[:, 0] = 0
    j = S.argmax(1)
    return np.where(j > 0, n / np.maximum(j, 1), np.inf)


def ssa_features(X: np.ndarray, acf_full: np.ndarray | None = None) -> dict[str, np.ndarray]:
    B, N = X.shape
    L = int(min(N // 3, 200))
    # Toeplitz lag-covariance (Golyandina's Toeplitz SSA)
    n = 2 ** int(np.ceil(np.log2(2 * N)))
    F = np.fft.rfft(X, n=n, axis=1)
    c = np.fft.irfft(np.abs(F) ** 2, n=n, axis=1)[:, :L] / N
    idx = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    C = c[:, idx]
    w, V = np.linalg.eigh(C)
    w, V = w[:, ::-1], V[:, :, ::-1]
    share = w / w.sum(1, keepdims=True)
    f = {f"ssa_ev{i + 1}": share[:, i] for i in range(10)}
    K = 12
    per = _dominant_period(V[:, :, :K])
    s = share[:, :K]
    pair_ok = (s[:, 1:] / np.maximum(s[:, :-1], 1e-12) > 0.7) & \
              (np.abs(np.log(per[:, 1:] / per[:, :-1])) < np.log(1.15))
    pair_share = s[:, :-1] + s[:, 1:]
    pair_per = np.sqrt(per[:, :-1] * per[:, 1:])
    for name, (lo, hi) in BANDS.items():
        ok = pair_ok & (pair_per >= lo) & (pair_per <= hi)
        sh = np.where(ok, pair_share, 0.0)
        f[f"ssa_pair_share_{name}"] = sh.max(1)
        best = sh.argmax(1)
        f[f"ssa_pair_period_{name}"] = np.where(ok.any(1), np.log(pair_per[np.arange(B), best]), np.nan)
    return f


def _variance_ratio(X: np.ndarray, qs) -> dict[str, np.ndarray]:
    B, N = X.shape
    cs = np.c_[np.zeros(B), np.cumsum(X, 1)]
    out = {}
    for q in qs:
        if q >= N / 4:
            out[f"vr_{q}"] = np.full(B, np.nan)
            continue
        s = cs[:, q:] - cs[:, :-q]
        out[f"vr_{q}"] = np.log(s.var(1) / q)
    return out


def bandpass(X: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ideal FFT band-pass (periods lo–hi years) after zero-padding to 2N."""
    B, N = X.shape
    n = 2 * N
    F = np.fft.rfft(X, n=n, axis=1)
    fr = np.fft.rfftfreq(n)
    keep = (fr >= 1 / hi) & (fr <= 1 / lo)
    return np.fft.irfft(F * keep[None, :], n=n, axis=1)[:, :N]


def duration_features(X: np.ndarray) -> dict[str, np.ndarray]:
    B, N = X.shape
    f = {}
    for name, (lo, hi) in DUR_BANDS.items():
        Y = bandpass(X, lo, hi)
        d = np.diff(Y, axis=1)
        f[f"dur_steep_{name}"] = stats.skew(d, axis=1)
        mean_pp, cv_pp, rf = (np.full(B, np.nan) for _ in range(3))
        sg = np.sign(d)
        for i in range(B):
            ch = np.flatnonzero(sg[i, 1:] != sg[i, :-1]) + 1
            if len(ch) < 4:
                continue
            is_peak = sg[i, ch - 1] > 0
            peaks, troughs = ch[is_peak], ch[~is_peak]
            if len(peaks) >= 3:
                pp = np.diff(peaks)
                mean_pp[i], cv_pp[i] = pp.mean(), pp.std() / pp.mean()
            # rise = trough→next peak, fall = peak→next trough
            ev = np.sort(ch)
            types = is_peak[np.argsort(ch)]
            gaps = np.diff(ev)
            rise = gaps[types[1:]]          # interval ending at a peak
            fall = gaps[~types[1:]]
            if len(rise) and len(fall):
                rf[i] = np.log(rise.mean() / fall.mean())
        f[f"dur_mean_{name}"] = np.log(mean_pp)
        f[f"dur_cv_{name}"] = cv_pp
        f[f"dur_risefall_{name}"] = rf
    return f


def _binseg(x: np.ndarray, min_size: int, pen: float, max_bkps: int = 8) -> tuple[list[int], float]:
    """Greedy binary segmentation of the mean (L2 cost). Returns break indices and total SSE gain."""
    N = len(x)
    segs = [(0, N)]
    bkps, gain_total = [], 0.0
    cs, cs2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]

    def sse(a, b):
        n = b - a
        s = cs[b] - cs[a]
        return (cs2[b] - cs2[a]) - s * s / n

    for _ in range(max_bkps):
        best = (0.0, None, None)
        for si, (a, b) in enumerate(segs):
            if b - a < 2 * min_size:
                continue
            ks = np.arange(a + min_size, b - min_size + 1)
            n1, n2 = ks - a, b - ks
            s1, s2 = cs[ks] - cs[a], cs[b] - cs[ks]
            tot = cs[b] - cs[a]
            g = s1**2 / n1 + s2**2 / n2 - tot**2 / (b - a)
            j = int(g.argmax())
            if g[j] > best[0]:
                best = (float(g[j]), si, int(ks[j]))
        if best[1] is None or best[0] < pen:
            break
        a, b = segs.pop(best[1])
        segs += [(a, best[2]), (best[2], b)]
        bkps.append(best[2])
        gain_total += best[0]
    return sorted(bkps), gain_total


def regime_features(X: np.ndarray) -> dict[str, np.ndarray]:
    B, N = X.shape
    w = 15
    k = np.ones(w) / w
    nb, shift, r2, bimod = (np.full(B, np.nan) for _ in range(4))
    for i in range(B):
        x = X[i]
        rm = np.convolve(x, k, mode="valid")
        g, ku = stats.skew(rm), stats.kurtosis(rm, fisher=False)
        bimod[i] = (g * g + 1) / ku
        sig2 = (np.median(np.abs(np.diff(x))) / 0.6745) ** 2 / 2
        bk, gain = _binseg(x, 20, pen=3 * np.log(N) * sig2)
        nb[i] = len(bk)
        r2[i] = gain / (x @ x)
        # largest single-break standardised mean shift
        cs = np.r_[0, np.cumsum(x)]
        ks = np.arange(20, N - 20 + 1)
        if len(ks):
            m1, m2 = cs[ks] / ks, (cs[N] - cs[ks]) / (N - ks)
            shift[i] = np.max(np.abs(m1 - m2)) / np.sqrt(sig2)
    return {"reg_bimodality": bimod, "reg_nbreaks": nb, "reg_r2": r2, "reg_maxshift": shift}


def compute(Z: np.ndarray) -> pd.DataFrame:
    """Feature matrix (B rows) of a batch of series of equal length."""
    X = preprocess(Z)
    acf = _acf(X, ACF_LAGS)
    f = {f"acf_{k}": acf[:, j] for j, k in enumerate(ACF_LAGS)}
    f.update(spectral_features(X, acf))
    f.update(wavelet_features(X, acf[:, 0]))
    f.update(ssa_features(X))
    f.update(_variance_ratio(X, VR_Q))
    f["skew"] = stats.skew(X, axis=1)
    f["kurt"] = stats.kurtosis(X, axis=1)
    f.update(duration_features(X))
    f.update(regime_features(X))
    return pd.DataFrame(f)
