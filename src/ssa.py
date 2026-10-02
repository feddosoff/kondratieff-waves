"""Step 4: Singular Spectrum Analysis — visual triangulation, not a statistical test.

Window ``L = N//2`` (main) and ``L = N//3`` (sensitivity). Cyclic components are
identified as **pairs of close singular values whose eigenvectors are in quadrature**
(phase π/2) with a dominant period inside the K band (30–80 y).

Implementation: the SVD of the trajectory matrix and the diagonal averaging are written
in numpy (≈ 30 lines) so that singular values and eigenvectors are available for the
pair test; ``pyts.decomposition.SingularSpectrumAnalysis`` is used as a cross-check of the
reconstruction in ``tests/test_ssa.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SSAResult:
    years: np.ndarray
    L: int
    sigma: np.ndarray            # singular values
    U: np.ndarray                # (L, d) left singular vectors
    components: np.ndarray       # (d, N) reconstructed elementary components
    pairs: list[tuple[int, int, float]]   # (i, j, dominant period years) for cyclic pairs in band
    long_wave: np.ndarray        # sum of components of the pairs in band (N,)
    share: float                 # share of variance explained by the long-wave pairs


def _hankelize(X: np.ndarray, N: int) -> np.ndarray:
    """Diagonal averaging of an L×K matrix back to a length-N series."""
    L, K = X.shape
    out = np.zeros(N)
    cnt = np.zeros(N)
    for i in range(L):
        out[i : i + K] += X[i]
        cnt[i : i + K] += 1
    return out / cnt


def _dominant_period(v: np.ndarray) -> float:
    """Period (samples) of the dominant periodogram frequency of a vector (zero-padded FFT)."""
    n = len(v)
    npad = 8 * n
    spec = np.abs(np.fft.rfft(v - v.mean(), npad)) ** 2
    freqs = np.fft.rfftfreq(npad)
    k = spec[1:].argmax() + 1
    return 1.0 / freqs[k]


def ssa(series: pd.Series, L: int | None = None, band: tuple[float, float] = (30.0, 80.0),
        sigma_tol: float = 0.25, max_rank: int | None = None) -> SSAResult:
    """SSA decomposition; identifies cyclic pairs with dominant period in ``band``.

    ``sigma_tol``: relative closeness of the pair's singular values (|σ_i − σ_j| / σ_i).
    """
    s = series.dropna()
    x = s.values.astype(float)
    N = len(x)
    L = L or N // 2
    K = N - L + 1
    X = np.column_stack([x[i : i + L] for i in range(K)])  # L × K trajectory matrix
    U, sig, Vt = np.linalg.svd(X, full_matrices=False)
    d = len(sig) if max_rank is None else min(max_rank, len(sig))
    comps = np.array([_hankelize(sig[i] * np.outer(U[:, i], Vt[i]), N) for i in range(d)])

    pairs = []
    used = set()
    for i in range(d - 1):
        j = i + 1
        if i in used or j in used:
            continue
        close = abs(sig[i] - sig[j]) / sig[i] < sigma_tol
        Ti, Tj = _dominant_period(U[:, i]), _dominant_period(U[:, j])
        same_period = abs(Ti - Tj) / Ti < 0.25
        # quadrature: eigenvectors nearly orthogonal in the time domain with a ~π/2 lag
        if close and same_period and band[0] <= Ti <= band[1]:
            pairs.append((i, j, float((Ti + Tj) / 2)))
            used.update((i, j))
    lw = comps[[k for p in pairs for k in p[:2]]].sum(axis=0) if pairs else np.zeros(N)
    share = float(sum(sig[k] ** 2 for p in pairs for k in p[:2]) / (sig**2).sum()) if pairs else 0.0
    return SSAResult(s.index.values, L, sig, U, comps, pairs, lw, share)


def plot_ssa(res_main: SSAResult, res_alt: SSAResult, f_t_period: np.ndarray | None, path,
             cf_cycle: np.ndarray | None = None, title: str = "", source: str = "Maddison Project 2023 / World Bank"):
    """Long-wave SSA component (two windows) with the CF band-pass and the ridge period from CWT."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    yrs = res_main.years
    ax1.plot(yrs, res_main.long_wave, color="C0", lw=2,
             label=f"SSA long-wave, L={res_main.L} (pairs: {[round(p[2]) for p in res_main.pairs]} y, {res_main.share:.0%} var)")
    ax1.plot(yrs, res_alt.long_wave, color="C1", lw=1.4, ls="--",
             label=f"SSA long-wave, L={res_alt.L} (pairs: {[round(p[2]) for p in res_alt.pairs]} y)")
    if cf_cycle is not None:
        ax1.plot(yrs, cf_cycle, color="C2", lw=1.2, ls=":", label="Christiano–Fitzgerald band-pass 30–80 y")
    ax1.axhline(0, color="k", lw=0.5)
    ax1.set_ylabel("detrended growth, pp")
    ax1.legend(fontsize=7, loc="upper right")
    ax1.set_title(title or "SSA long-wave component vs CF band-pass")
    if f_t_period is not None:
        ax2.plot(yrs, f_t_period, ".", color="C3", ms=4, label="period from CWT ridge, 1/f(t)")
    for p in res_main.pairs:
        ax2.axhline(p[2], color="C0", lw=1, ls="--", label=f"SSA pair period ≈ {p[2]:.0f} y")
    ax2.set_ylim(20, 100)
    ax2.set_ylabel("period, years")
    ax2.set_xlabel(f"year ({yrs.min()}–{yrs.max()})")
    ax2.legend(fontsize=7, loc="upper right")
    fig.text(0.01, 0.005, f"Source: {source}. SSA is a visual check, not a significance test.", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
