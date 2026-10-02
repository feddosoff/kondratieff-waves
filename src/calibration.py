"""Step 6: calibration of the whole pipeline on synthetic series (N = 154, seed 42).

| Case | Series                                              | Expected                           |
|------|-----------------------------------------------------|------------------------------------|
| S1   | cycle T = 50 y + white noise, SNR = 3 (power ratio) | f(t) ≈ 1/50, flat                  |
| S2   | chirp, T from 60 → 30 y (linear in frequency)       | f(t) rising monotonically          |
| S3   | AR(1), ρ = 0.7, no cycle                            | nothing significant                |
| S4   | ARFIMA(0, d = 0.4, 0), long memory                  | nothing significant in 20–80 y     |

Each case goes through exactly the real-data pipeline: winsorize → detrend (HP and
Hamilton, aligned) → CWT → null models → detection → ridge → f(t). The run is repeated for
the three significance rules (``ar1``, ``iaaft``, ``both``) because IAAFT surrogates
preserve a stationary cycle (see ``nullmodels.NullResult.significant``), which is
exactly what S1 makes visible.

S1 and S2 → Fig. 4 (main text); S3 and S4 → Fig. A1. Run ``python -m src.calibration``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import data
from src.cwt import compute_cwt
from src.nullmodels import run_null_models
from src.preprocess import prepare
from src.ridge import classify, loess_smooth, ridge_pipeline

FIG_DIR = data.ROOT / "figures"
N_SYNTH = 154
SEED = 42


CASES = ("S1", "S1b", "S2", "S2b", "S3", "S4")


def synthetic(case: str, N: int = N_SYNTH, seed: int = SEED, snr: float = 3.0, rho: float = 0.7, d: float = 0.4) -> pd.Series:
    """S1/S2 are the spec's cases; S1b/S2b are the same designs placed inside the band the COI
    leaves interpretable on N ≈ 141 (periods ≲ 45 y)."""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    if case in ("S1", "S1b"):
        T = 50 if case == "S1" else 38
        sig = np.cos(2 * np.pi * t / T)
        noise = rng.normal(0, sig.std() / np.sqrt(snr), N)
        x = sig + noise
    elif case in ("S2", "S2b"):
        f0, f1 = (1 / 60, 1 / 30) if case == "S2" else (1 / 45, 1 / 28)
        f = np.linspace(f0, f1, N)          # instantaneous frequency rising linearly
        phase = 2 * np.pi * np.cumsum(f)
        sig = np.cos(phase)
        x = sig + rng.normal(0, sig.std() / np.sqrt(snr), N)
    elif case == "S3":
        e = rng.normal(size=N + 200)
        y = np.zeros(N + 200)
        for i in range(1, N + 200):
            y[i] = rho * y[i - 1] + e[i]
        x = y[200:]
    elif case == "S4":
        # fractional differencing weights: (1-B)^{-d} applied to white noise, long burn-in
        M = N + 1000
        k = np.arange(1, M)
        w = np.cumprod((k - 1 + d) / k)              # ψ_k = Γ(k+d)/(Γ(k+1)Γ(d))
        w = np.concatenate([[1.0], w])
        e = rng.normal(size=M)
        x = np.convolve(e, w)[:M][-N:]
    else:
        raise ValueError(case)
    return pd.Series(x, index=pd.Index(1871 + t, name="year"), name=case)


EXPECTED = {
    "S1": "f(t) ≈ 1/50, flat (H1); only 3 years outside the COI",
    "S1b": "f(t) ≈ 1/38 = 0.026, df/dt ≈ 0 (H1)",
    "S2": "f(t) rising from ≈ 0.017 to ≈ 0.033 (H2)",
    "S2b": "f(t) rising from ≈ 0.022 to ≈ 0.036 (H2)",
    "S3": "no significant K-band energy (H0)",
    "S4": "no significant K-band energy (H0)",
}


def run_case(case: str, B: int = 1000, rules: tuple[str, ...] = ("ar1", "iaaft", "both"), omega0: float = 6.0,
             seed: int = SEED, methods: tuple[str, ...] = ("hamilton", "linear"), hp_lamb: float = 100.0,
             coi_rule: str = "efolding") -> tuple[dict, dict]:
    """Returns (rows, artefacts): one summary row per (detrend, rule); artefacts hold f(t) etc. for plots."""
    x = synthetic(case, seed=seed)
    pr = prepare(x, case, methods=methods, hp_lamb=hp_lamb)
    rows, art = [], {}
    for method, det in pr.detrended.items():
        res = compute_cwt(det, omega0=omega0, name=f"{case}_{method}", coi_rule=coi_rule)
        null = run_null_models(det, res, B=B, seed=seed)
        for rule in rules:
            rr = ridge_pipeline(res, null, rule=rule)
            c = classify(rr)
            valid = np.isfinite(rr.f_t)
            rows.append({"case": case, "detrend": method, "hp_lamb": hp_lamb if method == "hp" else np.nan, "coi": coi_rule,
                         "rule": rule, "expected": EXPECTED[case],
                         "nan_share": c["nan_share"], "nan_share_feasible": c["nan_share_feasible"], "n_feasible": c["n_feasible"],
                         "n_valid": c["n_valid"], "mean_f": float(np.nanmean(rr.f_t)) if valid.any() else np.nan,
                         "mean_period": float(1 / np.nanmean(rr.f_t)) if valid.any() and np.nanmean(rr.f_t) > 0 else np.nan,
                         "slope": c["slope"], "t_stat": c["t_stat"], "sign": c["sign"], "label": c["label"],
                         "sig_share_band_coi": float((null.significant(res.power, rule) & res.coi)[res.band_mask()].mean())})
            art[(method, rule)] = (res, null, rr)
    return rows, art


def plot_cases(arts: dict[str, dict], path: Path, cases: tuple[str, ...], rule: str = "ar1", detrend: str = "hp"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 3.6 * len(cases)), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, case in zip(axes, cases):
        res, null, rr = arts[case][(detrend, rule)]
        ax = row[0]
        T, P = np.meshgrid(res.years, res.periods)
        ax.contourf(T, P, res.power, levels=20, cmap="viridis")
        ax.contour(T, P, (null.significant(res.power, rule)).astype(float), levels=[0.5], colors="w", linewidths=1)
        ax.plot(res.years, res.coi_period, "w--", lw=0.8)
        ax.plot(res.years, rr.ridge_period, "r-", lw=1.2)
        ax.set_yscale("log")
        ax.set_ylim(res.periods.min(), res.periods.max())
        ax.set_ylabel("period, y")
        ax.set_title(f"{case}: CWT power, white = > 95 % {rule} null, red = ridge  (synthetic, N=154)")
        ax = row[1]
        ax.fill_between(rr.years, 0, 1, where=~np.isfinite(rr.f_t), transform=ax.get_xaxis_transform(), color="0.92")
        ax.plot(rr.years, rr.f_t, ".", ms=4, color="C0")
        ax.plot(rr.years, loess_smooth(rr.f_t), color="C3", lw=2)
        if case in ("S1", "S1b"):
            ax.axhline(1 / (50 if case == "S1" else 38), color="k", ls=":", lw=1)
        if case in ("S2", "S2b"):
            f0, f1 = (1 / 60, 1 / 30) if case == "S2" else (1 / 45, 1 / 28)
            ax.plot(rr.years, np.linspace(f0, f1, len(rr.years) + 11)[11:], color="k", ls=":", lw=1)
        ax.set_ylim(0, 0.05)
        ax.set_ylabel("f(t), 1/year")
        ax.set_title(f"{case}: expected — {EXPECTED[case]}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("year (synthetic time axis 1882–2024)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--B", type=int, default=1000, help="null-model realisations per model (10000 for the paper)")
    p.add_argument("--rule", default="ar1", help="significance rule used for the figures")
    p.add_argument("--methods", nargs="+", default=["hamilton", "linear"], help="detrending variants: hp hamilton linear")
    p.add_argument("--hp-lamb", type=float, default=100.0)
    p.add_argument("--coi", default="efolding", choices=["efolding", "period"])
    p.add_argument("--fig-detrend", default="hamilton", help="detrending shown in the figures")
    p.add_argument("--tag", default="", help="suffix for output files")
    p.add_argument("--cases", nargs="+", default=list(CASES))
    a = p.parse_args(argv)

    rows, arts = [], {}
    for case in a.cases:
        r, art = run_case(case, B=a.B, methods=tuple(a.methods), hp_lamb=a.hp_lamb, coi_rule=a.coi)
        rows += r
        arts[case] = art
        print(f"{case} done")
    table = pd.DataFrame(rows)
    out = data.PROCESSED_DIR / f"calibration_summary{a.tag}.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    cols = ["case", "detrend", "coi", "rule", "n_feasible", "nan_share_feasible", "n_valid", "mean_period", "slope", "t_stat", "sign", "label", "sig_share_band_coi"]
    print(table[cols].round(4).to_string(index=False))
    main_cases = tuple(c for c in ("S1", "S1b", "S2", "S2b") if c in arts)
    app_cases = tuple(c for c in ("S3", "S4") if c in arts)
    if main_cases:
        plot_cases(arts, FIG_DIR / f"fig_calibration_S1_S2{a.tag}.png", main_cases, rule=a.rule, detrend=a.fig_detrend)
    if app_cases:
        plot_cases(arts, FIG_DIR / f"fig_calibration_A1_S3_S4{a.tag}.png", app_cases, rule=a.rule, detrend=a.fig_detrend)
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
