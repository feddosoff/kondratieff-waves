"""Steps 0–9 on the real data: orchestrator.

For each series (world, developed, developing) × detrending (HP λ=100, Hamilton h=8 p=4):
winsorize → detrend (aligned, 1882+) → stationarity → CWT (Morlet ω₀=6) → null models
(AR(1) MC + IAAFT, B each) → detection + ridge + f(t) → bootstrap CI (whole pipeline) →
SSA (L=N//2, N//3) + Christiano–Fitzgerald 30–80 y → change points on raw f(t) →
figures + result tables. Then the sensitivity table (Step 8).

Outputs
-------
``figures/``: fig_wavelet_power_spectrum_<series>_<method>.png, fig_instantaneous_frequency_…,
fig_ssa_…, fig_breakpoints_…, fig_interval_vs_full_<series>.png.
``data/processed/``: ft_<series>_<method>.csv, results_main.csv, results_sensitivity.csv,
stationarity.csv, winsorized_years.csv, results.json.

Run: ``python -m src.pipeline`` (paper settings: B_null=10000, B_boot=500) or
``python -m src.pipeline --quick`` (B_null=500, B_boot=50, no sensitivity).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import data
from src.bai_perron import breakpoints, plot_breaks
from src.baseline import BASELINE_END, BASELINE_START, lowess_triweight
from src.cwt import KWAVE_BAND, compute_cwt, plot_power
from src.nullmodels import run_null_models, significant_area
from src.preprocess import prepare
from src.ridge import (add_bootstrap_ci, bootstrap_ft, classify, df_dt_sign, long_wave_component, loess_smooth,
                       plot_ft, ridge_pipeline)
from src.ssa import plot_ssa, ssa

FIG_DIR = data.ROOT / "figures"
SERIES = ("world", "developed", "developing")
METHODS = ("hamilton", "linear")   # adopted 2026-10-01; the spec's ("hp", "hamilton") via --methods
RULES = ("ar1", "iaaft", "both")
DEFAULT_RULE = "ar1"               # adopted 2026-10-01; the spec's "both" via --rule


def analyse_one(name: str, method: str, det: pd.Series, B_null: int, B_boot: int, rule: str,
                omega0: float = 6.0, scheme: str = "residual", block_length="auto", seed: int = 42,
                make_figures: bool = True, source: str = "Maddison Project 2023 + World Bank WDI (level splice 1960)", coi_rule: str = "efolding",
                suffix: str = "") -> tuple[dict, dict]:
    tag = f"{name}_{method}{suffix}"
    res = compute_cwt(det, omega0=omega0, name=tag, coi_rule=coi_rule)
    null = run_null_models(det, res, B=B_null, seed=seed)
    rr = ridge_pipeline(res, null, rule=rule)
    fb, meta = bootstrap_ft(det, res, null, B=B_boot, scheme=scheme, block_length=block_length, rule=rule, seed=seed)
    rr = add_bootstrap_ci(rr, fb, meta)
    c = classify(rr)
    x = det.values.astype(float)
    cf = long_wave_component(x)
    s_main, s_alt = ssa(det, L=len(x) // 2), ssa(det, L=len(x) // 3)
    br = {m: breakpoints(rr.f_t, rr.years, model=m) for m in ("rbf", "l2")}
    boot_slopes = np.array([df_dt_sign(fb[b], rr.years)["slope"] for b in range(fb.shape[0])])

    row = {
        "series": name, "detrend": method, "rule": rule, "omega0": omega0, "coi": coi_rule, "N": res.N,
        "years": f"{res.years.min()}–{res.years.max()}",
        **{f"sig_share_band_{r}": significant_area(res, null, KWAVE_BAND, r)["share"] for r in RULES},
        "ar1_phi": null.ar1.phi, "nan_share": c["nan_share"], "n_valid": c["n_valid"],
        "mean_period_from_f": float(1 / np.nanmean(rr.f_t)) if c["n_valid"] and np.nanmean(rr.f_t) > 0 else np.nan,
        "median_ridge_period": float(np.nanmedian(rr.ridge_period)) if c["n_valid"] else np.nan,
        "slope": c["slope"], "t_stat": c["t_stat"], "sign": c["sign"], "label": c["label"],
        "boot_share_slope_pos": float(np.nanmean(boot_slopes > 0)) if np.isfinite(boot_slopes).any() else np.nan,
        "boot_valid_share": rr.meta["boot_valid_share"], "bootstrap": f"{scheme}/{block_length}/B={B_boot}",
        "ssa_pairs_L2": str([round(p[2]) for p in s_main.pairs]), "ssa_share_L2": s_main.share,
        "ssa_pairs_L3": str([round(p[2]) for p in s_alt.pairs]),
        "cf_corr_ssa": float(np.corrcoef(cf, s_main.long_wave)[0, 1]) if s_main.pairs else np.nan,
        "breaks_rbf": str(br["rbf"].break_years), "breaks_l2": str(br["l2"].break_years),
        "breaks_segment": str(br["rbf"].segment), "breaks_note": br["rbf"].note,
    }
    if make_figures:
        plot_power(res, FIG_DIR / f"fig_wavelet_power_spectrum_{tag}.png", significance=null.significant(res.power, rule),
                   ridge_period=rr.ridge_period, title=f"{name} ({method} detrended): Morlet CWT power, ω₀={omega0:g}", source=source,
                   null_label={"ar1": "AR(1)", "iaaft": "IAAFT", "both": "AR(1) and IAAFT"}[rule])
        plot_ft(rr, FIG_DIR / f"fig_instantaneous_frequency_{tag}.png", title=f"{name} ({method}): f(t) of the K-band ridge", source=source)
        plot_ssa(s_main, s_alt, rr.to_frame()["period_from_f"].values, FIG_DIR / f"fig_ssa_{tag}.png", cf_cycle=cf,
                 title=f"{name} ({method}): SSA long-wave vs CF band-pass vs CWT ridge", source=source)
        plot_breaks(rr.f_t, loess_smooth(rr.f_t), rr.years, [br["rbf"], br["l2"]], FIG_DIR / f"fig_breakpoints_{tag}.png",
                    title=f"{name} ({method}): change points in raw f(t)")
        fr = rr.to_frame()
        fr["f_loess_0.1"] = loess_smooth(rr.f_t)
        fr["ssa_long_wave"] = s_main.long_wave
        fr["cf_cycle"] = cf
        fr.to_csv(data.PROCESSED_DIR / f"ft_{tag}.csv", float_format="%.6f")
    art = {"res": res, "null": null, "rr": rr, "ssa": s_main, "cf": cf, "breaks": br, "f_boot": fb}
    return row, art


def plot_interval_vs_full(name: str, raw: pd.Series, wins: pd.Series, arts: dict, path: Path, rule: str):
    """Fig. 5: the 1960–2014 window (Korotayev et al. 2020) inside the full series."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax in (ax1, ax2, ax3):
        ax.axvspan(BASELINE_START, BASELINE_END, color="gold", alpha=0.18, label="Korotayev et al. 2020 window (1960–2014)" if ax is ax1 else None)
    ax1.plot(raw.index, raw.values, color="0.6", lw=0.9, label="GDP growth, % (raw)")
    lw_win = lowess_triweight(raw.loc[BASELINE_START:BASELINE_END], 0.5)
    ax1.plot(lw_win.index, lw_win.values, color="C3", lw=2, label="LOWESS fitted on 1960–2014 only (their method)")
    lw_full = lowess_triweight(raw, 0.5 * 55 / len(raw))  # same absolute bandwidth (~27 y) on the full series
    ax1.plot(lw_full.index, lw_full.values, color="C0", lw=1.6, ls="--", label="LOWESS, same ≈27-year bandwidth, full series")
    ax1.set_ylabel("% per year")
    ax1.set_title(f"{name}: the 1960–2014 interval in the context of {raw.index.min()}–{raw.index.max()}")
    ax1.legend(fontsize=7, loc="lower left")
    for m, c in zip(arts, ("C0", "C1", "C2")):
        a = arts[m]
        ax2.plot(a["ssa"].years, a["ssa"].long_wave, color=c, lw=1.6, label=f"SSA long-wave ({m} detrended)")
        ax2.plot(a["ssa"].years, a["cf"], color=c, lw=1, ls=":", label=f"CF band-pass 30–80 y ({m})")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_ylabel("detrended growth, pp")
    ax2.legend(fontsize=7, loc="lower left")
    for m, c in zip(arts, ("C0", "C1", "C2")):
        rr = arts[m]["rr"]
        ax3.plot(rr.years, rr.f_t, ".", color=c, ms=3, label=f"f(t) ({m})")
        if rr.ci_lower is not None and np.isfinite(rr.f_t).any():
            # CI only where the observed f(t) exists; elsewhere the bootstrap band describes replicates, not data
            ok = np.isfinite(rr.f_t)
            ax3.fill_between(rr.years, np.where(ok, rr.ci_lower, np.nan), np.where(ok, rr.ci_upper, np.nan),
                             color=c, alpha=0.15)
    for T in (30, 50, 80):
        ax3.axhline(1 / T, color="0.7", lw=0.6, ls=":")
    ax3.set_ylim(0, 0.05)
    ax3.set_ylabel("f(t), 1/year")
    ax3.set_xlabel("year")
    ax3.legend(fontsize=7, loc="upper left")
    fig.text(0.01, 0.005, f"Source: Maddison Project 2023 + World Bank WDI (level splice 1960). Significance rule: {rule}. "
             f"Empty f(t) panel = no significant ridge (H0).", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def sensitivity(name: str, det_by_method: dict[str, pd.Series], B_null: int, B_boot: int, rule: str,
                omegas=(5.0, 6.0, 7.0), spans=(0.05, 0.1, 0.2), blocks=("auto", 6, 10, 15), seed: int = 42,
                coi_rule: str = "efolding") -> list[dict]:
    """Step 8: sign of df/dt (raw OLS; LOESS-smoothed mean derivative per span; bootstrap share) per combination."""
    rows = []
    for method, det in det_by_method.items():
        for w0 in omegas:
            res = compute_cwt(det, omega0=w0, coi_rule=coi_rule)
            null = run_null_models(det, res, B=B_null, seed=seed)
            rr = ridge_pipeline(res, null, rule=rule)
            base = df_dt_sign(rr.f_t, rr.years)
            span_signs = {}
            for sp in spans:
                sm = loess_smooth(rr.f_t, sp)
                d = np.diff(sm)
                d = d[np.isfinite(d)]
                span_signs[sp] = ("+" if d.mean() > 0 else "−") if len(d) else "n/a"
            for bl in blocks:
                fb, _ = bootstrap_ft(det, res, null, B=B_boot, scheme="block" if bl != "auto" else "residual",
                                     block_length=bl, rule=rule, seed=seed)
                sl = np.array([df_dt_sign(fb[b], rr.years)["slope"] for b in range(B_boot)])
                rows.append({"series": name, "detrend": method, "omega0": w0, "bootstrap_block": bl,
                             "nan_share": rr.nan_share, "sig_share_band": significant_area(res, null, KWAVE_BAND, rule)["share"],
                             "slope_raw": base["slope"], "t_stat_raw": base["t_stat"], "sign_raw": base["sign"],
                             **{f"sign_loess_{sp}": s for sp, s in span_signs.items()},
                             "boot_share_slope_pos": float(np.nanmean(sl > 0)) if np.isfinite(sl).any() else np.nan})
    return rows


def run(series=SERIES, B_null: int = 10_000, B_boot: int = 500, rule: str = DEFAULT_RULE, do_sensitivity: bool = True,
        B_null_sens: int = 2000, B_boot_sens: int = 200, seed: int = 42, methods: tuple[str, ...] = METHODS,
        hp_lamb: float = 100.0, coi_rule: str = "efolding", suffix: str = "") -> dict:
    t0 = time.time()
    g = data.load_growth()
    main_rows, sens_rows, stat_rows, wins_rows = [], [], [], []
    for name in series:
        pr = prepare(g[name], name, methods=tuple(methods), hp_lamb=hp_lamb)
        for m, st in pr.stationarity.items():
            stat_rows.append({"series": name, "detrend": m, **st.as_dict()})
        for _, r in pr.winsor_affected.iterrows():
            wins_rows.append({"series": name, **r.to_dict()})
        arts = {}
        for m in methods:
            row, art = analyse_one(name, m, pr.detrended[m], B_null, B_boot, rule, seed=seed, coi_rule=coi_rule, suffix=suffix)
            main_rows.append(row)
            arts[m] = art
            print(f"[{time.time() - t0:6.0f}s] {name}/{m}: {row['label']}, nan={row['nan_share']:.2f}, "
                  f"sig(ar1/iaaft/both)={row['sig_share_band_ar1']:.2f}/{row['sig_share_band_iaaft']:.2f}/{row['sig_share_band_both']:.2f}")
        plot_interval_vs_full(name, pr.raw, pr.winsorized, arts, FIG_DIR / f"fig_interval_vs_full_{name}{suffix}.png", rule)
        if do_sensitivity:
            sens_rows += sensitivity(name, pr.detrended, B_null_sens, B_boot_sens, rule, seed=seed, coi_rule=coi_rule)
            print(f"[{time.time() - t0:6.0f}s] {name}: sensitivity done")

    out = data.PROCESSED_DIR
    pd.DataFrame(main_rows).to_csv(out / f"results_main{suffix}.csv", index=False, float_format="%.4f")
    pd.DataFrame(stat_rows).to_csv(out / f"stationarity{suffix}.csv", index=False, float_format="%.4f")
    pd.DataFrame(wins_rows).to_csv(out / "winsorized_years.csv", index=False, float_format="%.4f")
    if sens_rows:
        pd.DataFrame(sens_rows).to_csv(out / f"results_sensitivity{suffix}.csv", index=False, float_format="%.4f")
    summary = {"B_null": B_null, "B_boot": B_boot, "rule": rule, "seed": seed, "methods": list(methods), "hp_lamb": hp_lamb,
               "coi_rule": coi_rule, "runtime_s": round(time.time() - t0), "main": main_rows, "stationarity": stat_rows}
    (out / f"results{suffix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="B_null=500, B_boot=50, no sensitivity")
    p.add_argument("--rule", default=DEFAULT_RULE, choices=RULES, help="significance rule for detection/ridge (spec: both; adopted: ar1)")
    p.add_argument("--tag", default="", help="suffix for output files (e.g. _coiperiod, _spec)")
    p.add_argument("--B-null", type=int, default=10_000)
    p.add_argument("--B-boot", type=int, default=500)
    p.add_argument("--no-sensitivity", action="store_true")
    p.add_argument("--series", nargs="+", default=list(SERIES))
    p.add_argument("--methods", nargs="+", default=list(METHODS), help="detrending: hp hamilton linear")
    p.add_argument("--hp-lamb", type=float, default=100.0)
    p.add_argument("--coi", default="efolding", choices=["efolding", "period"])
    a = p.parse_args(argv)
    kw = dict(rule=a.rule, methods=tuple(a.methods), hp_lamb=a.hp_lamb, coi_rule=a.coi, suffix=a.tag)
    if a.quick:
        s = run(a.series, B_null=500, B_boot=50, do_sensitivity=False, **kw)
    else:
        s = run(a.series, B_null=a.B_null, B_boot=a.B_boot, do_sensitivity=not a.no_sensitivity, **kw)
    cols = ["series", "detrend", "sig_share_band_ar1", "sig_share_band_iaaft", "sig_share_band_both", "nan_share",
            "mean_period_from_f", "slope", "t_stat", "sign", "label", "boot_share_slope_pos", "ssa_pairs_L2", "breaks_rbf"]
    print(pd.DataFrame(s["main"])[cols].round(4).to_string(index=False))
    print(f"runtime {s['runtime_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
