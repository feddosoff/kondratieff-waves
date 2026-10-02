"""Paper 2, phase 4 (brief v6 §6.4): power maps — what each series can distinguish, before real data.

For each series the trained forest (``sbi.py``) classifies fresh simulations on parameter grids, passed
through the same artefact model:

* **M1 vs M0** — Harvey cycle with T ∈ {20, 30, 40, 50, 60, 80, 100}, SNR ∈ {0.05 … 4}, ρ ∈ {0.90, 0.97, 0.99}
  (Q ≈ π / (T(1−ρ))); compared with fresh M0 paths. Pairwise accuracy = mean of
  P(P_M1 > P_M0 | M1 path) and P(P_M0 > P_M1 | M0 path). Also reported: share of M1 paths with P(M1) ≥ 0.8
  (power to *confirm* H1 under the registered rule) and share classified as M1 by argmax.
* **M3 vs M0** — regimes with D ∈ {10, 20, 40}, k ∈ {1, 4}, same SNR grid.
* **M2 vs M1** — drifting period, T0 = 50, γ ∈ {−1, −0.5, 0.5, 1}, ρ = 0.97: share with P(M2) > P(M1).
* **M4 vs M0** — pulses arriving on average every 15 / 30 / 60 years, same SNR grid.

Upper-bound design (option A, chosen 2026-10-02): for every mechanism the summary gives the smallest SNR at
which ≥ 80 % of paths are confirmed by the 0.8 rule (``confirm_snr_*``, ``m3_confirm_snr_*``,
``m4_confirm_snr_*``) — the pre-data exclusion bounds — and the power at the reference SNR = 0.25
(regime reference: D = 40, k = 1; pulse reference: one pulse per 30 years on average).

Because M1 and M2 are hard to tell apart (they share ~35 % of each other's paths), the union "a cycle
exists" (P(M1) + P(M2)) is reported alongside: ``acc_pair_cyc``, ``share_Pcyc_ge_0.8`` (power to confirm a
cycle under the 0.8 rule) and ``false_cyclic_rate_M0`` (M0 paths with P(M1)+P(M2) ≥ 0.8).
``confirm_snr_*`` = smallest SNR at which ≥ 80 % of cycle paths reach P(M1)+P(M2) ≥ 0.8.

Informativeness (brief §3, made operational): the pairwise M1–M0 accuracy of the brief saturates at
≈ (1 + specificity)/2 ≈ 0.75–0.8 even for very strong cycles, because a quarter of strongly persistent M0 paths
look more cyclic than noisy (P_M1 > P_M0) — it measures the M0 prior, not cycle visibility. The decision rule
actually applied to the data is "cycle confirmed if P(M1) + P(M2) ≥ 0.8" (false-alarm rate 1–3 % on M0).
A series is therefore declared **informative for H0/H1 if the reference cycle is confirmed in ≥ 80 % of
paths** under that rule (``informative_H0_H1``); the pairwise accuracy of the brief is kept as
``acc_pair_ref`` (``informative_pairwise``). **Reference cell** (fixed here): T = 50, ρ = 0.97 (Q ≈ 2.1), SNR = 0.25,
i.e. a cycle with standard deviation half that of the background noise — about the size of the
Kondratieff upswing–downswing difference in growth rates reported in the literature (≈ 1 pp on a
2–3 pp year-to-year noise). Minimal detectable SNR = smallest grid SNR with pairwise accuracy ≥ 0.8.

Data-based bound (``snr_bounds_under_noise.csv``): for held-out pure-noise paths, the conformal 95 % upper
bound of SNR under each mechanism — how tightly the data could limit a hidden component if there is none.

Outputs: ``data/processed/paper2/power_m1.csv``, ``power_m3.csv``, ``power_m2.csv``, ``power_summary.csv``;
figure ``figures/paper2/fig_p2_power_maps.png``. Run ``python -m src.p2.power``.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.p2 import features as fe
from src.p2 import simulate as sim
from src.p2.sbi import FIG, MODELS, OUT, SIMS, predict
from src.p2.specs import WINDOWS

T_GRID = (20, 30, 40, 50, 60, 80, 100)
SNR_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
RHO_GRID = (0.90, 0.97, 0.99)
D_GRID = (10, 20, 40)
K_GRID = (1.0, 4.0)
GAMMA_GRID = (-1.0, -0.5, 0.5, 1.0)
RATE_GRID = (1 / 15, 1 / 30, 1 / 60)
REF = {"T": 50, "rho": 0.97, "snr": 0.25}
REPS = 100


def _features(kind: str, kw: dict, B: int, spec, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if kind == "M0":
        z, _ = sim.simulate_group("M0", B, spec.N, rng)
    elif kind == "M1":
        z, _ = sim.m1(B, spec.N, rng, **kw)
    elif kind == "M3":
        z, _ = sim.m3(B, spec.N, rng, **kw)
    elif kind == "M2":
        z, _ = sim.m2(B, spec.N, rng, **kw)
    elif kind == "M4":
        z, _ = sim.m4(B, spec.N, rng, **kw)
    else:
        raise ValueError(kind)
    za, _ = sim.apply_artifacts(z, spec, rng)
    F = fe.compute(za)
    for k, v in kw.items():
        F[k] = v
    F["kind"] = kind
    return F


def load_model(name: str) -> dict:
    with open(MODELS / f"{name}_rf.pkl", "rb") as f:  # written locally by sbi.py
        return pickle.load(f)


def series_power(name: str, reps: int = REPS, seed: int = 0, n_jobs: int = -1) -> dict[str, pd.DataFrame]:
    m = load_model(name)
    spec, rf, cols = m["spec"], m["rf"], m["cols"]
    jobs = [("M0", {}, 2000)]
    jobs += [("M1", {"T": float(T), "rho": r, "snr": s}, reps) for T in T_GRID for s in SNR_GRID for r in RHO_GRID]
    jobs += [("M3", {"D": float(D), "k": k, "snr": s}, reps) for D in D_GRID for k in K_GRID for s in SNR_GRID]
    jobs += [("M2", {"T0": 50.0, "gamma": g, "rho": 0.97, "snr": s}, reps) for g in GAMMA_GRID for s in SNR_GRID]
    jobs += [("M4", {"rate": r, "snr": s}, reps) for r in RATE_GRID for s in SNR_GRID]
    parts = Parallel(n_jobs=n_jobs)(delayed(_features)(k, kw, B, spec, seed + i)
                                    for i, (k, kw, B) in enumerate(jobs))
    F = pd.concat(parts, ignore_index=True)
    P = predict(rf, F, cols)
    F = pd.concat([F.drop(columns=cols, errors="ignore"), P], axis=1)
    F["argmax"] = P.idxmax(axis=1).str[2:]
    m0 = F[F["kind"] == "M0"]
    spec0 = float((m0["P_M0"] > m0["P_M1"]).mean())
    spec0_m3 = float((m0["P_M0"] > m0["P_M3"]).mean())
    spec0_cyc = float((m0["P_M0"] > m0["P_M1"] + m0["P_M2"]).mean())
    false_cyc = float((m0["P_M1"] + m0["P_M2"] >= 0.8).mean())

    m1 = F[F["kind"] == "M1"].groupby(["T", "rho", "snr"])
    t1 = pd.DataFrame({
        "sens_pair": m1.apply(lambda g: (g["P_M1"] > g["P_M0"]).mean()),
        "share_P_ge_0.8": m1.apply(lambda g: (g["P_M1"] >= 0.8).mean()),
        "share_argmax_M1": m1.apply(lambda g: (g["argmax"] == "M1").mean()),
        "share_argmax_cyclic": m1.apply(lambda g: g["argmax"].isin(["M1", "M2"]).mean()),
        "share_Pcyc_ge_0.8": m1.apply(lambda g: (g["P_M1"] + g["P_M2"] >= 0.8).mean()),
        "sens_pair_cyc": m1.apply(lambda g: (g["P_M1"] + g["P_M2"] > g["P_M0"]).mean()),
        "mean_P_M1": m1["P_M1"].mean(),
    }).reset_index()
    t1["spec_pair"] = spec0
    t1["acc_pair"] = (t1["sens_pair"] + spec0) / 2
    t1["spec_pair_cyc"] = spec0_cyc
    t1["acc_pair_cyc"] = (t1["sens_pair_cyc"] + spec0_cyc) / 2
    t1["Q"] = np.pi / (t1["T"] * (1 - t1["rho"]))

    m3 = F[F["kind"] == "M3"].groupby(["D", "k", "snr"])
    t3 = pd.DataFrame({
        "sens_pair": m3.apply(lambda g: (g["P_M3"] > g["P_M0"]).mean()),
        "share_P_ge_0.8": m3.apply(lambda g: (g["P_M3"] >= 0.8).mean()),
        "share_argmax_M3": m3.apply(lambda g: (g["argmax"] == "M3").mean()),
    }).reset_index()
    t3["spec_pair"] = spec0_m3
    t3["acc_pair"] = (t3["sens_pair"] + spec0_m3) / 2

    m2 = F[F["kind"] == "M2"].groupby(["gamma", "snr"])
    t2 = pd.DataFrame({
        "share_M2_over_M1": m2.apply(lambda g: (g["P_M2"] > g["P_M1"]).mean()),
        "share_P_ge_0.8": m2.apply(lambda g: (g["P_M2"] >= 0.8).mean()),
        "share_argmax_M2": m2.apply(lambda g: (g["argmax"] == "M2").mean()),
    }).reset_index()
    m4 = F[F["kind"] == "M4"].groupby(["rate", "snr"])
    t4 = pd.DataFrame({
        "sens_pair": m4.apply(lambda g: (g["P_M4"] > g["P_M0"]).mean()),
        "share_P_ge_0.8": m4.apply(lambda g: (g["P_M4"] >= 0.8).mean()),
        "share_argmax_M4": m4.apply(lambda g: (g["argmax"] == "M4").mean()),
    }).reset_index()
    t4["interval_years"] = (1 / t4["rate"]).round()
    for t in (t1, t2, t3, t4):
        t.insert(0, "series", name)

    ref = t1[(t1["T"] == REF["T"]) & (t1["rho"] == REF["rho"]) & (t1["snr"] == REF["snr"])].iloc[0]
    summ = {"series": name, "N": spec.N, "spec_pair_M0": spec0,
            "acc_pair_ref": float(ref["acc_pair"]), "share_P_ge_0.8_ref": float(ref["share_P_ge_0.8"]),
            "acc_pair_cyc_ref": float(ref["acc_pair_cyc"]), "share_Pcyc_ge_0.8_ref": float(ref["share_Pcyc_ge_0.8"]),
            "false_cyclic_rate_M0": false_cyc,
            "informative_pairwise": bool(ref["acc_pair"] >= 0.8),
            "informative_H0_H1": bool(ref["share_Pcyc_ge_0.8"] >= 0.8 and false_cyc <= 0.05)}
    for T in T_GRID:
        for r in RHO_GRID:
            g = t1[(t1["T"] == T) & (t1["rho"] == r) & (t1["acc_pair"] >= 0.8)]
            summ[f"min_snr_T{T}_rho{r}"] = float(g["snr"].min()) if len(g) else np.nan
            g = t1[(t1["T"] == T) & (t1["rho"] == r) & (t1["share_Pcyc_ge_0.8"] >= 0.8)]
            summ[f"confirm_snr_T{T}_rho{r}"] = float(g["snr"].min()) if len(g) else np.nan
    # H0 confirmation on pure noise (how often the data could say "noise" when it is noise)
    summ["confirm_M0_rate"] = float((m0["P_M0"] >= 0.8).mean())
    # exclusion bounds under the 0.8 decision rule: smallest SNR with ≥ 80 % confirmation (NaN: none ≤ 4)
    for D in D_GRID:
        for k in K_GRID:
            g = t3[(t3["D"] == D) & (t3["k"] == k) & (t3["share_P_ge_0.8"] >= 0.8)]
            summ[f"m3_confirm_snr_D{D}_k{k:g}"] = float(g["snr"].min()) if len(g) else np.nan
    for r in RATE_GRID:
        g = t4[(t4["rate"] == r) & (t4["share_P_ge_0.8"] >= 0.8)]
        summ[f"m4_confirm_snr_every{round(1 / r)}y"] = float(g["snr"].min()) if len(g) else np.nan
    summ["m3_power_ref"] = float(t3[(t3["D"] == 40) & (t3["k"] == 1.0) & (t3["snr"] == REF["snr"])]["share_P_ge_0.8"].iloc[0])
    summ["m4_power_ref"] = float(t4[(np.isclose(t4["rate"], 1 / 30)) & (t4["snr"] == REF["snr"])]["share_P_ge_0.8"].iloc[0])
    summ["informative_H3"] = bool(summ["m3_power_ref"] >= 0.8)
    summ["informative_H4"] = bool(summ["m4_power_ref"] >= 0.8)
    return {"m1": t1, "m3": t3, "m2": t2, "m4": t4, "summary": pd.DataFrame([summ])}


def noise_bounds(name: str) -> pd.DataFrame:
    """Data-based exclusion bound when the truth is pure noise: distribution over held-out M0 paths of the
    conformal 95 % upper bound of SNR under each non-noise mechanism (option A, primary estimand)."""
    m = load_model(name)
    df = pd.read_pickle(SIMS / f"{name}.pkl")  # local reference table written by sbi.py
    X0 = df[(df["split"] == "test") & (df["group"] == "M0")][m["cols"]].to_numpy(np.float32)
    rows = []
    for mech in ("M1", "M2", "M3", "M4"):
        pm = m["param_models"].get(f"{mech}_logSNR")
        if pm is None:
            continue
        ub = np.exp(pm["quantiles"][0.95].predict(X0) + pm["conformal"])
        q = np.quantile(ub, [0.1, 0.5, 0.9])
        rows.append({"series": name, "mechanism": mech, "ub95_p10": q[0], "ub95_median": q[1], "ub95_p90": q[2],
                     "share_ub95_below_ref": float((ub < REF["snr"]).mean())})
    return pd.DataFrame(rows)


def plot_maps(t1: pd.DataFrame, path: Path, rho: float = REF["rho"]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = list(t1["series"].unique())
    ncol = 4
    nrow = int(np.ceil(len(series) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.7 * nrow), squeeze=False)
    for ax, s in zip(axes.flat, series):
        g = t1[(t1["series"] == s) & (t1["rho"] == rho)].pivot(index="snr", columns="T", values="share_Pcyc_ge_0.8")
        im = ax.imshow(g.values, origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.contour(g.values, levels=[0.8], colors="white", linewidths=1.0)
        ax.set_xticks(range(len(g.columns)), [str(int(c)) for c in g.columns], fontsize=6)
        ax.set_yticks(range(len(g.index)), [f"{v:g}" for v in g.index], fontsize=6)
        ax.set_title(s, fontsize=8)
        ax.set_xlabel("period T, years", fontsize=7)
        ax.set_ylabel("SNR", fontsize=7)
        iy = list(g.index).index(REF["snr"])
        ix = list(g.columns).index(REF["T"])
        ax.plot(ix, iy, marker="x", color="red")
    for ax in list(axes.flat)[len(series):]:
        ax.axis("off")
    fig.suptitle(f"Power to confirm a cycle, share of paths with P(M1)+P(M2) ≥ 0.8 (ρ = {rho}); "
                 "white: 0.8 contour; ×: reference cycle (T = 50, SNR = 0.25)", fontsize=9)
    fig.subplots_adjust(hspace=0.45, wspace=0.3)
    fig.colorbar(im, ax=axes, shrink=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", nargs="*", default=list(WINDOWS))
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--jobs", type=int, default=-1)
    a = p.parse_args(argv)
    res = {k: [] for k in ("m1", "m3", "m2", "m4", "summary")}
    for s in a.series:
        r = series_power(s, a.reps, n_jobs=a.jobs)
        for k in res:
            res[k].append(r[k])
        sm = r["summary"].iloc[0]
        print(f"{s}: confirm_ref={sm['share_Pcyc_ge_0.8_ref']:.2f} false={sm['false_cyclic_rate_M0']:.3f} "
              f"acc_pair_ref={sm['acc_pair_ref']:.3f} informative={sm['informative_H0_H1']}", flush=True)
    for k, parts in res.items():
        name = "power_summary.csv" if k == "summary" else f"power_{k}.csv"
        new = pd.concat(parts, ignore_index=True)
        if (OUT / name).exists():  # keep rows of series not rerun
            old = pd.read_csv(OUT / name)
            new = pd.concat([old[~old["series"].isin(a.series)], new], ignore_index=True)
        order = {s: i for i, s in enumerate(WINDOWS)}
        new = new.sort_values("series", key=lambda c: c.map(order), kind="stable")
        new.to_csv(OUT / name, index=False, float_format="%.4f")
    nb = pd.concat([noise_bounds(s) for s in WINDOWS], ignore_index=True)
    nb.to_csv(OUT / "snr_bounds_under_noise.csv", index=False, float_format="%.4f")
    plot_maps(pd.read_csv(OUT / "power_m1.csv"), FIG / "fig_p2_power_maps.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
