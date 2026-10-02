"""Paper 2, phase 3 (brief v6 §6.2–6.3): reference tables, ABC random-forest model choice, parameter
posteriors, calibration on held-out simulations.

For each series (``specs.WINDOWS``) a reference table is simulated with that series' length and artefact
model: ``n`` paths per model group M0–M4 (equal prior 1/5; sub-models equally split), each passed through
``simulate.apply_artifacts`` and ``features.compute``. A random forest (500 trees) is trained on the
training part; posterior model probabilities = forest class probabilities (ABC-RF, Pudlo et al. 2016,
here without the second OOB-error forest — instead their calibration is checked directly on held-out
simulations: reliability table, confusion matrix, Brier score).

Parameters (§6.3): gradient-boosting quantile regression (5 / 50 / 95 %) inside the relevant model group
(T, Q for M1; γ for M2; k, D for M3; d for M0b). Raw boosting intervals under-cover (≈ 0.85 for a nominal
0.90), so they are conformalised on half of the held-out simulations and coverage is measured on the other
half (a simple stand-in for SBC).

Outputs: ``data/processed/paper2/sims/<series>.pkl`` (git-ignored), ``models/<series>_rf.pkl`` (git-ignored),
``data/processed/paper2/sbi_calibration.csv``, ``sbi_confusion.csv``, ``sbi_reliability.csv``,
``sbi_param_coverage.csv``, ``figures/paper2/fig_p2_reliability.png``.

Run ``python -m src.p2.sbi --n 20000`` (``--series cpi gdp`` to restrict).
Pickle files are written and read only by this pipeline on the local machine (no external input).
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.p2 import features as fe
from src.p2 import simulate as sim
from src.p2.specs import WINDOWS, all_specs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "paper2"
SIMS = OUT / "sims"
MODELS = OUT / "models"
FIG = ROOT / "figures" / "paper2"
CHUNK = 250
TEST_SHARE = 0.15
PARAMS = {  # target: (group, transform name, column)
    "M1_logT": ("M1", "T", np.log),
    "M1_logQ": ("M1", "Q", np.log),
    "M2_gamma": ("M2", "gamma", lambda x: x),
    "M3_logk": ("M3", "k", np.log),
    "M3_D": ("M3", "D", lambda x: x),
    "M0b_d": ("M0", "d", lambda x: x),
    # signal strength inside each non-noise mechanism: upper quantiles give the data-based exclusion bound
    # of the upper-bound design (option A, registration draft §1)
    "M1_logSNR": ("M1", "snr", np.log),
    "M2_logSNR": ("M2", "snr", np.log),
    "M3_logSNR": ("M3", "snr", np.log),
    "M4_logSNR": ("M4", "snr", np.log),
}


def _chunk(group: str, B: int, spec: sim.ArtifactSpec, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z, p = sim.simulate_group(group, B, spec.N, rng)
    za, nuis = sim.apply_artifacts(z, spec, rng)
    F = fe.compute(za)
    P = pd.DataFrame({f"par_{k}": v for k, v in p.items()})
    N_ = pd.DataFrame({f"nuis_{k}": v for k, v in nuis.items()})
    out = pd.concat([F, P, N_], axis=1)
    out.insert(0, "group", group)
    return out


def reference_table(spec: sim.ArtifactSpec, n: int, seed: int = 0, n_jobs: int = -1) -> pd.DataFrame:
    jobs = []
    for gi, g in enumerate(sim.GROUPS):
        for c in range(int(np.ceil(n / CHUNK))):
            B = min(CHUNK, n - c * CHUNK)
            jobs.append((g, B, seed * 1_000_003 + gi * 10_007 + c))
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(g, B, spec, s) for g, B, s in jobs)
    df = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(seed + 17)
    df["split"] = np.where(rng.random(len(df)) < TEST_SHARE, "test", "train")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if not c.startswith(("par_", "nuis_")) and c not in ("group", "split")]
    return [c for c in cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]


def train_classifier(df: pd.DataFrame, cols: list[str], n_jobs: int = -1, seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier

    tr = df[df["split"] == "train"]
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt", n_jobs=n_jobs,
                                random_state=seed)
    rf.fit(tr[cols].to_numpy(np.float32), tr["group"].to_numpy())
    return rf


def predict(rf, F: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    proba = rf.predict_proba(F[cols].to_numpy(np.float32))
    return pd.DataFrame(proba, columns=[f"P_{c}" for c in rf.classes_], index=F.index)


def calibration_tables(df: pd.DataFrame, post: pd.DataFrame, name: str):
    te = df.loc[post.index]
    y = te["group"].to_numpy()
    classes = [c[2:] for c in post.columns]
    P = post.to_numpy()
    pred = np.array(classes)[P.argmax(1)]
    conf = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred"), normalize="index")
    conf = conf.reindex(index=classes, columns=classes, fill_value=0.0)
    conf.insert(0, "series", name)
    onehot = (y[:, None] == np.array(classes)[None, :]).astype(float)
    brier = float(((P - onehot) ** 2).sum(1).mean())
    rel = []
    bins = np.linspace(0, 1, 11)
    for j, c in enumerate(classes):
        b = np.clip(np.digitize(P[:, j], bins) - 1, 0, 9)
        for k in range(10):
            m = b == k
            if m.sum():
                rel.append({"series": name, "model": c, "bin_lo": bins[k], "bin_hi": bins[k + 1], "n": int(m.sum()),
                            "mean_pred": float(P[m, j].mean()), "freq": float(onehot[m, j].mean())})
    rel = pd.DataFrame(rel)
    # expected calibration error (weighted |freq − pred|) and decisions at the 0.8 threshold
    ece = float((rel["n"] * (rel["freq"] - rel["mean_pred"]).abs()).sum() / rel["n"].sum())
    hi = P.max(1) >= 0.8
    summary = {"series": name, "n_test": len(y), "accuracy": float((pred == y).mean()), "brier": brier,
               "ece": ece, "share_decisive_0.8": float(hi.mean()),
               "accuracy_when_decisive": float((pred[hi] == y[hi]).mean()) if hi.any() else np.nan}
    for c in classes:
        m = y == c
        summary[f"recall_{c}"] = float((pred[m] == c).mean())
        summary[f"decisive_correct_{c}"] = float(((pred == c) & hi & m).sum() / m.sum())
    # union "a cycle exists" = M1 ∪ M2 (constant or drifting period)
    if {"M1", "M2"} <= set(classes):
        pc = P[:, classes.index("M1")] + P[:, classes.index("M2")]
        cyc = np.isin(y, ["M1", "M2"])
        summary["decisive_correct_cyclic"] = float((pc[cyc] >= 0.8).mean())
        for c in ("M0", "M3", "M4"):
            summary[f"false_cyclic_from_{c}"] = float((pc[y == c] >= 0.8).mean())
    return summary, conf, rel


def train_param_models(df: pd.DataFrame, cols: list[str], seed: int = 0):
    """Quantile gradient boosting per parameter; returns models and held-out coverage of the 90 % interval."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    models, cov = {}, []
    for key, (group, par, tf) in PARAMS.items():
        col = f"par_{par}"
        if col not in df:
            continue
        sub = df[(df["group"] == group) & df[col].notna()]
        tr, te = sub[sub["split"] == "train"], sub[sub["split"] == "test"]
        if len(tr) < 200 or len(te) < 50:
            continue
        ytr, yte = tf(tr[col].to_numpy()), tf(te[col].to_numpy())
        qs = {}
        for q in (0.05, 0.5, 0.95):
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.08,
                                              random_state=seed)
            m.fit(tr[cols].to_numpy(np.float32), ytr)
            qs[q] = m
        Xte = te[cols].to_numpy(np.float32)
        lo, md, hi = (qs[q].predict(Xte) for q in (0.05, 0.5, 0.95))
        # conformalised quantile regression (Romano et al. 2019): first half of the held-out set calibrates
        # the widening q̂, the second half measures coverage
        half = np.arange(len(te)) % 2 == 0
        score = np.maximum(lo - yte, yte - hi)[half]
        level = min(1.0, 0.9 * (1 + 1 / half.sum()))
        qhat = float(np.quantile(score, level))
        ev = ~half
        lo_c, hi_c = lo - qhat, hi + qhat
        prior_w = np.quantile(ytr, 0.95) - np.quantile(ytr, 0.05)
        cov.append({"param": key, "n_eval": int(ev.sum()),
                    "coverage_90_raw": float(((yte >= lo) & (yte <= hi))[ev].mean()),
                    "coverage_90": float(((yte >= lo_c) & (yte <= hi_c))[ev].mean()),
                    "conformal_widening": qhat,
                    "median_width_90": float(np.median(hi_c - lo_c)), "prior_width_90": float(prior_w),
                    "width_ratio": float(np.median(hi_c - lo_c) / prior_w),
                    "corr_median_truth": float(np.corrcoef(md, yte)[0, 1])})
        models[key] = {"quantiles": qs, "conformal": qhat}
    return models, pd.DataFrame(cov)


def plot_reliability(rel: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = list(rel["series"].unique())
    fig, axes = plt.subplots(1, len(series), figsize=(2.6 * len(series), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, series):
        r = rel[rel["series"] == s]
        for m, g in r.groupby("model"):
            ax.plot(g["mean_pred"], g["freq"], marker=".", lw=0.8, label=m)
        ax.plot([0, 1], [0, 1], color="grey", lw=0.6, ls="--")
        ax.set_title(s, fontsize=8)
        ax.set_xlabel("predicted P", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("observed frequency", fontsize=7)
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(series: list[str], n: int, seed: int = 0, n_jobs: int = -1, reuse: bool = True) -> None:
    SIMS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    specs = all_specs()
    summ, confs, rels, covs = [], [], [], []
    for name in series:
        t0 = time.time()
        path = SIMS / f"{name}.pkl"
        if reuse and path.exists():
            df = pd.read_pickle(path)  # our own local, git-ignored reference table — not external input
        else:
            df = reference_table(specs[name], n, seed=seed + zlib.crc32(name.encode()) % 1000, n_jobs=n_jobs)
            df.to_pickle(path)
        t1 = time.time()
        cols = feature_columns(df)
        rf = train_classifier(df, cols, n_jobs=n_jobs, seed=seed)
        te = df[df["split"] == "test"]
        post = predict(rf, te, cols)
        s, conf, rel = calibration_tables(df, post, name)
        pm, cov = train_param_models(df, cols, seed=seed)
        cov.insert(0, "series", name)
        s.update({"n_per_group": int((df["group"] == "M0").sum()), "n_features": len(cols),
                  "sim_seconds": round(t1 - t0), "fit_seconds": round(time.time() - t1)})
        summ.append(s)
        confs.append(conf.reset_index())
        rels.append(rel)
        covs.append(cov)
        with open(MODELS / f"{name}_rf.pkl", "wb") as f:
            pickle.dump({"rf": rf, "cols": cols, "param_models": pm, "spec": specs[name]}, f)
        print(f"{name}: N={specs[name].N} acc={s['accuracy']:.3f} ece={s['ece']:.3f} "
              f"decisive={s['share_decisive_0.8']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    for fname, parts in (("sbi_calibration.csv", [pd.DataFrame(summ)]), ("sbi_confusion.csv", confs),
                         ("sbi_reliability.csv", rels), ("sbi_param_coverage.csv", covs)):
        new = pd.concat(parts, ignore_index=True)
        p = OUT / fname
        if p.exists():  # keep rows of series not rerun
            old = pd.read_csv(p)
            new = pd.concat([old[~old["series"].isin(series)], new], ignore_index=True)
        new.to_csv(p, index=False, float_format="%.4f")
    plot_reliability(pd.read_csv(OUT / "sbi_reliability.csv"), FIG / "fig_p2_reliability.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", nargs="*", default=list(WINDOWS))
    p.add_argument("--n", type=int, default=20000, help="simulations per model group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--no-reuse", action="store_true", help="re-simulate even if the reference table exists")
    a = p.parse_args(argv)
    run(a.series, a.n, a.seed, a.jobs, reuse=not a.no_reuse)
    return 0


if __name__ == "__main__":
    sys.exit(main())
