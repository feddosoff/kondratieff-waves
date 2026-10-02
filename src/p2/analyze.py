"""Paper 2, phase 6 (brief v6 §6.2–6.5): apply the registered inference to the real series.

**Guard (brief §8):** the real long series must not be analysed before the OSF registration. ``run`` refuses
to touch ``stationary.csv`` unless ``data/processed/paper2/OSF_REGISTRATION.txt`` exists and contains the
registration URL (``https://osf.io/...``). ``analyze_series`` itself works on any array and is tested on
simulations.

Per series:
1. posterior model probabilities from the trained forest (groups M0–M4) and P(cycle) = P(M1) + P(M2);
2. decision by the registered rules (brief §3, as operationalised in ``power.py``): H0 if P(M0) ≥ 0.8,
   "cycle" if P(M1)+P(M2) ≥ 0.8 (then H1 / H2 if the single model reaches 0.8), H3 if P(M3) ≥ 0.8,
   H4 if P(M4) ≥ 0.8; 0.5–0.8 weak support; otherwise "not determined";
3. parameter posteriors (5 / 50 / 95 %, conformalised) for the parameters of the selected model, and the
   SNR interval under every non-noise mechanism M1–M4 (upper-bound design: the 95 % quantile is the
   registered exclusion bound);
4. posterior predictive check (§6.5): the 2 % of reference-table paths of the selected group closest to the
   data in standardised feature space; the data are rejected as an outlier if their Mahalanobis distance
   exceeds the 99 % quantile of the same distance for those paths, or if > 10 % of features fall outside
   the paths' 0.5–99.5 % range.

Run (after registration only): ``python -m src.p2.analyze``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.p2 import features as fe
from src.p2 import simulate as sim
from src.p2.power import load_model
from src.p2.sbi import OUT, PARAMS, SIMS, predict
from src.p2.specs import PREREGISTERED, WINDOWS

GUARD = OUT / "OSF_REGISTRATION.txt"
SINGLE = {"M0": "H0", "M1": "H1", "M2": "H2", "M3": "H3", "M4": "H4"}


def registration_url(path: Path = GUARD) -> str | None:
    if not path.exists():
        return None
    m = re.search(r"https://osf\.io/\S+", path.read_text(encoding="utf-8"))
    return m.group(0) if m else None


def decide(post: dict[str, float]) -> tuple[str, str]:
    """(decision, strength) from group posteriors by the registered rules."""
    cyc = post.get("M1", 0.0) + post.get("M2", 0.0)
    best = max(post, key=post.get)
    if cyc >= 0.8:
        sub = "H1" if post["M1"] >= 0.8 else "H2" if post["M2"] >= 0.8 else "cycle (H1/H2 not separable)"
        return sub, "strong"
    if post[best] >= 0.8:
        return SINGLE[best], "strong"
    cand = {**post, "cycle": cyc}
    top = max(cand, key=cand.get)
    if cand[top] >= 0.5:
        return SINGLE.get(top, "cycle"), "weak"
    return "not determined", "none"


def ppc(F_real: pd.DataFrame, ref: pd.DataFrame, group: str, cols: list[str], share: float = 0.02) -> dict:
    sub = ref[ref["group"] == group]
    X = sub[cols].to_numpy(float)
    x = F_real[cols].to_numpy(float)[0]
    ok = np.isfinite(x) & np.isfinite(X).all(0)
    X, x = X[:, ok], x[ok]
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Zs, zx = (X - mu) / sd, (x - mu) / sd
    d = np.sqrt(((Zs - zx) ** 2).sum(1))
    from sklearn.covariance import LedoitWolf

    near = Zs[np.argsort(d)[: max(100, int(share * len(d)))]]
    # covariance from one half of the neighbours (shrunk), reference distances from the other half: an
    # in-sample reference would make every new point look like an outlier
    A, Bh = near[0::2], near[1::2]
    lw = LedoitWolf().fit(A)
    c, inv = lw.location_, np.linalg.pinv(lw.covariance_)
    md = lambda v: float(np.sqrt((v - c) @ inv @ (v - c)))
    d_near = np.array([md(v) for v in Bh])
    d_x = md(zx)
    lo, hi = np.quantile(near, 0.005, axis=0), np.quantile(near, 0.995, axis=0)
    out_share = float(((zx < lo) | (zx > hi)).mean())
    return {"ppc_mahalanobis": d_x, "ppc_p": float((d_near >= d_x).mean()),
            "ppc_share_features_outside_99": out_share,
            "ppc_reject": bool(d_x > np.quantile(d_near, 0.99) or out_share > 0.10)}


def analyze_series(z: np.ndarray, name: str, ref: pd.DataFrame | None = None) -> dict:
    """Inference for one stationary series ``z`` already cut to its registered window."""
    m = load_model(name)
    spec, rf, cols = m["spec"], m["rf"], m["cols"]
    z = np.asarray(z, float)
    if len(z) != spec.N or not np.isfinite(z).all():
        raise ValueError(f"{name}: expected {spec.N} finite values, got {len(z)}")
    q = np.quantile(z, [0.01, 0.99])                     # same winsorisation as the artefact model
    F = fe.compute(np.clip(z, *q)[None, :])
    post = predict(rf, F, cols).iloc[0]
    post = {c[2:]: float(v) for c, v in post.items()}
    decision, strength = decide(post)
    res = {"series": name, "N": spec.N, **{f"P_{k}": v for k, v in post.items()},
           "P_cycle": post["M1"] + post["M2"], "decision": decision, "strength": strength}
    best = max(post, key=post.get)
    for key, (group, _par, _tf) in PARAMS.items():
        # parameters of the selected model; SNR bounds of every mechanism (option A estimand)
        if key not in m["param_models"] or (group != best and not key.endswith("_logSNR")):
            continue
        pm = m["param_models"][key]
        X = F[cols].to_numpy(np.float32)
        lo, md_, hi = (float(pm["quantiles"][qq].predict(X)[0]) for qq in (0.05, 0.5, 0.95))
        res.update({f"{key}_q05": lo - pm["conformal"], f"{key}_q50": md_, f"{key}_q95": hi + pm["conformal"]})
    if ref is not None:
        res.update(ppc(F, ref, best, cols))
    return res


def load_window(name: str) -> np.ndarray:
    w = WINDOWS[name]
    st = pd.read_csv(OUT / "stationary.csv", index_col="year")
    return st.loc[w["start"]:w["end"], name].to_numpy(float)


def run(series: list[str]) -> pd.DataFrame:
    url = registration_url()
    if url is None:
        raise SystemExit("Refusing to analyse the real series: no OSF registration URL in "
                         f"{GUARD} (brief v6 §8). Register first.")
    rows = []
    for name in series:
        ref = pd.read_pickle(SIMS / f"{name}.pkl")  # local reference table written by sbi.py
        r = analyze_series(load_window(name), name, ref)
        r["registration"] = url
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_p2.csv", index=False, float_format="%.4f")
    return df


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", nargs="*", default=PREREGISTERED)
    run(p.parse_args(argv).series)
    return 0


if __name__ == "__main__":
    sys.exit(main())
