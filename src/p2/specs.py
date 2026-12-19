"""Paper 2: analysis windows and artefact specifications of the real series (input to the simulator).

Windows are fixed here, before any analysis (brief v6 §8):

* ``cpi``          1210–2024  inflation; Clark/Schumpeter–Gilboy segment ≤ 1750 treated as reconstructed
* ``gdp``          1271–2024  growth; Broadberry et al. segment ≤ 1819 treated as reconstructed
* ``consol``       1709–2024  change in long yield (starts after the frozen 1704–1708 new-issue yields)
* ``shares``       1701–2024  real share-price growth (index / CPI): CPI splices and interpolations included
* ``coal``         1830–2024  growth; 1700–1828 is pure benchmark interpolation → excluded; ≤ 1853 reconstructed
* ``patents_eng``  1701–1851  growth of log(1 + patents)
* ``patents_us``   1791–2020  growth of patents (US; secondary); phase test already run in src/patents.py, so excluded from the planned H6
* ``p1_world``     1871–2024  Paper 1 world aggregate (already analysed in Paper 1 → not pre-registered;
                              used for power maps only, to show what Paper 1 could detect)

Excluded: ``bank_rate`` (administered rate, frozen at 5 % 1720–1821 and for long spells later — not a
realisation of any of M0–M4; the long-rate metric is ``consol``), ``population`` (control).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.p2.simulate import ArtifactSpec

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "data" / "processed" / "paper2" / "artifacts.yaml"

WINDOWS: dict[str, dict] = {
    "cpi": {"start": 1210, "end": 2024, "reconstructed_until": 1750, "from": ["cpi"]},
    "gdp": {"start": 1271, "end": 2024, "reconstructed_until": 1819, "from": ["gdp"]},
    "consol": {"start": 1709, "end": 2024, "reconstructed_until": None, "from": ["consol"]},
    "shares": {"start": 1701, "end": 2024, "reconstructed_until": None, "from": ["shares", "cpi"]},
    "coal": {"start": 1830, "end": 2024, "reconstructed_until": 1853, "from": ["coal"]},
    "patents_eng": {"start": 1701, "end": 1851, "reconstructed_until": None, "from": ["patents_eng"]},
    "patents_us": {"start": 1791, "end": 2020, "reconstructed_until": None, "from": ["patents_us"]},
    "p1_world": {"start": 1871, "end": 2024, "reconstructed_until": None, "from": []},
}
PREREGISTERED = [k for k in WINDOWS if k != "p1_world"]


def load_artifacts(path: Path = ARTIFACTS) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_spec(name: str, artifacts: dict | None = None) -> ArtifactSpec:
    w = WINDOWS[name]
    artifacts = load_artifacts() if artifacts is None and w["from"] else (artifacts or {})
    lo, hi = w["start"], w["end"]
    splices, interp, frozen = set(), [], []
    for src in w["from"]:
        a = artifacts[src]
        splices |= {y for y in a.get("splices", []) if lo < y <= hi}
        for r in a.get("interpolated_runs", []):
            if r["end"] >= lo and r["start"] <= hi:
                interp.append((max(r["start"], lo), min(r["end"], hi)))
        for r in a.get("frozen_runs", []):
            if r["end"] >= lo and r["start"] <= hi:
                frozen.append((max(r["start"], lo), min(r["end"], hi)))
    return ArtifactSpec(name=name, years=np.arange(lo, hi + 1), splices=sorted(splices),
                        reconstructed_until=w["reconstructed_until"], interp_runs=sorted(interp),
                        frozen_runs=sorted(frozen))


def all_specs() -> dict[str, ArtifactSpec]:
    art = load_artifacts()
    return {k: make_spec(k, art) for k in WINDOWS}
