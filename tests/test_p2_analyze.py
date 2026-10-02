"""Phase-6 inference code, exercised on simulations only (real series are off-limits before registration)."""

import numpy as np
import pandas as pd
import pytest

from src.p2 import analyze, sbi
from src.p2 import simulate as sim

HAVE_MODEL = (sbi.MODELS / "cpi_rf.pkl").exists() and (sbi.SIMS / "cpi.pkl").exists()


def test_decide_rules():
    assert analyze.decide({"M0": 0.85, "M1": 0.05, "M2": 0.05, "M3": 0.03, "M4": 0.02}) == ("H0", "strong")
    assert analyze.decide({"M0": 0.1, "M1": 0.45, "M2": 0.4, "M3": 0.03, "M4": 0.02})[0].startswith("cycle")
    assert analyze.decide({"M0": 0.05, "M1": 0.85, "M2": 0.05, "M3": 0.03, "M4": 0.02}) == ("H1", "strong")
    assert analyze.decide({"M0": 0.6, "M1": 0.1, "M2": 0.1, "M3": 0.1, "M4": 0.1}) == ("H0", "weak")
    assert analyze.decide({"M0": 0.3, "M1": 0.1, "M2": 0.1, "M3": 0.25, "M4": 0.25}) == ("not determined", "none")


def test_guard_refuses_without_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "GUARD", tmp_path / "OSF_REGISTRATION.txt")
    with pytest.raises(SystemExit):
        analyze.run(["cpi"])
    (tmp_path / "OSF_REGISTRATION.txt").write_text("pending", encoding="utf-8")
    assert analyze.registration_url(tmp_path / "OSF_REGISTRATION.txt") is None


@pytest.mark.skipif(not HAVE_MODEL, reason="trained cpi model not available (run python -m src.p2.sbi)")
def test_analyze_simulated_cycle_and_noise():
    spec = analyze.load_model("cpi")["spec"]
    rng = np.random.default_rng(42)
    ref = pd.read_pickle(sbi.SIMS / "cpi.pkl")  # local reference table written by sbi.py
    z, _ = sim.m1(1, spec.N, rng, T=40.0, rho=0.99, snr=4.0)
    za, _ = sim.apply_artifacts(z, spec, rng)
    r = analyze.analyze_series(za[0], "cpi", ref)
    assert r["P_cycle"] > 0.8
    assert 25 < np.exp(r["M1_logT_q50"]) < 60 if "M1_logT_q50" in r else True
    assert not r["ppc_reject"]
    z, _ = sim.ar1(1, spec.N, rng, phi=0.2)
    za, _ = sim.apply_artifacts(z, spec, rng)
    r0 = analyze.analyze_series(za[0], "cpi", ref)
    assert r0["P_cycle"] < 0.5
