"""Smoke test of the Paper 2 inference pipeline on a tiny reference table."""

import numpy as np

from src.p2 import sbi
from src.p2 import simulate as sim


def test_reference_table_classifier_and_calibration():
    spec = sim.ArtifactSpec("toy", np.arange(1800, 1960), splices=[1900], interp_runs=[(1810, 1814)])
    df = sbi.reference_table(spec, n=60, seed=1, n_jobs=1)
    assert len(df) == 5 * 60
    assert set(df["group"]) == set(sim.GROUPS)
    cols = sbi.feature_columns(df)
    assert len(cols) > 60 and not any(c.startswith(("par_", "nuis_")) for c in cols)
    rf = sbi.train_classifier(df, cols, n_jobs=1)
    te = df[df["split"] == "test"]
    post = sbi.predict(rf, te, cols)
    assert np.allclose(post.sum(1), 1.0)
    s, conf, rel = sbi.calibration_tables(df, post, "toy")
    assert 0 <= s["accuracy"] <= 1 and 0 <= s["ece"] <= 1
    assert "decisive_correct_cyclic" in s
    assert np.allclose(conf[[c for c in conf.columns if c.startswith("M")]].sum(1), 1.0)
