"""Sanity checks for src/p2/data.py (Paper 2, phase 1 loaders)."""

import numpy as np
import pandas as pd
import pytest

from src.p2 import data


def _series(values, start=1800):
    return pd.Series(values, index=range(start, start + len(values)), dtype=float)


def test_ratio_splice_keeps_base_and_scales_extension():
    base = _series([1.0, 2.0, 4.0])            # 1800–1802
    ext = _series([10.0, 20.0, 30.0], 1801)    # 1801–1803
    out, ratio = data.ratio_splice(base, ext, 1802)
    assert ratio == pytest.approx(0.2)
    assert out.loc[1800:1802].tolist() == [1.0, 2.0, 4.0]
    assert out.loc[1803] == pytest.approx(6.0)
    # growth of the extension is preserved
    assert np.log(out.loc[1803] / out.loc[1802]) == pytest.approx(np.log(30 / 20))


def test_diff_splice_preserves_changes():
    base = _series([5.0, 5.5])
    ext = _series([3.0, 3.2, 2.9], 1801)
    out, off = data.diff_splice(base, ext, 1801)
    assert off == pytest.approx(2.5)
    assert out.diff().loc[1802] == pytest.approx(0.2)


def test_splice_requires_link_year():
    with pytest.raises(ValueError):
        data.ratio_splice(_series([1.0, 2.0]), _series([1.0], 1805), 1801)


def test_detect_interpolated_kinds_and_benchmarks():
    rng = np.random.default_rng(0)
    x = 100 * np.exp(np.cumsum(rng.normal(0, 0.05, 40)))
    s = _series(x)
    s.loc[1805:1809] = np.nan
    s = s.interpolate()                                      # linear in levels, interior 1805–1809
    lx = np.log(s.copy())
    lx.loc[1821:1823] = np.nan
    s = np.exp(lx.interpolate())                             # log-linear, interior 1821–1823
    s.loc[1830:1833] = s.loc[1829]                           # frozen 1830–1833 (+1829 benchmark)
    runs = {(r["kind"], r["start"], r["end"]) for r in data.detect_interpolated(s)}
    assert ("linear", 1805, 1809) in runs
    assert ("loglinear", 1821, 1823) in runs
    assert any(k == "constant" and a <= 1830 and b >= 1832 for k, a, b in runs)
    lin = [r for r in data.detect_interpolated(s) if r["kind"] == "linear" and r["start"] == 1805][0]
    assert lin["benchmarks"] == [1804, 1810]


def test_detect_interpolated_ignores_noise():
    rng = np.random.default_rng(1)
    s = _series(100 * np.exp(np.cumsum(rng.normal(0, 0.05, 200))))
    assert data.detect_interpolated(s) == []


def test_transforms():
    lv = _series([100.0, 110.0, 121.0])
    assert data.transform(lv, "dlog").dropna().tolist() == pytest.approx([100 * np.log(1.1)] * 2)
    assert data.transform(lv, "diff").dropna().tolist() == pytest.approx([10.0, 11.0])
    real = data.transform(lv, "dlog_real", deflator=lv)
    assert real.dropna().abs().max() == pytest.approx(0.0)
    with pytest.raises(ValueError):
        data.transform(lv, "hp")


def test_bank_rate_average_is_day_weighted(tmp_path):
    p = tmp_path / "br.csv"
    p.write_text("date,bank_rate\n01 Jul 21,2.00\n01 Jan 21,1.00\n", encoding="utf-8")
    s = data.bank_rate_annual_average(p, years=range(2021, 2022))
    days_1 = (pd.Timestamp("2021-07-01") - pd.Timestamp("2021-01-01")).days
    assert s.loc[2021] == pytest.approx((days_1 * 1 + (365 - days_1) * 2) / 365)


@pytest.mark.skipif(not data.BOE_EXTRACT.exists(), reason="BoE extract not built")
def test_build_real_files():
    b = data.build()
    lc = b.load_checks.set_index("series")
    assert lc.loc["cpi", "start"] == 1209 and lc.loc["cpi", "end"] == data.END_YEAR
    assert lc.loc["gdp", "start"] == 1270
    assert (lc["internal_gaps"] == 0).all()
    sc = b.splice_checks.set_index("series")
    assert sc.loc["cpi", "overlap_corr"] > 0.99          # BoE CPI = ONS CPI after 1988
    assert sc.loc["bank_rate", "overlap_mean_abs_diff"] < 1e-6  # day-weighting reproduces BoE averages
    assert set(b.artifacts) - {"meta"} == set(b.levels.columns)
