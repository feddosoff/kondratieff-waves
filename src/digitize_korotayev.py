"""Digitise Korotayev, Bilyuga & Shishkina (2020), JGS 11(1): 33–63, Fig. 1b, 2 and 8.

Source PDF: ``data/raw/refs/korotayev2020.pdf`` (sociostudies.org). Raster figures are extracted with
``pdfimages -png -f 4 -l 10 korotayev2020.pdf img`` (MiKTeX / poppler) into ``data/raw/refs/``:

    img-001.png  Fig. 1b  world GDP growth 1945–2014, scatter + LOWESS (triweight, 50 %)
    img-002.png  Fig. 2   High income OECD, 1961–2014, line with diamond markers
    img-008.png  Fig. 8   Low & middle income, 1961–2014, line with round markers

Axis calibration uses the gridline pixel positions (detected as rows/columns that are mostly
non-white) mapped to the tick labels read off the figure. Markers are found as connected
components of dark pixels after a morphological opening that removes the 3–4 px connecting
line; each marker centroid is snapped to the nearest integer year. Writes
``data/raw/korotayev2020_fig{1,2,8}.csv`` (year,value) and ``korotayev2020_fig1_lowess.csv``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
REFS = RAW / "refs"


@dataclass(frozen=True)
class Axis:
    """Linear pixel → data map from two reference gridlines."""

    p0: float
    v0: float
    p1: float
    v1: float

    def __call__(self, p):
        return self.v0 + (np.asarray(p, float) - self.p0) * (self.v1 - self.v0) / (self.p1 - self.p0)


@dataclass(frozen=True)
class FigSpec:
    image: str
    x: Axis  # column → year
    y: Axis  # row → percent
    dark: int  # grey level below which a pixel is "marker"
    open_radius: int  # opening radius that removes the connecting line but keeps markers
    years: tuple[int, int]
    rows: tuple[int, int]  # plot-area rows (excludes tick labels below the x axis)


# Gridline pixel positions measured on the extracted images (rows/cols with > 60 % non-white).
SPECS = {
    "fig1": FigSpec("img-001.png", Axis(75, 1940, 579, 2020), Axis(413, 0, 29, 8), dark=60, open_radius=0,
                    years=(1945, 2014), rows=(9, 433)),
    "fig2": FigSpec("img-002.png", Axis(43.5, 1960, 766.5, 2010), Axis(535.5, -4, 19.5, 8), dark=90,
                    open_radius=4, years=(1961, 2014), rows=(21, 534)),
    "fig8": FigSpec("img-008.png", Axis(48.5, 1960, 834.5, 2010), Axis(441.5, -4, 15.5, 10), dark=90,
                    open_radius=5, years=(1961, 2014), rows=(17, 440)),
}


def _disk(r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return xx**2 + yy**2 <= r * r


def digitise(spec: FigSpec) -> pd.Series:
    a = np.asarray(Image.open(REFS / spec.image).convert("L")).astype(int)
    mask = a < spec.dark
    mask[: spec.rows[0]] = False
    mask[spec.rows[1] + 1 :] = False
    if spec.open_radius:
        mask = ndi.binary_opening(mask, structure=_disk(spec.open_radius))
    # Per-year search: neighbouring markers can touch, so look only at a narrow column strip at x(year)
    # and take the longest vertical run of marker pixels there (one marker per year).
    px_per_year = (spec.x.p1 - spec.x.p0) / (spec.x.v1 - spec.x.v0)
    out = {}
    for yr in range(spec.years[0], spec.years[1] + 1):
        c = int(round(spec.x.p0 + (yr - spec.x.v0) * px_per_year))
        r = np.where(mask[:, c - 1 : c + 2].any(1))[0]
        if r.size:
            runs = np.split(r, np.where(np.diff(r) > 1)[0] + 1)
            run = max(runs, key=len)
            if len(run) >= 3:
                out[yr] = float(spec.y(run.mean()))
    return pd.Series(out, name="value")


def digitise_lowess(spec: FigSpec = SPECS["fig1"], lo: int = 60, hi: int = 120) -> pd.Series:
    """Grey LOWESS curve of Fig. 1b: median row of mid-grey pixels in each integer-year column."""
    a = np.asarray(Image.open(REFS / spec.image).convert("L")).astype(int)
    out = {}
    for yr in range(spec.years[0], spec.years[1] + 1):
        c = int(round(spec.x.p0 + (yr - spec.x.v0) * (spec.x.p1 - spec.x.p0) / (spec.x.v1 - spec.x.v0)))
        band = a[30:412, c - 1 : c + 2]
        r = np.where(((band >= lo) & (band <= hi)).any(1))[0]
        if r.size:
            # The curve is ~4 px thick; take the largest contiguous run to ignore anti-aliased dot edges.
            runs = np.split(r, np.where(np.diff(r) > 1)[0] + 1)
            run = max(runs, key=len)
            out[yr] = float(spec.y(30 + run.mean()))
    return pd.Series(out, name="lowess")


def main() -> int:
    for name, spec in SPECS.items():
        s = digitise(spec)
        expected = set(range(spec.years[0], spec.years[1] + 1))
        missing = sorted(expected - set(s.index))
        s.rename("value").rename_axis("year").to_csv(RAW / f"korotayev2020_{name}.csv", float_format="%.3f")
        print(f"{name}: {len(s)} points, missing {missing}")
    lw = digitise_lowess()
    lw.rename_axis("year").to_csv(RAW / "korotayev2020_fig1_lowess.csv", float_format="%.3f")
    print(f"fig1 LOWESS: {len(lw)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
