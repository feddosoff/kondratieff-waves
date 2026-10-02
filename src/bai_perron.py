"""Step 7: structural breaks in the raw f(t) — change-point detection via ``ruptures``.

Applied to the **raw** f(t) (before LOESS). Because f(t) is NaN outside significant
regions and ``ruptures`` cannot take NaN, the search runs on the **longest contiguous
run of valid points**; if it is shorter than ``2·min_size`` the result is "insufficient
data". ``Pelt`` does not cap the number of breaks, so ``Dynp`` (exact, ``n_bkps ≤ 2``) is
used with the elbow rule on the cost-vs-breaks curve; ``Binseg`` is the fallback on
long segments. Cost: ``rbf`` (main) and ``l2`` (robustness).

For publication: "change-point detection (Bai & Perron 1998 methodology, implemented via
ruptures)". Caveat: f(t) is a numerical derivative of a phase; some breaks may be
differentiation artefacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BreakResult:
    segment: tuple[int, int] | None       # (year_start, year_end) of the analysed run
    n_valid: int
    costs: dict[int, float]               # total cost for n_bkps = 0, 1, 2
    n_breaks: int
    break_years: list[int]
    model: str
    note: str = ""
    extra: dict = field(default_factory=dict)


def longest_valid_run(f_t: np.ndarray) -> tuple[int, int] | None:
    """(start, end+1) indices of the longest contiguous finite run; None if empty."""
    v = np.isfinite(f_t)
    best, cur_start = None, None
    for i, ok in enumerate(list(v) + [False]):
        if ok and cur_start is None:
            cur_start = i
        elif not ok and cur_start is not None:
            if best is None or i - cur_start > best[1] - best[0]:
                best = (cur_start, i)
            cur_start = None
    return best


def elbow(costs: dict[int, float], min_rel_gain: float = 0.15) -> int:
    """Smallest k such that adding break k+1 reduces the cost by less than ``min_rel_gain`` of the current cost."""
    ks = sorted(costs)
    for k in ks[:-1]:
        if costs[k] <= 0:
            return k
        gain = (costs[k] - costs[k + 1]) / costs[k]
        if gain < min_rel_gain:
            return k
    return ks[-1]


def breakpoints(f_t: np.ndarray, years: np.ndarray, model: str = "rbf", min_size: int = 30,
                max_breaks: int = 2, min_rel_gain: float = 0.15) -> BreakResult:
    import ruptures as rpt

    run = longest_valid_run(f_t)
    if run is None or run[1] - run[0] < 2 * min_size:
        n = 0 if run is None else run[1] - run[0]
        return BreakResult(None if run is None else (int(years[run[0]]), int(years[run[1] - 1])),
                           n, {}, 0, [], model, note=f"insufficient data: longest valid run {n} < {2 * min_size}")
    a, b = run
    y = f_t[a:b].reshape(-1, 1)
    algo = rpt.Dynp(model=model, min_size=min_size, jump=1).fit(y)
    costs = {0: float(algo.cost.sum_of_costs([len(y)]))}
    cand = {}
    kmax = min(max_breaks, len(y) // min_size - 1)
    for k in range(1, kmax + 1):
        try:
            bk = algo.predict(n_bkps=k)
        except Exception as e:  # pragma: no cover - ruptures raises on infeasible k
            break
        costs[k] = float(algo.cost.sum_of_costs(bk))
        cand[k] = bk
    k = elbow(costs, min_rel_gain)
    bys = [int(years[a + i]) for i in cand.get(k, [])[:-1]] if k else []
    return BreakResult((int(years[a]), int(years[b - 1])), b - a, costs, k, bys, model,
                       extra={"candidates": {kk: [int(years[a + i]) for i in v[:-1]] for kk, v in cand.items()}})


def plot_breaks(f_t: np.ndarray, f_smooth: np.ndarray, years: np.ndarray, results: list[BreakResult], path, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(years, f_t, ".", color="C0", ms=4, label="f(t), raw (breaks estimated on this)")
    ax.plot(years, f_smooth, color="C3", lw=2, label="LOESS span 0.1 (display)")
    colors = {"rbf": "k", "l2": "C2"}
    for r in results:
        for i, by in enumerate(r.break_years):
            ax.axvline(by, color=colors.get(r.model, "k"), ls="--", lw=1.2,
                       label=f"break ({r.model}): {by}" if i == 0 else f"break ({r.model}): {by}")
        if r.segment:
            ax.axvspan(r.segment[0], r.segment[1], color="0.95", zorder=0)
    ax.set_ylim(0, 1 / 20)
    ax.set_ylabel("f(t), 1/year")
    ax.set_xlabel(f"year ({years.min()}–{years.max()})")
    ax.set_title(title or "Change points in f(t) (Dynp, min segment 30 y, ≤ 2 breaks)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
