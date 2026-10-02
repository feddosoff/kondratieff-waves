"""Paper 2, phase 2 (brief v6 §2): simulator of the generating mechanisms M0–M4 and of data artefacts.

Every generator returns a batch ``z`` of shape (B, N) — the stationary component (growth / inflation / change
in yield) — plus a dict of the true parameters (arrays of length B). Scale is arbitrary: the feature step
standardises every series, so only ratios (SNR, regime contrasts) matter.

Mechanisms (groups used for model choice; sub-models are equally weighted inside a group)
--------------------------------------------------------------------------------------------
M0  Slutsky–Yule, no cycle:     M0a AR(1) φ ~ U(−0.2, 0.95); M0b ARFIMA(0,d,0) d ~ U(0, 0.45);
                                M0c AR(2) with real roots r1, r2 ~ U(−0.5, 0.95)
M1  Harvey stochastic cycle:    log T ~ U(log 15, log 120), ρ ~ U(0.80, 0.995), SNR ~ LogU(0.1, 10),
                                plus an M0 background (any of M0a–c)
M2  drifting-frequency cycle:   M2 smooth T(t) = T0·exp(−γ (t−t0)/N), γ ~ U(−1.5, 1.5) with
                                |T_end/T0 − 1| ≥ 0.2; M2' (``M2b``) one period change at τ ~ U(0.2N, 0.8N)
M3  semi-Markov regimes:        K ∈ {2, 3}, gamma durations with mean D ~ U(8, 60) and shape k ~ LogU(0.5, 8),
                                regime means with SNR ~ LogU(0.1, 10), regime scale factors ~ LogU(0.7, 1.4)
M4  diffusion pulses:           Hawkes/Poisson arrivals, total rate ~ U(1/60, 1/15) per year, branching
                                η ~ U(0, 0.7); asymmetric logistic-derivative pulses, τ ~ U(5, 20),
                                skew a ~ U(−0.7, 0.7); amplitudes LogNormal(0, 0.5); SNR ~ LogU(0.1, 10)

SNR = var(signal) / var(background) for M1–M4 (theoretical variance for M1/M2, sample variance otherwise).
Q of the Harvey cycle: Q = f0/FWHM ≈ π / (T (1 − ρ)).

Artefact model (brief §2.6), ``apply_artifacts``: segment variance factors at splices → moving-average smoothing
of the reconstructed segment (window w ~ U{1..11}) → measurement noise in log levels decaying over time →
benchmark interpolation (growth replaced by its mean over each interpolated stretch; frozen stretches → 0) →
level jumps at splice years → winsorisation 1/99 %.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GROUPS = ("M0", "M1", "M2", "M3", "M4")
SUBMODELS = {"M0": ("M0a", "M0b", "M0c"), "M1": ("M1",), "M2": ("M2", "M2b"), "M3": ("M3",), "M4": ("M4",)}
BURN = 300

PRIORS = {
    "phi_ar1": (-0.2, 0.95),
    "d_arfima": (0.0, 0.45),
    "root_ar2": (-0.5, 0.95),
    "T": (15.0, 120.0),          # log-uniform
    "rho": (0.80, 0.995),
    "snr": (0.1, 10.0),          # log-uniform
    "gamma": (-1.5, 1.5),
    "min_rel_change": 0.2,
    "D": (8.0, 60.0),
    "k": (0.5, 8.0),             # log-uniform
    "regime_scale": (0.7, 1.4),  # log-uniform
    "pulse_rate": (1 / 60, 1 / 15),
    "branching": (0.0, 0.7),
    "tau": (5.0, 20.0),
    "skew": (-0.7, 0.7),
}


def _logu(rng, lo, hi, size):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


def _scale(prior_scale: float, lo: float, hi: float) -> tuple[float, float]:
    """Narrow (prior_scale < 1) or widen (> 1) a prior interval around its centre (sensitivity §6.8)."""
    if prior_scale == 1.0:
        return lo, hi
    c, h = (lo + hi) / 2, (hi - lo) / 2 * prior_scale
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------------
# M0 family (also used as background)
# ---------------------------------------------------------------------------------------------------------
def ar1(B, N, rng, phi=None):
    phi = rng.uniform(*PRIORS["phi_ar1"], B) if phi is None else np.broadcast_to(phi, (B,)).astype(float)
    e = rng.standard_normal((B, N + BURN))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0] / np.sqrt(1 - phi**2)
    for t in range(1, N + BURN):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x[:, BURN:], {"phi": phi}


def arfima(B, N, rng, d=None, M=2000):
    """ARFIMA(0,d,0) by truncated MA(∞) (M coefficients), FFT convolution."""
    d = rng.uniform(*PRIORS["d_arfima"], B) if d is None else np.broadcast_to(d, (B,)).astype(float)
    k = np.arange(1, M)
    psi = np.ones((B, M))
    psi[:, 1:] = np.cumprod((k[None, :] - 1 + d[:, None]) / k[None, :], axis=1)
    e = rng.standard_normal((B, N + M))
    n = 2 ** int(np.ceil(np.log2(N + 2 * M)))
    x = np.fft.irfft(np.fft.rfft(e, n) * np.fft.rfft(psi, n), n)[:, M:M + N]
    return x, {"d": d}


def ar2_real(B, N, rng, roots=None):
    if roots is None:
        r = rng.uniform(*PRIORS["root_ar2"], (B, 2))
    else:
        r = np.broadcast_to(roots, (B, 2)).astype(float)
    p1, p2 = r.sum(1), -r.prod(1)
    e = rng.standard_normal((B, N + BURN))
    x = np.zeros_like(e)
    for t in range(2, N + BURN):
        x[:, t] = p1 * x[:, t - 1] + p2 * x[:, t - 2] + e[:, t]
    return x[:, BURN:], {"phi1": p1, "phi2": p2}


def background(B, N, rng):
    """Background u_t for M1–M4: each row is drawn from M0a / M0b / M0c with equal probability."""
    kind = rng.integers(0, 3, B)
    u = np.empty((B, N))
    for j, f in enumerate((ar1, arfima, ar2_real)):
        idx = np.flatnonzero(kind == j)
        if len(idx):
            u[idx] = f(len(idx), N, rng)[0]
    u /= u.std(axis=1, keepdims=True)
    return u, {"bg_kind": kind}


# ---------------------------------------------------------------------------------------------------------
# M1 / M2: Harvey stochastic cycle with constant or time-varying frequency
# ---------------------------------------------------------------------------------------------------------
def harvey_cycle(lam: np.ndarray, rho: np.ndarray, rng) -> np.ndarray:
    """ψ_t = ρ R(λ_t) ψ_{t−1} + κ_t; lam shape (B, N+BURN), rho (B,). Unit innovation variance."""
    B, L = lam.shape
    psi, psis = np.zeros(B), np.zeros(B)
    out = np.empty((B, L))
    k1, k2 = rng.standard_normal((2, B, L))
    for t in range(L):
        c, s = np.cos(lam[:, t]), np.sin(lam[:, t])
        psi, psis = rho * (c * psi + s * psis) + k1[:, t], rho * (-s * psi + c * psis) + k2[:, t]
        out[:, t] = psi
    return out


def _cycle_plus_background(cyc: np.ndarray, rho: np.ndarray, snr: np.ndarray, rng, N: int):
    cyc = cyc[:, BURN:] * np.sqrt(snr * (1 - rho**2))[:, None]   # var(ψ) = 1/(1−ρ²) → var = snr
    u, bp = background(len(rho), N, rng)
    return cyc + u, bp


def m1(B, N, rng, T=None, rho=None, snr=None, prior_scale=1.0):
    T = _logu(rng, *PRIORS["T"], B) if T is None else np.broadcast_to(T, (B,)).astype(float)
    rho = rng.uniform(*_scale(prior_scale, *PRIORS["rho"]), B) if rho is None else np.broadcast_to(rho, (B,)).astype(float)
    rho = np.clip(rho, 0.5, 0.999)
    snr = _logu(rng, *PRIORS["snr"], B) if snr is None else np.broadcast_to(snr, (B,)).astype(float)
    lam = np.repeat((2 * np.pi / T)[:, None], N + BURN, axis=1)
    z, bp = _cycle_plus_background(harvey_cycle(lam, rho, rng), rho, snr, rng, N)
    return z, {"T": T, "rho": rho, "Q": np.pi / (T * (1 - rho)), "snr": snr, **bp}


def _draw_gamma(rng, B):
    lo, hi = PRIORS["gamma"]
    g = np.empty(0)
    while len(g) < B:
        c = rng.uniform(lo, hi, 4 * B)
        g = np.r_[g, c[np.abs(np.exp(-c) - 1) >= PRIORS["min_rel_change"]]]
    return g[:B]


def m2(B, N, rng, T0=None, gamma=None, rho=None, snr=None):
    """Smooth drift; T(t) is kept inside [8, 200] years (rows violating it are redrawn)."""
    T0 = _logu(rng, *PRIORS["T"], B) if T0 is None else np.broadcast_to(T0, (B,)).astype(float)
    gamma = _draw_gamma(rng, B) if gamma is None else np.broadcast_to(gamma, (B,)).astype(float)
    T_end = T0 * np.exp(-gamma)
    bad = (T_end < 8) | (T_end > 200)
    while bad.any():
        T0[bad] = _logu(rng, *PRIORS["T"], bad.sum())
        T_end = T0 * np.exp(-gamma)
        bad = (T_end < 8) | (T_end > 200)
    rho = rng.uniform(*PRIORS["rho"], B) if rho is None else np.broadcast_to(rho, (B,)).astype(float)
    snr = _logu(rng, *PRIORS["snr"], B) if snr is None else np.broadcast_to(snr, (B,)).astype(float)
    t = np.arange(N + BURN) - BURN
    Tt = T0[:, None] * np.exp(-gamma[:, None] * np.clip(t, 0, None)[None, :] / N)
    z, bp = _cycle_plus_background(harvey_cycle(2 * np.pi / Tt, rho, rng), rho, snr, rng, N)
    return z, {"T0": T0, "T_end": T_end, "gamma": gamma, "rho": rho, "snr": snr, **bp}


def m2_break(B, N, rng):
    T1 = _logu(rng, *PRIORS["T"], B)
    T2 = _logu(rng, *PRIORS["T"], B)
    bad = np.abs(T2 / T1 - 1) < PRIORS["min_rel_change"]
    while bad.any():
        T2[bad] = _logu(rng, *PRIORS["T"], bad.sum())
        bad = np.abs(T2 / T1 - 1) < PRIORS["min_rel_change"]
    tau = rng.uniform(0.2 * N, 0.8 * N, B)
    rho = rng.uniform(*PRIORS["rho"], B)
    snr = _logu(rng, *PRIORS["snr"], B)
    t = np.arange(N + BURN) - BURN
    Tt = np.where(t[None, :] < tau[:, None], T1[:, None], T2[:, None])
    z, bp = _cycle_plus_background(harvey_cycle(2 * np.pi / Tt, rho, rng), rho, snr, rng, N)
    return z, {"T0": T1, "T_end": T2, "gamma": -np.log(T2 / T1), "tau": tau, "rho": rho, "snr": snr, **bp}


# ---------------------------------------------------------------------------------------------------------
# M3: semi-Markov regime switching
# ---------------------------------------------------------------------------------------------------------
def regime_path(N, rng, K, D, k):
    """State sequence of length N with gamma(k, D/k) durations (≥ 1 year); starts mid-spell."""
    states = np.empty(N + BURN, dtype=int)
    t, s = 0, rng.integers(K)
    while t < N + BURN:
        dur = max(1, int(round(rng.gamma(k, D / k))))
        states[t:t + dur] = s
        t += dur
        s = (s + rng.integers(1, K)) % K
    return states[BURN:]


def m3(B, N, rng, D=None, k=None, snr=None, K=None):
    D = rng.uniform(*PRIORS["D"], B) if D is None else np.broadcast_to(D, (B,)).astype(float)
    k = _logu(rng, *PRIORS["k"], B) if k is None else np.broadcast_to(k, (B,)).astype(float)
    snr = _logu(rng, *PRIORS["snr"], B) if snr is None else np.broadcast_to(snr, (B,)).astype(float)
    K = rng.integers(2, 4, B) if K is None else np.broadcast_to(K, (B,)).astype(int)
    u, bp = background(B, N, rng)
    z = np.empty((B, N))
    for i in range(B):
        st = regime_path(N, rng, K[i], D[i], k[i])
        mu = rng.standard_normal(K[i])
        sc = _logu(rng, *PRIORS["regime_scale"], K[i])
        m = mu[st]
        v = m.var()
        m = (m - m.mean()) * (np.sqrt(snr[i] / v) if v > 0 else 0.0)
        z[i] = m + sc[st] * u[i]
    return z, {"D": D, "k": k, "snr": snr, "K": K, **bp}


# ---------------------------------------------------------------------------------------------------------
# M4: diffusion pulses
# ---------------------------------------------------------------------------------------------------------
def _arrivals(rng, rate, eta, t0, t1):
    """Hawkes process as a Poisson cluster process: parents at rate·(1−η), Poisson(η) offspring per event,
    exponential delays with mean 10 years (total rate = rate)."""
    n_par = rng.poisson(rate * (1 - eta) * (t1 - t0))
    ev = list(rng.uniform(t0, t1, n_par))
    queue = list(ev)
    while queue:
        p = queue.pop()
        for _ in range(rng.poisson(eta)):
            c = p + rng.exponential(10.0)
            if c < t1:
                ev.append(c)
                queue.append(c)
    return np.sort(np.array(ev))


def pulse(t, tk, tau, skew):
    """Asymmetric bell: logistic-derivative shape with rise scale τ·e^{−a} and fall scale τ·e^{a}."""
    x = t - tk
    s = np.where(x < 0, tau * np.exp(-skew), tau * np.exp(skew))
    y = x / s
    return np.exp(-np.abs(y)) / (1 + np.exp(-np.abs(y))) ** 2 * 4


def m4(B, N, rng, rate=None, eta=None, snr=None):
    rate = rng.uniform(*PRIORS["pulse_rate"], B) if rate is None else np.broadcast_to(rate, (B,)).astype(float)
    eta = rng.uniform(*PRIORS["branching"], B) if eta is None else np.broadcast_to(eta, (B,)).astype(float)
    snr = _logu(rng, *PRIORS["snr"], B) if snr is None else np.broadcast_to(snr, (B,)).astype(float)
    u, bp = background(B, N, rng)
    t = np.arange(N, dtype=float)
    z = np.empty((B, N))
    skew_mean = np.zeros(B)
    for i in range(B):
        ev = _arrivals(rng, rate[i], eta[i], -150.0, N + 150.0)
        sig = np.zeros(N)
        sk = rng.uniform(*PRIORS["skew"])          # one asymmetry per path (a property of the mechanism)
        for tk in ev:
            sig += rng.lognormal(0, 0.5) * pulse(t, tk, rng.uniform(*PRIORS["tau"]), sk)
        skew_mean[i] = sk
        v = sig.var()
        sig = (sig - sig.mean()) * (np.sqrt(snr[i] / v) if v > 1e-12 else 0.0)
        z[i] = sig + u[i]
    return z, {"rate": rate, "eta": eta, "snr": snr, "skew": skew_mean, **bp}


GENERATORS = {
    "M0a": lambda B, N, rng: ar1(B, N, rng),
    "M0b": lambda B, N, rng: arfima(B, N, rng),
    "M0c": lambda B, N, rng: ar2_real(B, N, rng),
    "M1": lambda B, N, rng: m1(B, N, rng),
    "M2": lambda B, N, rng: m2(B, N, rng),
    "M2b": lambda B, N, rng: m2_break(B, N, rng),
    "M3": lambda B, N, rng: m3(B, N, rng),
    "M4": lambda B, N, rng: m4(B, N, rng),
}


def simulate_group(group: str, B: int, N: int, rng) -> tuple[np.ndarray, dict]:
    """B paths of a model group; sub-models equally split. Params padded with NaN where not defined."""
    subs = SUBMODELS[group]
    sizes = [B // len(subs) + (1 if j < B % len(subs) else 0) for j in range(len(subs))]
    zs, params, labels = [], [], []
    for sub, n in zip(subs, sizes):
        if n == 0:
            continue
        z, p = GENERATORS[sub](n, N, rng)
        zs.append(z)
        params.append(p)
        labels += [sub] * n
    keys = sorted({k for p in params for k in p})
    out = {k: np.concatenate([np.asarray(p.get(k, np.full(len(z), np.nan)), float)
                              for p, z in zip(params, zs)]) for k in keys}
    out["submodel"] = np.array(labels)
    return np.vstack(zs), out


# ---------------------------------------------------------------------------------------------------------
# Artefact model
# ---------------------------------------------------------------------------------------------------------
@dataclass
class ArtifactSpec:
    """Artefacts of one real series on its analysis window (index 0 = first year of the window)."""
    name: str
    years: np.ndarray                          # years of the stationary component z
    splices: list[int] = field(default_factory=list)        # first year of each new source
    reconstructed_until: int | None = None     # last year of the proxy-reconstructed segment (smoothing)
    interp_runs: list[tuple[int, int]] = field(default_factory=list)   # level-interpolated interior years
    frozen_runs: list[tuple[int, int]] = field(default_factory=list)
    smooth_max_w: int = 11
    meas_noise_max: float = 0.5                # σ_meas at the start, in units of sd(z), upper bound
    jump_max: float = 1.0                      # σ of splice level jumps, units of sd(z), upper bound
    seg_var_range: tuple[float, float] = (0.8, 1.25)
    winsor: float = 0.01

    @property
    def N(self) -> int:
        return len(self.years)

    def idx(self, year: int) -> int:
        return int(year - self.years[0])


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = np.r_[np.full(w // 2, x[0]), x, np.full(w - 1 - w // 2, x[-1])]
    return np.convolve(pad, k, mode="valid")


def apply_artifacts(z: np.ndarray, spec: ArtifactSpec, rng, clean: bool = False) -> tuple[np.ndarray, dict]:
    """Pass a batch (B, N) through the artefact model of ``spec``. ``clean=True`` applies only the
    deterministic parts (interpolation, frozen stretches, winsorisation) — used in tests and sensitivity."""
    B, N = z.shape
    assert N == spec.N, (N, spec.N)
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    z = z.copy()
    nuis = {"w": np.ones(B, int), "meas": np.zeros(B), "jump": np.zeros(B)}
    cuts = [spec.idx(y) for y in spec.splices if 0 < spec.idx(y) < N]
    if not clean:
        # segment variance factors
        bounds = [0, *cuts, N]
        for a, b in zip(bounds[:-1], bounds[1:]):
            z[:, a:b] *= _logu(rng, *spec.seg_var_range, B)[:, None]
        # smoothing of the reconstructed segment
        if spec.reconstructed_until is not None:
            e = min(N, spec.idx(spec.reconstructed_until) + 1)
            if e > 1:
                w = rng.integers(1, spec.smooth_max_w + 1, B)
                nuis["w"] = w
                for i in np.flatnonzero(w > 1):
                    z[i, :e] = _moving_average(z[i, :e], int(w[i]))
    if not clean:
        # measurement noise in (log) levels, decaying exponentially to 10 % of its initial σ
        s0 = rng.uniform(0, spec.meas_noise_max, B)
        nuis["meas"] = s0
        decay = np.exp(np.log(0.1) * np.arange(N + 1) / N)
        eps = rng.standard_normal((B, N + 1)) * s0[:, None] * decay[None, :]
        z += np.diff(eps, axis=1)
    # benchmark interpolation: growth over interior years s..e and the closing benchmark e+1 = its mean
    for s, e in spec.interp_runs:
        a, b = max(0, spec.idx(s)), min(N, spec.idx(e) + 2)
        if b > a:
            z[:, a:b] = z[:, a:b].mean(1, keepdims=True)
    for s, e in spec.frozen_runs:
        a, b = max(0, spec.idx(s)), min(N, spec.idx(e) + 2)
        if b > a:
            z[:, a:b] = 0.0
    if not clean:
        # level jumps at splices → one-year outliers in z
        sj = rng.uniform(0, spec.jump_max, B)
        nuis["jump"] = sj
        for c in cuts:
            z[:, c] += rng.standard_normal(B) * sj
    if spec.winsor > 0:
        lo = np.quantile(z, spec.winsor, axis=1, keepdims=True)
        hi = np.quantile(z, 1 - spec.winsor, axis=1, keepdims=True)
        z = np.clip(z, lo, hi)
    return z, nuis
