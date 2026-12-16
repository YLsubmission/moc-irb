"""
mocpaper.py -- functions used to produce the numerical results of
Y. Liu, "Margin of Conservatism Framework for IRB PD, LGD and CCF - Extended with Numerical
Example, 2026 revised".

Sections of this module
  1. ASRF (Vasicek) model                         Section 5.4, Propositions 6-11
  2. Calibration error (Category C)               Sections 5.3, 5.6, 7, 9, 10
  3. Example portfolios                           Appendices A and B
  4. Monte Carlo of Appendix C.2                  Table 4, Section 5.7, Appendix C

Comments cite equations by their label in the LaTeX source, e.g. Eq. (se_y); Appendix E maps
labels to equation numbers. Requirements: Python 3.9 or later, numpy, scipy.
"""
from __future__ import annotations

import itertools
from multiprocessing import Pool

import numpy as np
from scipy.special import ndtr, ndtri, owens_t
from scipy.stats import t as tdist

ALPHA = 0.999                    # IRB confidence level, z_alpha = 3.09
BETA = float(ndtr(1.0))          # Phi(1) = 84.13%, confidence of one standard error


# =============================================================================================
# 1. ASRF (Vasicek) model
# =============================================================================================
def phi2_equal(h, rho):
    """Phi_2(h, h; rho) = Phi(h) - 2 T(h, sqrt((1 - rho) / (1 + rho))), T Owen's function."""
    return ndtr(h) - 2.0 * owens_t(h, np.sqrt((1.0 - rho) / (1.0 + rho)))


def var_one_year_dr(pd, rho, n=np.inf):
    """Var(DR_y), Eq. (var_dr_1y): systematic + idiosyncratic term (Proposition 6)."""
    p2 = phi2_equal(ndtri(pd), rho)
    return (p2 - pd**2) + (0.0 if np.isinf(n) else (pd - p2) / n)


def var_long_run_dr(pd, rho, n_by_year):
    """Var(DR_long-run), Eq. (var_dr_lr), independent years (Proposition 7)."""
    n_by_year = np.atleast_1d(np.asarray(n_by_year, float))
    return float(sum(var_one_year_dr(pd, rho, n) for n in n_by_year) / len(n_by_year) ** 2)


def model_se_y(pd, rho, Y, n=np.inf):
    """Model-implied SE_Y, the cross-check of Section 5.3."""
    return float(np.sqrt(var_one_year_dr(pd, rho, n) / Y))


def vasicek_quantile(pd, rho, alpha=ALPHA):
    """IRB quantile q_alpha(PD) of the one-year default rate (Proposition 8); 0 for PD <= 0."""
    pd = np.clip(pd, 0.0, 1.0 - 1e-15)
    with np.errstate(divide="ignore"):
        return ndtr((ndtri(pd) + np.sqrt(rho) * ndtri(alpha)) / np.sqrt(1.0 - rho))


def vasicek_quantile_inverse(q, rho, alpha=ALPHA):
    """PD at which the alpha-quantile equals q."""
    with np.errstate(divide="ignore"):
        return ndtr(ndtri(q) * np.sqrt(1.0 - rho) - np.sqrt(rho) * ndtri(alpha))


def rho_corporate(pd):
    """CRR Article 153 asset correlation for corporate exposures (no size adjustment)."""
    e = (1.0 - np.exp(-50.0 * pd)) / (1.0 - np.exp(-50.0))
    return 0.12 * e + 0.24 * (1.0 - e)


def zero_default_probability(pd, rho, n, Y, nodes=120):
    """Proposition 10, Eq. (zero_default): returns (A^Y, A^Y (1 - A)), A = E_Z[(1 - p(Z))^N]."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    A = float(np.sum(w * (1.0 - ndtr((ndtri(pd) - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))) ** n))
    return A**Y, A**Y * (1.0 - A)


def lgd_capital_theta(pd, rho, alpha=ALPHA):
    """theta of Proposition 11, Eq. (kappa_cap)."""
    q = vasicek_quantile(pd, rho, alpha)
    return float(np.sqrt((1 - rho) / rho) * q * np.sqrt(2 * np.pi) * np.exp(0.5 * ndtri(q) ** 2))


def capital_consistent_margin(lam, alpha=ALPHA):
    """kappa_cap = z_alpha (sqrt(1 + lambda^2) - 1) / lambda, Eq. (kappa_cap)."""
    return float(ndtri(alpha) * (np.sqrt(1 + lam**2) - 1) / lam)


# =============================================================================================
# 2. Calibration error (Category C)
# =============================================================================================
def se_y(rates):
    """SE_Y = s / sqrt(Y), Eq. (se_y), along the last axis (sample sd with ddof = 1)."""
    r = np.asarray(rates, float)
    return r.std(axis=-1, ddof=1) / np.sqrt(r.shape[-1])


def se_general(year_means, weights):
    """General form, Eq. (final_se): returns (long-run average, SE_Y).
    w_y = 1/Y for year-weighted averages, w_y = M_y / M for default-weighted averages."""
    ybar, w = np.asarray(year_means, float), np.asarray(weights, float)
    Y = len(ybar)
    lr = float(np.sum(w * ybar))
    return lr, float(np.sqrt(Y / (Y - 1) * np.sum(w**2 * (ybar - lr) ** 2)))


def se_clustered(values_by_year):
    """Year-clustered SE of the default-weighted mean, Eq. (se_y_lgd): returns (LR, SE_Y)."""
    allv = np.concatenate(values_by_year)
    M, Y, lr = allv.size, len(values_by_year), allv.mean()
    s = sum(((v - lr).sum()) ** 2 for v in values_by_year)
    return float(lr), float(np.sqrt(Y / (Y - 1) * s / M**2))


def t_factor(Y, beta=BETA):
    """t_{beta, Y-1} of Eq. (short_history); Excel =T.INV(beta, Y-1)."""
    return float(tdist.ppf(beta, Y - 1))


def previous_calibration_error(values):
    """Calibration error of the previous versions, sigma / sqrt(n), for comparison only."""
    v = np.asarray(values, float)
    return float(v.std(ddof=1) / np.sqrt(v.size))


# =============================================================================================
# 3. Example portfolios
# =============================================================================================
# Appendix A, Table 7: year, D, N, (d1, m1), (d2, m2), (d3, m3)
TABLE_APP_REPORT = np.array([
    [1,  6, 1817,  1,  -68,  1,  190,  1,  181],
    [2, 29, 1673,  5, -188,  2,   54, -5,  166],
    [3,  8, 1653,  3,  169,  1,  -85,  5,  -47],
    [4,  2, 1761,  5,   99, -3,   74, -2,  -61],
    [5,  0, 1881,  2,  128,  3, -169,  0,   34],
    [6, 16, 1582, -2,  -75,  3, -178, -4,  -86],
    [7, 28, 1732,  4,   65,  2,   25, -4,   79]])
B1_BETA, B1_ALPHA, B2_ADD_ON = 0.10, -0.20, 0.0015          # Appendix A, Category B
LGD_DEFAULTS_BY_YEAR = np.array([38, 52, 61, 95, 120, 74, 48, 40, 35, 44, 58, 83, 66, 50, 41])
CCF_DEFAULTS_BY_YEAR = np.array([22, 35, 41, 28, 60, 73, 39, 30, 26, 33, 45, 38])
LGD_SEED, CCF_SEED = 2026, 31


def draw_lgd_segment(rng, defaults_by_year, mean=0.35, year_sd=0.08, concentration=1.5):
    """Synthetic realised LGDs with a year effect: mu_y = 35% + 8pp Z_y (clipped),
    rLGD ~ Beta(mu_y phi, (1 - mu_y) phi). Returns (values by year, year means)."""
    mu = np.clip(mean + year_sd * rng.standard_normal(len(defaults_by_year)), 0.03, 0.95)
    return [rng.beta(m * concentration, (1 - m) * concentration, size=n)
            for m, n in zip(mu, defaults_by_year)], mu


def draw_ccf_segment(rng, defaults_by_year, mean=0.45, year_sd=0.07, concentration=0.9):
    """Synthetic realised CCFs with a year effect, floored at zero and not capped
    (Article 182(1) CRR; draft CCF Guidelines Paragraph 99). Beta draws lie in [0, 1], so the
    floor does not bind here; real data may contain values above 100%, which are kept."""
    mu = np.clip(mean + year_sd * rng.standard_normal(len(defaults_by_year)), 0.03, 0.97)
    return [np.maximum(rng.beta(m * concentration, (1 - m) * concentration, size=n), 0.0)
            for m, n in zip(mu, defaults_by_year)]


# =============================================================================================
# 4. Monte Carlo of Appendix C.2
# =============================================================================================
TARGET, TOLERANCE = 1.0 - ALPHA, 1e-4      # 0.1% criterion, 0.01% tolerance
K_MAX = float(ndtri(0.99999))              # 4.265, ceiling of the multiplier
Y_GRID = [5, 7, 10, 15, 20]
N_GRID = [250, 500, 1000, 2000, 5000]
RHO_GRID = [0.04, 0.08, 0.12, 0.16, 0.24]
PD_GRID = [0.0003, 0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005,
           0.0075, 0.01, 0.015, 0.02, 0.03, 0.05]


def simulate_histories(pd, rho, N, Y, B, rng, x=0.05):
    """B histories of Y annual default rates and an importance-sampled year Y+1:
    Z ~ N(m, 1), m = Phi^-1(x), weight phi(Z) / phi(Z - m). Returns (dr[B,Y], dr_next, weight)."""
    c, sr, s1r = ndtri(pd), np.sqrt(rho), np.sqrt(1.0 - rho)
    dr = rng.binomial(N, ndtr((c - sr * rng.standard_normal((B, Y))) / s1r)) / N
    m = ndtri(x)
    z1 = rng.standard_normal(B) + m
    weight = np.exp(-0.5 * z1**2 + 0.5 * (z1 - m) ** 2)
    dr_next = rng.binomial(N, ndtr((c - sr * z1) / s1r)) / N
    return dr, dr_next, weight


def exceedance(lr, conservative_pd, dr_next, weight, rho):
    """X: weighted share of histories with DR_{Y+1} above the IRB quantile at the
    conservative PD (quantile 0 for a zero long-run rate)."""
    q = np.where(lr > 0, vasicek_quantile(np.minimum(conservative_pd, 0.999), rho), 0.0)
    return float(np.sum(weight * (dr_next > q)) / weight.sum())


def critical_multiplier(lr, se, dr_next, weight, rho):
    """Smallest k with X(k) <= 0.1%, exact from each history's critical multiplier.
    A zero-default history is an exception if year Y+1 has defaults.
    Returns (k, or nan if unreachable; X at K_MAX)."""
    sw = weight.sum()
    pos = lr > 0
    x0 = weight[~pos & (dr_next > 0)].sum() / sw
    u_star = vasicek_quantile_inverse(dr_next[pos], rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        ks = (u_star - lr[pos]) / se[pos]
    ks[dr_next[pos] == 0] = -np.inf
    ks[(se[pos] == 0) & (u_star > lr[pos])] = np.inf
    order = np.argsort(ks)[::-1]
    ks_d, cw = ks[order], np.cumsum(weight[pos][order]) / sw
    x_kmax = x0 + cw[np.searchsorted(-ks_d, -K_MAX, side="left") - 1] if np.any(ks_d > K_MAX) else x0
    if TARGET - x0 < 0:
        return np.nan, float(x_kmax)
    j = np.searchsorted(cw, TARGET - x0, side="right")
    return float(max(ks_d[j] if j < len(ks_d) else -np.inf, 0.0)), float(x_kmax)


def calibrate_cell(args, B=400_000):
    """Multiplier for one cell (Y, N, rho, PD), empirical and model-implied SE_Y.
    None where no k <= K_MAX meets the criterion within tolerance."""
    Y, N, rho, pd = args
    rng = np.random.default_rng(hash((Y, N, round(rho * 100), round(pd * 1e5))) % 2**32)
    dr, dr_next, weight = simulate_histories(pd, rho, N, Y, B, rng)
    lr = dr.mean(1)
    se_emp = dr.std(1, ddof=1) / np.sqrt(Y)
    se_mod = np.zeros(B)
    pos = lr > 0
    se_mod[pos] = np.sqrt(np.maximum(phi2_equal(ndtri(lr[pos]), rho) - lr[pos] ** 2, 0) / Y)
    out = [Y, N, rho, pd]
    for se in (se_emp, se_mod):
        k, xmax = critical_multiplier(lr, se, dr_next, weight, rho)
        ok = xmax < TARGET + TOLERANCE
        if ok and (np.isnan(k) or k > K_MAX):
            k = K_MAX
        out.append(round(k, 3) if ok else None)
    return out


def calibrate_grid(processes=2):
    """Raw multiplier table over the full grid."""
    with Pool(processes) as p:
        return p.map(calibrate_cell, list(itertools.product(Y_GRID, N_GRID, RHO_GRID, PD_GRID)),
                     chunksize=8)


def conservative_envelope(rows):
    """Published multiplier: the largest k among cells with the same rho and more years, more
    obligors or a higher PD, the directions in which k is monotone."""
    val = lambda x: float("inf") if x is None or x == "" else float(x)
    out = []
    for Y, N, rho, pd, *_ in rows:
        row = [Y, N, rho, pd]
        for col in (4, 5):
            k = max(val(r[col]) for r in rows
                    if r[0] >= Y and r[1] >= N and r[3] >= pd - 1e-12 and abs(r[2] - rho) < 1e-12)
            row.append(None if np.isinf(k) else round(k, 2))
        out.append(row)
    return out


def floor_table(published):
    """PD floor per (Y, N, rho): the lowest grid PD with a finite multiplier."""
    out = []
    for Y, N, rho in itertools.product(Y_GRID, N_GRID, RHO_GRID):
        cell = [r for r in published if r[0] == Y and r[1] == N and abs(r[2] - rho) < 1e-9]
        out.append([Y, N, rho, min((r[3] for r in cell if r[4] is not None), default=None),
                    min((r[3] for r in cell if r[5] is not None), default=None)])
    return out


def lookup(table, Y, n_min, rho, pd=None, col=4):
    """Section 5.7 rounding: Y, N_min and PD down to the grid; larger value of the two grid
    columns bracketing rho. Multiplier table: col 4 empirical, 5 model. Floor table (pd=None):
    col 3 empirical, 4 model."""
    Yg = max(g for g in Y_GRID if g <= Y)
    Ng = max(g for g in N_GRID if g <= n_min)
    lo = max([g for g in RHO_GRID if g <= rho + 1e-12], default=RHO_GRID[0])
    hi = min([g for g in RHO_GRID if g >= rho - 1e-12], default=RHO_GRID[-1])
    vals = []
    for rg in {lo, hi}:
        rows = [r for r in table if r[0] == Yg and r[1] == Ng and abs(r[2] - rg) < 1e-9]
        if pd is not None:
            pg = max(r[3] for r in rows if r[3] <= pd + 1e-12)
            rows = [r for r in rows if abs(r[3] - pg) < 1e-12]
        if rows[0][col] is None:
            return None
        vals.append(float(rows[0][col]))
    return max(vals)
