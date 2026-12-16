"""
r06 -- Appendix C.5: Categories A, B and C together for PD, LGD and CCF.
Y = 15. Category A: years 1-5 understate the parameter (PD: 20% of defaults missing; LGD: costs
missing, x 0.90; CCF: post-default drawings missed, x 0.85). Category B: an underwriting change
after year 10 raises the level by 10%. Each correction is estimated with an error common to the
affected years; MoC_A,B by Eq. (moc_ab_aa) against an alternative correction.
Runtime about 4 minutes (40,000 histories per parameter).
"""
import numpy as np
from scipy.special import ndtr, ndtri
from mocpaper import se_general, t_factor

Y = 15
AFFECTED = np.arange(Y) < 5          # Category A: legacy years
PRE = np.arange(Y) < 10              # Category B: years before the underwriting change
UNDERSTATEMENT = {"PD": 0.20, "LGD": 0.10, "CCF": 0.15}
UPLIFT, SD_A, SD_B = 0.10, 0.05, 0.04
INDIVIDUAL_SD = {"LGD": 0.30, "CCF": 0.36}


def draw_years(param, rng):
    level = np.where(PRE, 1.0, 1 + UPLIFT)
    if param == "PD":
        pd, rho, N = 0.008923 / 1.06, 0.12, 1772
        p = ndtr((ndtri(pd * level) - np.sqrt(rho) * rng.standard_normal(Y)) / np.sqrt(1 - rho))
        D = rng.binomial(N, p)
        D_obs = np.where(AFFECTED, rng.binomial(D, 1 - UNDERSTATEMENT[param]), D)
        return D_obs / N, np.full(Y, N), pd * (1 + UPLIFT)
    mu0, sdy, phi, per_year = (0.35, 0.08, 1.5, 50) if param == "LGD" else (0.45, 0.07, 0.9, 40)
    mu = np.clip(mu0 * level + sdy * rng.standard_normal(Y), 0.03, 0.95)
    mt = rng.poisson(per_year, Y) + 1
    ybar = np.array([rng.beta(a * phi, (1 - a) * phi, n).mean() for a, n in zip(mu, mt)])
    ybar = np.where(AFFECTED, ybar * (1 - UNDERSTATEMENT[param]), ybar)
    return ybar, mt, mu0 * (1 + UPLIFT)


def long_run(param, ybar, mt, dA, uB):
    """Best estimate after the Category A and B corrections, and its SE_Y (Eq. final_se)."""
    y = np.where(AFFECTED, ybar / (1 - dA), ybar)
    y = np.where(PRE, y * (1 + uB), y)
    w = np.full(Y, 1 / Y) if param == "PD" else mt / mt.sum()
    lr, se = se_general(y, w)
    return lr, se


def run(param, B=40_000, seed=11):
    rng = np.random.default_rng(seed)
    factor = 1.0 if param == "PD" else t_factor(Y, 0.841)
    names = ("no adjustment, no MoC", "adjusted, eps_c2 only", "adjusted, eps_c2 + MoC_AB",
             "adjusted, previous eps_c2 + MoC_AB")
    res = {s: [0, 0.0] for s in names}
    margins = {"MoC_AB": 0.0, "eps_c2": 0.0, "previous eps_c2": 0.0}
    for _ in range(B):
        ybar, mt, truth = draw_years(param, rng)
        dA = UNDERSTATEMENT[param] + SD_A * rng.standard_normal()
        uB = UPLIFT + SD_B * rng.standard_normal()
        dA2 = UNDERSTATEMENT[param] + SD_A * rng.standard_normal()
        uB2 = UPLIFT + SD_B * rng.standard_normal()
        L, se = long_run(param, ybar, mt, dA, uB)
        moc_ab = abs(long_run(param, ybar, mt, dA2, uB)[0] - L) + abs(long_run(param, ybar, mt, dA, uB2)[0] - L)
        L0 = np.sum((np.full(Y, 1 / Y) if param == "PD" else mt / mt.sum()) * ybar)
        prev = np.sqrt(L * (1 - L) / mt.sum()) if param == "PD" else INDIVIDUAL_SD[param] / np.sqrt(mt.sum())
        c2 = factor * se
        for s, u in zip(names, (L0, L + c2, L + c2 + moc_ab, L + prev + moc_ab)):
            res[s][0] += truth <= u
            res[s][1] += u / truth - 1
        margins["MoC_AB"] += moc_ab / truth; margins["eps_c2"] += c2 / truth
        margins["previous eps_c2"] += prev / truth
    print(f"\n{param}: mean margins relative to true value: "
          + ", ".join(f"{k}={v / B:.1%}" for k, v in margins.items()))
    for s, (c, rel) in res.items():
        print(f"  {s:36s} coverage={c / B:5.1%}  mean final/true - 1 = {rel / B:+.1%}")


for p in ("PD", "LGD", "CCF"):
    run(p)
