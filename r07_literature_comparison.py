"""
r07 -- Appendix D: Category C add-ons of recent literature on the example of Appendix A.
Runtime < 1 s.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from mocpaper import se_y, t_factor, rho_corporate, var_one_year_dr, TABLE_APP_REPORT

T = TABLE_APP_REPORT
n_y = T[:, 2] + T[:, [4, 6, 8]].sum(1)       # obligors after the Category A changes
dr = (T[:, 1] + T[:, [3, 5, 7]].sum(1)) / n_y   # best-estimate rates after Category A
Y, pd = len(dr), dr.mean()
rho = float(rho_corporate(pd))
z90 = ndtri(0.90)
print(f"PD = {pd:.3%}, Y = {Y}, regulatory rho = {rho:.1%}")

prev = np.sqrt(pd * (1 - pd) / n_y.sum())
print(f"Previous versions (pooled binomial): {prev * 1e4:.1f} bp")

fixed = np.sqrt(np.sum(dr * (1 - dr) / n_y)) / Y
print(f"Scherer et al., fixed timeframe: 1 SE {fixed * 1e4:.1f} bp, two-sided 95% {1.96 * fixed * 1e4:.1f} bp")

se = se_y(dr)
print(f"This edition, SE_Y: {se * 1e4:.1f} bp")
print(f"Roesch, t x SE_Y: 84.1% {t_factor(Y) * se * 1e4:.1f} bp, 90% {t_factor(Y, 0.90) * se * 1e4:.1f} bp")

random_tf = np.sqrt(var_one_year_dr(pd, rho, n_y.mean()) / Y)
print(f"Scherer et al., random timeframe: 1 SE {random_tf * 1e4:.1f} bp, 95% {1.96 * random_tf * 1e4:.1f} bp")


def wosnitza(z):
    """Fixed point U = PD + z * sd(U) / sqrt(Y), sd at rho re-evaluated at U (granular)."""
    f = lambda u: u - pd - z * np.sqrt(var_one_year_dr(u, rho_corporate(u))) / np.sqrt(Y)
    return brentq(f, pd, 0.2) - pd


print(f"Wosnitza, fixed point: 84.1% {wosnitza(1.0) * 1e4:.1f} bp, 90% {wosnitza(z90) * 1e4:.1f} bp")
print(f"Calibrated multiplier k = 2.93: {2.93 * se * 1e4:.1f} bp")
