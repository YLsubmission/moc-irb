"""
r04 -- LGD: worked example of Appendix B.3 and the coverage table of Appendix C.4.
Runtime: example < 1 s; coverage simulation about 3 minutes (use --no-sim to skip).
"""
import sys
import numpy as np
from scipy.stats import norm
from mocpaper import se_clustered, t_factor, previous_calibration_error
from mocpaper import LGD_DEFAULTS_BY_YEAR, LGD_SEED, draw_lgd_segment

# --- Appendix B.3 worked example
rng = np.random.default_rng(LGD_SEED)
values, _ = draw_lgd_segment(rng, LGD_DEFAULTS_BY_YEAR)
lr, se = se_clustered(values)
allv = np.concatenate(values)
print("Table: year, defaults M_y, mean best-estimate rLGD, sum of deviations")
for y, v in enumerate(values, 1):
    print(f"  {y:2d}  {len(v):4d}  {v.mean():.1%}  {(v - lr).sum():6.2f}")
print(f"  M = {allv.size}, LGD_LR = {lr:.2%}, individual sd = {allv.std(ddof=1):.2%}, "
      f"sum of squared year sums = {sum(((v - lr).sum())**2 for v in values):.1f}")
prev = previous_calibration_error(allv)
print(f"Before: sigma/sqrt(M) = {prev:.2%}, LGD = {lr + prev:.2%}")
print(f"After:  SE_Y = {se:.2%}, LGD = {lr + se:.2%}; ratio {se / prev:.1f}; relative add-on "
      f"{se / lr:.1%} vs {prev / lr:.1%}")
print(f"  Student-t: beta 84.1%: t = {t_factor(15):.3f}, eps_c2 = {t_factor(15) * se:.2%}; "
      f"beta 90%: t = {t_factor(15, 0.90):.3f}, eps_c2 = {t_factor(15, 0.90) * se:.2%}")

# --- Appendix C.4 coverage simulation
def coverage(Y, per_year, B=20_000, seed=1, uneven=False, mean=0.35):
    rng = np.random.default_rng(seed)
    cov_prev = cov_new = s_prev = s_new = 0.0
    for _ in range(B):
        mt = (rng.poisson(per_year, Y) + 1) if not uneven else \
            np.maximum(1, (per_year * rng.lognormal(0, 0.6, Y)).astype(int))
        vals, _ = draw_lgd_segment(rng, mt)
        L, se_ = se_clustered(vals)
        sig = previous_calibration_error(np.concatenate(vals))
        c_prev, c_new = norm.ppf(0.841) * sig, t_factor(Y, 0.841) * se_
        cov_prev += mean <= L + c_prev; cov_new += mean <= L + c_new
        s_prev += c_prev; s_new += c_new
    return cov_prev / B, s_prev / B * 100, cov_new / B, s_new / B * 100


if "--no-sim" not in sys.argv:
    print("Coverage: years, defaults a year | previous coverage, eps_c2 pp | corrected coverage, eps_c2 pp")
    for Y, mm in [(7, 50), (15, 20), (15, 50), (15, 200), (15, 1000), (30, 50)]:
        a = coverage(Y, mm)
        print(f"  {Y:2d} {mm:5d} | {a[0]:.0%} {a[1]:.2f} | {a[2]:.0%} {a[3]:.2f}")
    a = coverage(15, 50, uneven=True)
    print(f"  15    50 uneven | {a[0]:.0%} {a[1]:.2f} | {a[2]:.0%} {a[3]:.2f}")
