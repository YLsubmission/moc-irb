"""
r05 -- CCF: worked example of Appendix B.4 and the coverage table of Appendix C.4.
Realised CCFs are floored at zero and not capped. Runtime: example < 1 s; simulation about
3 minutes (use --no-sim to skip).
"""
import sys
import numpy as np
from scipy.stats import norm
from mocpaper import se_general, t_factor, previous_calibration_error
from mocpaper import CCF_DEFAULTS_BY_YEAR, CCF_SEED, draw_ccf_segment


def rules(values):
    mt = np.array([len(v) for v in values])
    Y = len(values)
    allv = np.concatenate(values)
    ybar = np.array([v.mean() for v in values])
    lr_c, se_c = se_general(ybar, np.full(Y, 1 / Y))        # cohort, Eq. (ccf_long_cohort)
    lr_f, se_f = se_general(ybar, mt / mt.sum())             # fixed horizon, Eq. (ccf_long_fth)
    return dict(Y=Y, M=allv.size, sd=allv.std(ddof=1), prev=previous_calibration_error(allv),
                lr_c=lr_c, se_c=se_c, lr_f=lr_f, se_f=se_f, ybar=ybar, mt=mt)


rng = np.random.default_rng(CCF_SEED)
r = rules(draw_ccf_segment(rng, CCF_DEFAULTS_BY_YEAR))
t = t_factor(r["Y"])
print("Table: year, M_y, mean best-estimate rCCF")
for y, (mm, v) in enumerate(zip(r["mt"], r["ybar"]), 1):
    print(f"  {y:2d}  {mm:3d}  {v:.1%}")
print(f"M = {r['M']}, individual sd = {r['sd']:.2%}, sd of year means = {r['ybar'].std(ddof=1):.2%}")
print(f"Previous: sigma/sqrt(M) = {r['prev']:.2%}, CCF = {r['lr_f'] + r['prev']:.2%}")
print(f"Cohort:        LR {r['lr_c']:.2%}, SE_Y {r['se_c']:.2%}, t = {t:.3f}, eps_c2 "
      f"{t * r['se_c']:.2%}, CCF {r['lr_c'] + t * r['se_c']:.2%}")
print(f"Fixed horizon: LR {r['lr_f']:.2%}, SE_Y {r['se_f']:.2%}, eps_c2 {t * r['se_f']:.2%}, "
      f"CCF {r['lr_f'] + t * r['se_f']:.2%}")


def coverage(Y, per_year, B=20_000, seed=3, mean=0.45):
    rng = np.random.default_rng(seed)
    out = np.zeros((B, 6))
    z = norm.ppf(0.841)
    for b in range(B):
        q = rules(draw_ccf_segment(rng, rng.poisson(per_year, Y) + 1))
        tq = t_factor(Y, 0.841)
        out[b] = [mean <= q["lr_f"] + z * q["prev"], mean <= q["lr_c"] + tq * q["se_c"],
                  mean <= q["lr_f"] + tq * q["se_f"], z * q["prev"], tq * q["se_c"], tq * q["se_f"]]
    return out.mean(0)


if "--no-sim" not in sys.argv:
    print("Coverage: years, defaults | previous cov, pp | cohort cov, pp | fixed horizon cov, pp")
    for Y, mm in [(7, 40), (12, 40), (15, 40), (15, 200), (15, 1000)]:
        a = coverage(Y, mm)
        print(f"  {Y:2d} {mm:5d} | {a[0]:.0%} {a[3]*100:.2f} | {a[1]:.0%} {a[4]*100:.2f} | "
              f"{a[2]:.0%} {a[5]*100:.2f}")
