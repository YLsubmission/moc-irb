"""
r01 -- Appendix A: Categories A, B and C of the PD example (Tables 8 to 11), the grouping
remark and the trigger order, the year-5 base, the Category C values of Appendix A.3.4 with and
without the optional small-sample factor, and the remark on the length of the history.
Runtime < 1 s.
"""
import numpy as np
from mocpaper import (TABLE_APP_REPORT, B1_BETA, B1_ALPHA, B2_ADD_ON, se_y, t_factor,
                      rho_corporate, model_se_y, var_one_year_dr)

D, N = TABLE_APP_REPORT[:, 1].astype(float), TABLE_APP_REPORT[:, 2].astype(float)
d, m = TABLE_APP_REPORT[:, [3, 5, 7]], TABLE_APP_REPORT[:, [4, 6, 8]]
Y = len(D)

# Category A: default rate after triggers 1..k, Eq. (be_dr_1y)
dr = [D / N] + [(D + d[:, :k].sum(1)) / (N + m[:, :k].sum(1)) for k in (1, 2, 3)]
print("Tables 8 and 9: year, DR, DR^1, DR^2, DR^3")
for y in range(Y):
    print(f"  {y + 1}  " + "  ".join(f"{r[y]:.3%}" for r in dr))
raw, best_a = dr[0], dr[3]
print(f"  long run: raw {raw.mean():.4%}, best estimate A {best_a.mean():.3%}")
print(f"Grouping remark: {dr[2].mean():.3%} after triggers 1-2, {best_a.mean():.3%} after 3: "
      f"foregone decrease {(dr[2].mean() - best_a.mean()) * 1e4:.1f} bp")

# Trigger order: the trigger-level MoC_A (Eq. moc_ab_long_3) for the six orders of triggers 1-3
import itertools
for order in itertools.permutations(range(3)):
    path = [raw.mean()] + [((D + d[:, list(order[:k])].sum(1)) / (N + m[:, list(order[:k])].sum(1))).mean()
                           for k in (1, 2, 3)]
    print(f"  trigger order {tuple(o + 1 for o in order)}: trigger-level MoC_A "
          f"{-np.minimum(np.diff(path), 0).sum() * 1e4:.1f} bp, best estimate {path[-1]:.3%}")


def best_ab(year5_base="first_trigger"):
    """Category B1 relative inputs on top of A, Eq. (be_dr_2cat). Year 5 (D = 0) is re-based to
    the first trigger (the 2019 convention) or, for comparison, to the counts after all triggers."""
    num_base = np.where(D > 0, D, D + d[:, 0])
    den_base = np.where(D > 0, N, N + m[:, 0])
    if year5_base == "all_triggers":
        num_base[4], den_base[4] = D[4] + d[4].sum(), N[4] + m[4].sum()
    return (D + d.sum(1) + B1_BETA * num_base) / (N + m.sum(1) + B1_ALPHA * den_base)


for base in ("first_trigger", "all_triggers"):
    b = best_ab(base)
    aa = round(b.mean() / raw.mean(), 5)
    se_b = se_y(b)
    r = round(t_factor(Y) * se_b / raw.mean(), 4)
    print(f"  year-5 base {base}: year 5 {b[4]:.3%}, long run {b.mean():.3%}, AA {aa:.5f}, "
          f"final long-run PD {raw.mean() * (aa + round(B2_ADD_ON / raw.mean(), 5) + r):.3%}")

best_ab = best_ab()
AA = round(best_ab.mean() / raw.mean(), 5)
RMOC_B2 = round(B2_ADD_ON / raw.mean(), 5)          # B2 not backward justifiable: relative RMoC
print("Table 10: DR^{A,B1} " + " ".join(f"{v:.3%}" for v in best_ab)
      + f"   long run {best_ab.mean():.3%}")
print(f"  AA_long-run^(A,B1) = {AA:.5f}; RMoC^(A,B1) = 0; RMoC^(B2) = {RMOC_B2:.5f}")

# Category C on the best estimate after Categories A and B (Proposition 5); optional t-factor
se = se_y(best_ab)
c2_t, c2_se = t_factor(Y) * se, se
rmoc_t, rmoc_se = round(c2_t / raw.mean(), 4), round(c2_se / raw.mean(), 4)
print(f"Category C: s = {best_ab.std(ddof=1):.3%}, SE_Y = {se:.3%} "
      f"(c4-corrected {se / 0.959:.3%}), t_(0.841,{Y - 1}) = {t_factor(Y):.4f}")
print(f"  with factor (proposed): eps_c2 = {c2_t:.3%}, RMoC_C = {rmoc_t:.4f}")
print(f"  without factor:         eps_c2 = {c2_se:.3%}, RMoC_C = {rmoc_se:.4f}")
rho = float(rho_corporate(best_ab.mean()))
n_y = N + m.sum(1)
print(f"  rho at {best_ab.mean():.2%} = {rho:.1%}; N_min = {n_y.min():.0f}; floor (Y=7, N=1,000, "
      f"rho 16%/24%) 0.30%/0.50%")
for r in (0.08, 0.12, 0.24):
    print(f"  systematic share of Var(DR_y) at the Category A rate, rho = {r:.0%}: "
          f"{var_one_year_dr(best_a.mean(), r) / var_one_year_dr(best_a.mean(), r, n_y.mean()):.1%}")

# Table 11: Eq. (estimate_with_moc) applied to the raw rates (parameters rounded as printed)
mpd_ab = raw * (AA + 0.0 + RMOC_B2)
mpd_abc = raw * (AA + 0.0 + RMOC_B2 + rmoc_t)
mpd_abc_se = raw * (AA + 0.0 + RMOC_B2 + rmoc_se)
print("Table 11: year, DR, DR^{A,B1}, mPD_AB, mPD_ABC, mPD_ABC without factor")
for y in range(Y):
    print(f"  {y + 1}  {raw[y]:.3%}  {best_ab[y]:.3%}  {mpd_ab[y]:.3%}  {mpd_abc[y]:.3%}  {mpd_abc_se[y]:.3%}")
print(f"  long run  {raw.mean():.3%}  {best_ab.mean():.3%}  {mpd_ab.mean():.3%}  "
      f"{mpd_abc.mean():.3%}  {mpd_abc_se.mean():.3%}")
print(f"  identity: {raw.mean():.4%} x {AA + RMOC_B2 + rmoc_t:.5f} = {raw.mean() * (AA + RMOC_B2 + rmoc_t):.3%}")

# Remark on the length of the history (multiplier 2.58 from r02 at Y 7, N 1,000, PD 1%)
k = 2.58
print(f"Remark: model SE_Y at rho {rho:.1%} = {model_se_y(best_ab.mean(), rho, Y, n_y.mean()):.3%}; "
      f"k = {k}: eps_c2 = {k * se:.3%}, long-run MoC adjusted PD = "
      f"{raw.mean() * (AA + RMOC_B2 + k * se / raw.mean()):.3%}")
