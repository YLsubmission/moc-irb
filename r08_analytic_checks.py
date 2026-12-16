"""
r08 -- numerical checks of statements in Sections 5 and 7: c4 factors, Student-t factors,
the zero-default lower bound of the PD floor (Section 5.7), theta and kappa_cap of Proposition 11,
and the unbiasedness of SE_Y^2 (Proposition 9) by simulation. Runtime about 10 s.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
from mocpaper import (t_factor, zero_default_probability, lgd_capital_theta, capital_consistent_margin,
                      var_long_run_dr, se_y)
import mocpaper as sim

c4 = lambda n: np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
print("c4:", {Y: round(c4(Y), 3) for Y in (7, 15)})
print("t_(0.841, Y-1):", {Y: round(t_factor(Y), 3) for Y in (7, 10, 12, 15, 20)})

print("Zero-default bound: PD at which A^Y (1 - A) = 0.1%, N = 1,000, rho = 24%")
for Y in (7, 10):
    p = brentq(lambda q: zero_default_probability(q, 0.24, 1000, Y)[1] - 0.001, 1e-5, 0.05)
    print(f"  Y = {Y}: {p:.2%}")

print("Proposition 11: theta and kappa_cap")
for pd in (0.005, 0.01, 0.03):
    for rho in (0.12, 0.24):
        th = lgd_capital_theta(pd, rho)
        print(f"  PD {pd:.1%} rho {rho:.0%}: theta {th:.2f}; kappa_cap at relative SE 5% "
              f"{capital_consistent_margin(th * 0.05):.2f}, 10% {capital_consistent_margin(th * 0.10):.2f}")

print("Proposition 9: E[SE_Y^2] vs Var(DR_long-run), PD 0.892%, rho 12%, uneven N_y")
rng = np.random.default_rng(5)
n_y = np.array([1243, 1500, 1772, 2000, 1800, 1650, 2100])
pd, rho, B = 0.00892, 0.12, 200_000
dr = np.column_stack([sim.simulate_histories(pd, rho, n, 1, B, rng)[0][:, 0] for n in n_y])
print(f"  mean SE_Y^2 = {np.mean(se_y(dr) ** 2):.3e}, Var(LR) simulated = {dr.mean(1).var():.3e}, "
      f"Eq. (var_dr_lr) = {var_long_run_dr(pd, rho, n_y):.3e}")
