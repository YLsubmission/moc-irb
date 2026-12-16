"""
r03 -- Appendix C.3: PD calibration error before and after the correction
(Tables 'PD: calibration error, coverage and next-year exceedance' and 'dependence on portfolio
size'). Requires output/multiplier_table.csv from r02. Runtime about 5 minutes.
"""
import csv, os, sys
import numpy as np
import mocpaper as sim
from mocpaper import t_factor, TABLE_APP_REPORT

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
with open(os.path.join(OUT, "multiplier_table.csv")) as f:
    TABLE = [[int(r["Y"]), int(r["N"]), float(r["rho"]), float(r["PD"]),
              None if r["k_empirical"] == "" else float(r["k_empirical"]),
              None if r["k_model"] == "" else float(r["k_model"])] for r in csv.DictReader(f)]

N, m = TABLE_APP_REPORT[:, 2], TABLE_APP_REPORT[:, [4, 6, 8]]
PD = 0.008923                                   # best-estimate long-run rate of Appendix A
N_EX = int(round(np.mean(N + m.sum(1))))        # 1,772 obligors a year


def run(Y, N, rho, B=1_000_000, seed=7):
    rng = np.random.default_rng(seed)
    dr, dr_next, w = sim.simulate_histories(PD, rho, N, Y, B, rng)
    lr = dr.mean(1)
    se = dr.std(1, ddof=1) / np.sqrt(Y)
    n_grid = max(n for n in sim.N_GRID if n <= N) if N >= 250 else 250
    k = sim.lookup(TABLE, Y, n_grid, rho, PD)       # PD 0.892% rounds down to the 0.75% grid point
    rules = {"none": 0 * lr,
             "previous": np.sqrt(lr * (1 - lr) / (N * Y)),
             "SE_Y": se,
             "t x SE_Y": t_factor(Y) * se,
             f"k x SE_Y (k={k})": k * se}
    return {name: (np.mean(PD <= lr + c2), sim.exceedance(lr, lr + c2, dr_next, w, rho),
                   np.mean(c2) * 1e4) for name, c2 in rules.items()}


rows = []
for Y in (7, 15):
    for rho in (0.08, 0.12, 0.24):
        for name, (cov, X, c2) in run(Y, N_EX, rho).items():
            rows.append([Y, N_EX, rho, name, cov, X, c2])
            print(f"Y={Y:2d} rho={rho:.0%} {name:20s} eps_c2={c2:6.1f} bp  coverage={cov:5.1%}  X={X:.3%}")
print("Dependence on portfolio size, Y = 15, rho = 12%")
for n in (250, 1000, 5000, 20000):
    o = run(15, n, 0.12, B=400_000)
    for name in ("previous", "SE_Y"):
        cov, X, c2 = o[name]
        rows.append([15, n, 0.12, name, cov, X, c2])
        print(f"  N={n:6d} {name:9s} eps_c2={c2:5.1f} bp  coverage={cov:5.1%}  X={X:.3%}")
with open(os.path.join(OUT, "pd_before_after.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Y", "N", "rho", "rule", "coverage", "X", "mean_eps_c2_bp"])
    w.writerows(rows)
