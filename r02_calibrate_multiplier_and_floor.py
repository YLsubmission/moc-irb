"""
r02 -- offline calibration of the multiplier on SE_Y and of the PD floor (Appendix C.2).
Writes output/multiplier_raw.csv, output/multiplier_table.csv and output/floor_table.csv, then
prints Table 4 (Y = 15, N_min = 1,000) and the floors quoted in Section 5.7.
Runtime about 15-20 minutes on 2 cores (B = 400,000 histories per cell, fixed seeds).
Use --quick for a smoke test on a reduced grid (B = 20,000).
"""
import csv, os, sys
import itertools
from multiprocessing import Pool
import mocpaper as sim

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
HEAD = ["Y", "N", "rho", "PD", "k_empirical", "k_model"]


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([["" if v is None else v for v in r] for r in rows])


def _quick(args):
    return sim.calibrate_cell(args, B=20_000)


if __name__ == "__main__":
    if "--quick" in sys.argv:
        jobs = list(itertools.product([7, 15], [1000], [0.12, 0.24], [0.005, 0.01]))
        with Pool(2) as p:
            raw = p.map(_quick, jobs)
        for r in raw:
            print(r)
        sys.exit(0)
    raw = sim.calibrate_grid(processes=2)
    write("multiplier_raw.csv", HEAD, raw)
    pub = sim.conservative_envelope(raw)
    write("multiplier_table.csv", HEAD, pub)
    fl = sim.floor_table(pub)
    write("floor_table.csv", ["Y", "N", "rho", "floor_empirical", "floor_model"], fl)

    pds = [0.0025, 0.004, 0.005, 0.0075, 0.01, 0.02, 0.03, 0.05]
    print("Table 4: multiplier on SE_Y, Y = 15, N_min = 1,000")
    for col, lab in ((5, "Model"), (4, "Empirical")):
        for rho in (0.12, 0.16, 0.24):
            vals = [next(r[col] for r in pub if r[0] == 15 and r[1] == 1000
                         and abs(r[2] - rho) < 1e-9 and abs(r[3] - p) < 1e-12) for p in pds]
            print(f"  {lab:9s} {rho:.0%}: " + "  ".join("n/c" if v is None else f"{v:.2f}" for v in vals))
    print("Floors (empirical SE), N_min = 1,000:")
    for Y in (7, 15):
        print(f"  Y = {Y}: " + ", ".join(f"rho {r[2]:.0%}: {r[3]:.3%}" for r in fl
                                       if r[0] == Y and r[1] == 1000 and r[2] in (0.12, 0.16, 0.24)))
    print("Model-SE floor, Y = 7, N = 1,000, rho = 24%:",
          next(f"{r[4]:.2%}" for r in fl if r[0] == 7 and r[1] == 1000 and r[2] == 0.24))
    print("Multipliers used in Appendix C (Y, rho -> k at PD 0.75%, N 1,000):",
          {(Y, r): sim.lookup(pub, Y, 1000, r, 0.0075) for Y in (7, 15) for r in (0.08, 0.12, 0.24)})
