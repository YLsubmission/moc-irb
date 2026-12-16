"""
Runs r01 to r08 in order and recreates every numerical result of the paper (about 40 minutes
on 2 cores, dominated by r02). `python3 run_all.py --fast` runs only the scripts that take
seconds (r01, r04 and r05 without their simulations, r07, r08). Reference outputs of a full run
are in output/.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = ["r01_appendix_a_pd_example.py", "r02_calibrate_multiplier_and_floor.py",
        "r03_pd_before_after.py", "r04_lgd_example_and_coverage.py",
        "r05_ccf_example_and_coverage.py", "r06_holistic_coverage.py",
        "r07_literature_comparison.py", "r08_analytic_checks.py"]
FAST = [("r01_appendix_a_pd_example.py", []), ("r04_lgd_example_and_coverage.py", ["--no-sim"]),
        ("r05_ccf_example_and_coverage.py", ["--no-sim"]), ("r07_literature_comparison.py", []),
        ("r08_analytic_checks.py", [])]

for script, args in (FAST if "--fast" in sys.argv else [(f, []) for f in FULL]):
    print("=" * 90 + f"\n{script}\n" + "=" * 90, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=HERE, check=True)
