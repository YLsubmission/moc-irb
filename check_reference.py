"""
Checks that the quick scripts reproduce the reference outputs in output/ exactly.

    python3 check_reference.py

r01, r07 and r08 are compared line by line with output/r01.log, r07.log and r08.log.
r04 and r05 are run without their simulations (--no-sim) and compared with the first lines of
output/r04.log and r05.log, which hold the same deterministic part. The simulation-based results
(r02, r03, r06 and the simulation parts of r04 and r05) take about 40 minutes and are not run
here; their reference outputs are in output/ and are recreated by `python3 run_all.py`.

Exit code 0 if every comparison matches, 1 otherwise.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = [  # script, arguments, reference log, compare whole log (True) or its first lines
    ("r01_appendix_a_pd_example.py", [], "r01.log", True),
    ("r04_lgd_example_and_coverage.py", ["--no-sim"], "r04.log", False),
    ("r05_ccf_example_and_coverage.py", ["--no-sim"], "r05.log", False),
    ("r07_literature_comparison.py", [], "r07.log", True),
    ("r08_analytic_checks.py", [], "r08.log", True),
]


def main():
    failed = 0
    for script, args, ref, whole in CHECKS:
        run = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=HERE,
                             capture_output=True, text=True)
        got = run.stdout.splitlines()
        with open(os.path.join(HERE, "output", ref), encoding="utf-8") as f:
            want = f.read().splitlines()
        if not whole:
            want = want[:len(got)]
        ok = run.returncode == 0 and got == want and len(got) > 0
        print(f"{'OK  ' if ok else 'FAIL'} {script} {' '.join(args)} vs output/{ref}")
        if not ok:
            failed += 1
            if run.returncode != 0:
                print(run.stderr)
            for i, (g, w) in enumerate(zip(got, want)):
                if g != w:
                    print(f"  line {i + 1}\n    got:      {g}\n    expected: {w}")
                    break
            if len(got) != len(want):
                print(f"  {len(got)} lines produced, {len(want)} expected")
    print("All reference outputs reproduced." if not failed else f"{failed} check(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
