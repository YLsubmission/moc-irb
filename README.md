# Margin of Conservatism for IRB PD, LGD and CCF: replication code

[![Replication check](https://github.com/YLsubmission/moc-irb/actions/workflows/replicate.yml/badge.svg)](https://github.com/YLsubmission/moc-irb/actions/workflows/replicate.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25295136.svg)](https://doi.org/10.5281/zenodo.25295136)

This repository reproduces every numerical result of

> Yang Liu, *Margin of Conservatism Framework for IRB PD, LGD and CCF - Extended with Numerical
> Example, 2026 revised*, 12 December 2026. SSRN, doi:[10.2139/ssrn.3258825](https://doi.org/10.2139/ssrn.3258825).

The paper extends the 2019 framework for the margin of conservatism (MoC) under the EBA
Guidelines on PD estimation, LGD estimation and the treatment of defaulted exposures
(EBA/GL/2017/16). Its main correction quantifies the Category C calibration error as the standard
error of the long-run average over years, SE_Y = s / sqrt(Y), rather than across obligors. The
code here is the code listed in Appendix E of the paper.

## Related materials

- **Regulatory Mapping Report** (free, CC BY-NC-ND 4.0): maps the framework paragraph by
  paragraph to EBA/GL/2017/16, the EBA draft Guidelines on CCF estimation, the ECB guide to
  internal models, PRA SS4/24 and Basel CRE36, and states what the framework does not cover.
  SSRN: (https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7838639).
- **Library edition** (paid): the paper with `moc`, a Python library that implements the
  framework for an institution's own PD, LGD and CCF models, with a self-assessment workbook
  and documentation templates:
  https://yangliuqfin.gumroad.com/l/moc-library-edition

The library is separate from this repository. This repository remains the free replication
code of the paper under the Apache 2.0 licence.


## Disclaimer

This code illustrates and reproduces the results of the paper. It is provided "as is", without
warranty of any kind (see [LICENSE](LICENSE)).

- It is **not** a validated implementation for use in an institution's internal models, and
  using it does not imply any approval by a competent authority.
- The data are the illustrative example portfolios of the paper, not data of any institution.
- **No support is provided.** Questions, issues and pull requests are not monitored.
- The views are the author's own and do not represent those of any employer.

## Requirements

Python 3.9 or later with numpy and scipy:

```
pip install -r requirements.txt
```

The reference outputs were produced with Python 3.13, numpy 2.5.3 and scipy 1.18.1.

## Quick check (under a minute)

```
python3 check_reference.py
```

Runs the deterministic scripts and compares their output line by line with the reference
outputs in `output/`. The same check runs automatically on GitHub for every change (badge above).

## Full replication (about 40 minutes on 2 cores)

```
python3 run_all.py          # everything, in order
python3 run_all.py --fast   # only the scripts that take seconds
```

All simulations use fixed random seeds.

| File | Reproduces | Runtime (2 cores) |
|---|---|---|
| `mocpaper.py` | Functions used by the scripts | |
| `r01_appendix_a_pd_example.py` | Appendix A, Tables 8–11, Category C of A.3.4 | < 1 s |
| `r02_calibrate_multiplier_and_floor.py` | Table 4 and the PD floors of Section 5.7; writes `output/*.csv` | 15–20 min |
| `r03_pd_before_after.py` | Appendix C.3 (needs the output of r02) | 5 min |
| `r04_lgd_example_and_coverage.py` | Appendix B.3 and the LGD table of C.4 | 3 min |
| `r05_ccf_example_and_coverage.py` | Appendix B.4 and the CCF table of C.4 | 3 min |
| `r06_holistic_coverage.py` | Appendix C.5 | 4 min |
| `r07_literature_comparison.py` | Appendix D | < 1 s |
| `r08_analytic_checks.py` | Numerical checks of Sections 5.4, 5.7 and 7 | 10 s |
| `run_all.py` | All of the above | 40 min |
| `check_reference.py` | Compares the quick scripts with `output/` | < 1 min |
| `make_code_appendix.py` | Regenerates the LaTeX listing of Appendix E from these files | < 1 s |
| `output/` | Reference outputs of a full run | |

## Citation

If you use this code, please cite the paper and this repository. GitHub shows the citation under
"Cite this repository" (from [CITATION.cff](CITATION.cff)); each release also has a DOI on Zenodo.

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
