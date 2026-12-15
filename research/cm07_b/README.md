# CM07-B1–B4 reproducibility package

Separate research extension of the current CMAME manuscript. See `METHODOLOGY.md` for proof, limitations and interpretation. Python 3 with numpy, scipy, sympy, pandas, matplotlib. Run from this directory (single-threaded BLAS recommended):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python matched_spectral.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual_linear.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit.py
python plot.py
```

The original solver and dependency modules are included. `base.py` and `forward.py` are the CM07-A implementation reused here. `run.py` generates policy trajectories and all FE histories. `matched_spectral.py` adds a fixed-resolution spectral comparison. `residual_linear.py` supplies a separately verified conservative residual pilot. `audit.py` checks rational projected histories, lag envelopes, feasible witnesses and alternate support enclosures. Timings may differ between machines; compare cumulative element-time-step counts rather than claim a measured speedup. `summary.csv` and `traces.csv` contain all policy endpoints and trajectories; `cases.csv` contains 53 policy-study optimizations, `matched_spectral.csv` contains the adaptive and six additional fixed-grid results; `audit.csv` covers all 59 distinct records. `cert_*.json` preserve exact rational inputs, outputs and primal/dual candidates. The current manuscript and old repository are not modified. All tests are manufactured; the known reference supplies the tight error allowances. The residual pilot has a much larger bound and does not resolve the decision.
