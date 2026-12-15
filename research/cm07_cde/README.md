# Reproduction
Place cm07_cde, cm07_b and cm07_a as sibling directories. Install numpy, scipy, sympy, pandas and matplotlib. The saved inputs are in cm07_b/fe_*.npz and the all-rate solver dependencies in cm07_b/dependencies. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for numerical runs. Run from any directory:

    python cm07_cde/goal.py
    python cm07_cde/mecr.py
    python cm07_cde/mecr_spatial.py
    python cm07_cde/audit.py
    python cm07_cde/convergence_audit.py
    python cm07_cde/plot.py

The saved results and fields are included. Rerunning local optimizations may change parameter candidates with numerical library differences; the fixed-field verification can be run without optimization. See METHODOLOGY.md for assumptions, results and limitations. CM07-A/B separately include their original regeneration scripts and documentation. No third-party raw experimental datasets are included in this extension.
