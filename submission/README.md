> Historical v1.0.1 snapshot. The authoritative v2.0.0 manuscript is `../manuscript/CMAME_Final_Manuscript.pdf`.

# Submission revision audit (v1.0.1)

The current manuscript is `CMAME_Final_Sole_Author_Verified.pdf`. It preserves the supplied 36-page manuscript and all 60 bibliography entries. Six pages were changed; the other 30 are pixel-identical at the audit rendering resolution. Exact 60-reference LaTeX was unavailable; the older LaTeX tree is retained as historical source, not represented as the current manuscript.

## Verification

- Figure 9: four fresh 512-element benchmark runs reproduced archived displacement, force, observation and element-center strain arrays exactly in this environment.
- Figure 3: original triangular archives store weak-equilibrium matrices and observations, not the original nodal displacement histories. Reconstructed fields reproduce their archived coefficients within 9.1e-17; all lag columns agree. Contours are generated from these reconstructed element strains, not image recoloring.
- Bibliography: 60 publication/dataset records matched; metadata caveats remain in `audit/reference_audit_60.csv`. This is not an exhaustive full-text review.
- Author: Sakib Shahrear Avro, sole author. Confirm affiliation and correspondence before release. No license or DOI has been assigned.

## Reproduce (from repository root, on a working copy)

```bash
python submission/audit/verify_fields.py
python submission/audit/render_verified.py
cd submission/audit
pdflatex -interaction=nonstopmode table2.tex
python edit_master.py
```

The pseudocode requires LaTeX with algorithmicx/algpseudocode. VTK requires working offscreen graphics. The PDF editor uses the exact supplied 60-reference PDF as its source. The manifest records the shipped files; numerical and PDF re-generation can change bytes across environments. The original raw experimental measurements remain external; see `experimental/RAW_DATA.md`.
