# CMAME scientific graphics redesign — final reproducibility package

The clean 35-page manuscript is rebuilt from the original LaTeX source, not edited on top of a PDF. It contains 15 figures. The former duplicated introductory hierarchy and workflow diagrams are merged into the new Figure 1; the new six-panel 3D strain figure is Figure 9. Figure numbers are automatically regenerated. Scientific results are unchanged; added postprocessing and figure captions describe archived FE fields, not new simulations.

## Regenerate
Use Python 3 with numpy, scipy, pandas, matplotlib, Pillow, and VTK (tested VTK 9.6.2), and a working offscreen EGL/OpenGL renderer. Install a LaTeX distribution with elsarticle, placeins and latexmk. From this directory:

```sh
mkdir -p figures rendering
python recover_tri.py
python render2d.py
python render_quant.py
python render3d.py
cd ..
python tools/build_paper.py
```

Original source `manuscript/CMAME_Final_Manuscript.tex` and revised source `manuscript/CMAME_Graphics_Final.tex` are included. Compiled figures are supplied so the LaTeX manuscript can also be compiled without running the plotting programs. `inputs/archive_inventory.json` records inspected archive contents. The input folder contains the source arrays and archived results actually used, plus their associated verification files. The third-party raw DIC archive is external; stage it with the root tools before regenerating Figure 15. This package reproduces figures and manuscript, not every numerical optimization or raw-data experiment in the original research archives.

## Scientific and rendering checks
- `FIGURE_PROVENANCE.csv`: figure-by-figure inputs, display choices, pixel sizes, renderer. `CAPTIONS.md`: integrated captions.
- `rendering_parameters.json` and `rendering_parameters_2d.json`: actual camera direction, scale, antialiasing, cell-centered fields, loading states, color limits and DIC details. The common camera is orthographic with z-up; FXAA and depth peeling are enabled. MSAA is disabled for compatibility with the offscreen driver. VTK surfaces are embedded as raster panels in PDFs with vector labels and colorbars; ordinary graph PDFs are primarily vector. PNG/TIFF exports are 450 dpi at their authored full-width dimensions (approximately 3,600–4,400 px wide); TIFF is losslessly compressed. DPI is not a substitute for mesh resolution.
- Triangular histories were not present as original displacement arrays. `recover_tri.py` reconstructs them from the leading weak-equilibrium coefficients and prescribed boundary increments. It checks both constitutive tensor contributions and reactions; maximum reassembly error is 9.020562075079397e-17. All stored lag columns agree exactly with their causal shifts. `triangle_recovery.json` records this verification; reconstructed arrays are explicitly identified and included. No additional constitutive solve or invented field is used.
- 3D strains are evaluated using Q1 derivatives at element centers, not smoothed. Tension and shear use the first maximum displacement (step 10 of 12). A lower-half cutaway exposes the prescribed inclusion section. The optional overlay file preserves the same data and color limits. Geometry is nondimensional; no millimetre sizes or illustrative modulus ratio from the visual reference are used.
- Sparse certificate figures show only actual nonzero nodal weights (4, 5, 6, 6 active nodes); reaction weights remain in normalization and are reported separately. These are not blind localization or damage maps.
- Archived timings do not separate solver and verification; those remain combined. Recorded nominal convergence histories are not invented. Zero lower bounds in logarithmic plots are explicitly displayed at a floor, not treated as positive bounds.
- DIC panels display actual tracked surface observations only, at their reference positions and synchronized times. No volume rendering or interpolation outside the measurement domain. Experimental constitutive rejection remains conditional on the stated assumptions.
- Clean LaTeX compilation produced 35 pages, 15 resolved figure references and no overfull-box or unresolved-reference warnings. All rendered pages were inspected via page contact sheets, including the 3D results and experimental pages. Author details, declarations, permanent repository and independent proof review remain author-side submission tasks.

## Release refinement
The four targeted figure PDFs (3, 8, 9, 10) are synchronized with the actual LaTeX figure directory. Positive axial and shear pair ranges in Fig. 9 use a shared sequential scale; the differences remain separately scaled. No new simulation was run. See the repository-level README for final build and licensing instructions.
