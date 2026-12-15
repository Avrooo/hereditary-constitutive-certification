# Certified discrimination of hereditary constitutive models by error-controlled mechanical and spectral refinement

Reproducibility repository accompanying a submission-stage manuscript prepared for *Computer Methods in Applied Mechanics and Engineering* (CMAME). Proposed release: **v2.0.0**.

**Author:** Sakib Shahrear Avro, Department of Aerospace and Mechanical Engineering, The University of Texas at El Paso, El Paso, TX 79968, USA. Correspondence: ssavro@miners.utep.edu.

## Final manuscript

[Author-supplied final PDF](manuscript/CMAME_Final_Manuscript.pdf) — 43 pages, 17 figures, 63 references. The final manuscript is preserved unchanged, including the redesigned Figure 1 and declarations. The preceding editable CM10 LaTeX snapshot is included, but is not the exact source for this final layout. See [manuscript provenance](manuscript/README.md). Earlier PDF drafts are historical snapshots.

## Scientific scope

Physical all-rate certification, nested hereditary response classes, minimum admissible stiffness, sparse mechanical–spectral adaptation, finite element validation, rate-uniform continuum error transfer, manufactured adaptive refinement and a known-law goal-history estimator. Continuum transfer applies at fixed observation functionals under verified history-error allowances. General nonlinear or unknown-law goal estimation is not established. The spatial MECR comparator is a transient scalar antiplane specialization, not an exact reproduction of the published vector experiment. Experimental decisions depend on modeling assumptions and justified uncertainty allowances.

## Repository layout

| Directory | Contents |
|---|---|
| `manuscript/` | Exact final PDF, final overview page extract, preceding editable CM10 source and figures |
| `research/legacy/` | Original CM04–CM05 computational snapshots |
| `research/cmame_v3_pilot/`, `research/v3_stage2/`–`v3_stage4/`, `research/v3_final/` | Original hierarchy, stiffness frontier, solvers, 2D/3D FE arrays, scalability, comparisons and uncertainty |
| `research/cm07_a/` | Continuum transfer, manufactured verification, exact lag bounds |
| `research/cm07_b/` | Unified refinement, adaptive versus uniform studies, spectral tests, residual estimator pilot |
| `research/cm07_cde/` | Goal-specific estimator, conditional convergence checks, spatial MECR, verification and figures |
| `experimental/` | Elastomer and NIST processing, derived inputs, exact certificates and raw-input manifest |
| `graphics/` | Scientific plotting inputs, VTK and Matplotlib scripts, earlier figures, rendering parameters |
| `submission/` | Historical numerical figure reconstruction and reference audit |
| `tools/`, `docs/` | Integrity checker, input staging, reproduction and release instructions |

## Quick start

Python 3.13 was used for packaging. Run from the extracted repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/check_release.py
```

Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before numerical runs. Optional legacy semidefinite comparisons require `requirements-optional.txt`. VTK requires a working OpenGL/EGL renderer. Historical LaTeX builds require `elsarticle` and `latexmk`. Run regenerations in a copy: scripts may overwrite stored results, and numerical timings and local optimizers may vary between platforms.

See [reproduction guide](docs/REPRODUCE.md), [package checks](docs/PACKAGE_CHECKS.md) and [Zenodo release instructions](docs/RELEASE_TO_ZENODO.md).

## Experimental data

Original raw measurements are not redistributed because their specific redistribution terms have not been independently confirmed. Derived inputs, verification arrays and exact original filenames, links and checksums are included. Original datasets:

- Roels et al.: https://doi.org/10.5281/zenodo.14983287
- NIST liquid crystal elastomer data: https://doi.org/10.18434/mds2-3795, specimen `LCEI_003_009_T02_R02`.

Use `python tools/stage_raw_inputs.py PATH_TO_LOCAL_DOWNLOADS`, following `experimental/RAW_DATA.md`. The DIC ZIP is a local repack of an upstream 7z file; verify extracted contents before accepting a different ZIP checksum.

## Citation and licensing

`CITATION.cff` and `.zenodo.json` contain software citation metadata. No software DOI or license has been assigned on the author's behalf. Confirm public-release rights for the manuscript, software and derived data, select the software license and check Zenodo metadata before publishing. The dataset DOIs above are not the DOI of this software. No journal acceptance or publication is claimed.
