# CM09 — Novelty-focused writing revision

Title: Certified discrimination of hereditary constitutive models by error-controlled mechanical and spectral refinement

This is a writing revision of CM08 (not a new research cycle). The root LaTeX file retains its historical filename `CM08.tex` so the build remains compatible with the two included source modules. All 17 figure PDFs are unchanged byte-for-byte. The numerical investigations, proofs, formal algorithm, tables, experimental qualifications, author information and declarations are preserved. The results narrative was reordered, and figure/table/citation numbers were regenerated. The bibliography retains the original 61 entries and adds two verified CMAME references (Narouie et al., 2026; Ladevèze and Chamoin, 2011). Bibliography numbering follows first citation order.

## Compile
Run `latexmk -pdf -interaction=nonstopmode -halt-on-error CM08.tex` in this directory using TeX Live with elsarticle, algpseudocode, and the packages listed in the preamble. The PDF included alongside this archive was built from this source. All figures are included. No external data download is needed to compile the paper.

## Research dependencies
The original numerical and experimental reproducibility code is unchanged: use `CMAME_GitHub_Reproducibility_v1.0.1.zip` together with `CM07_CDE_CM08_Research.zip` for the original research and continuum extension. This source package is not a replacement for the full research archives. The persistent DOI remains to be inserted after deposit.
