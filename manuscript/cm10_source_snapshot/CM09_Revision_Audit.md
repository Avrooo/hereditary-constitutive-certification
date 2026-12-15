# CM09 writing and novelty audit

Base: CM08_LaTeX_Source.zip and CMAME_CM08_Continuum_Error_Control_Manuscript.pdf.

## Changes
- Title and abstract: lead with the distinction between calibration failure and class-wide incompatibility. Select quantitative evidence for this capability and its reliability.
- Introduction: define restriction-specific discrimination and connect each modeling action to its evidence requirements.
- Related work: compare research objectives, including calibration, discovery, hereditary approximation, CRE/model validation, and error estimation. Add Narouie et al. (2026), doi:10.1016/j.cma.2025.118722, and Ladevèze and Chamoin (2011), doi:10.1016/j.cma.2011.02.019. Their publisher abstracts and bibliographic metadata were consulted; this is not an exhaustive new literature search.
- Contributions: three mechanics-specific capabilities rather than a list of mathematical ingredients.
- Mathematical framework and algorithm: add motivation explaining why compactness, separation, finite support and adaptive verification are necessary for the decision.
- Results: place restriction discrimination, the stiffness frontier, spectral failure, scalability, and calibration screening before continuum reliability and heterogeneous-information investigations. All numerical data remain as in CM08.
- Discussion/conclusion: translate verified outcomes into corrective modeling actions and explicitly retain scope restrictions.

## Preservation checks
- All main-file theorem, proposition, proof, numerical-table and pseudocode environments match CM08 byte-for-byte; the continuum method module is unchanged.
- The continuum results module differs only in its heading and one directional cross-reference phrase, because its position changed.
- All 17 figure PDF assets are byte-identical to CM08. Captions are unchanged. LaTeX regenerated figure and table numbering.
- All 61 original bibliography entry texts are preserved, with two additions. Bibliography order follows first citation.
- Clean LaTeX build: 44 pages, 17 figures, 63 references, no unresolved-reference or overfull-box warnings. Minor underfull-box and PDF metadata warnings remain. Every page was rendered for visual layout inspection.
- No new experiments or solver runs. This is not an independent proof audit or a fresh metadata audit of every previously existing reference.

## Scope retained
The continuum transfer applies to the physically capped response class at fixed observation functionals; it does not automatically extend to uncapped classes or all continuum equations. The goal enclosure is for known separable linear generating laws. The adaptive work reduction is a proxy, not a timing speedup. The comparator is a spatial scalar MECR specialization, not the published vector experiment. Physical experimental conclusions remain conditional. The repository DOI is pending.
