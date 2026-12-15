# Final manuscript figure captions (LaTeX notation)

## Figure 1 — CMAME_Overview.pdf

Overview of certificate-guided hereditary constitutive discrimination: (a) verified restricted-grid lower bounds and physical all-rate feasible upper bounds for eight compatible planar benchmarks; (b) nested constitutive response classes, shown schematically; and (c) adaptive mechanical--spectral certification and uncertainty-aware decisions. The paired endpoints in (a) concern different admissible sets. Passing a restriction establishes compatibility only for the sampled observations.

## Figure 2 — geometry.pdf

Planar Q1 benchmark geometries and imposed displacement history. The 12-by-12 background mesh is shown; fixed boundaries are black and driven boundaries are indicated by arrows.

## Figure 3 — strain_fields.pdf

Two-family triangular strain fields at the first global maximum prescribed displacement (tension step 3 and shear step 9 of 10). Left: compatible linear material; center: nonlinear generator; right: nonlinear minus linear strain. The tension row shows axial strain and the shear row shows engineering shear strain. Each linear/nonlinear pair uses common signed limits; the difference panels use separate limits. Fields are constant within each reference triangle.

## Figure 4 — two_dim.pdf

Certified discrepancy endpoints for the 14 planar observation systems. H and N denote perforated tension and notched shear; VF denotes fixed virtual fields, Q1 denotes bilinear quadrilateral elements. Compatible cases use upper bounds and incompatible cases use lower bounds.

## Figure 5 — frontier.pdf

Certified minimum common stiffness scale for eight compatible planar systems at two observation tolerances. Error bars represent verified intervals (some are smaller than the markers); line segments pair the two tolerances for each benchmark. The vertical line marks 90\% of the reference caps.

## Figure 6 — cluster.pdf

Matched minimax refitting of compact grids selected by a time-domain sparse-clustering adaptation. Filled red squares are verified restricted-grid lower bounds; open blue circles are feasible upper bounds for the unrestricted physical class. The stricter tolerance distinguishes spectral-grid failure from class-wide incompatibility.

## Figure 7 — E_scalability.pdf

Scalability of the physical all-rate method: (a) full and final master equation counts; (b) recorded generation/assembly and combined solver/verification times; (c) nominal gap histories for the two largest successful warm-started cases. Full observations remain available for verification.

## Figure 8 — C_3D_geometry_loading.pdf

Three-dimensional heterogeneous unit-cube benchmark: (a) the $4^3$ hexahedral tension mesh and (b) the $8^3$ shear mesh, with prescribed central cubic inclusion, fixed face at $x=0$ and driven face at $x=1$; (c) the common prescribed displacement history. The red arrows depict the driven component, not the magnitude of a computed displacement field.

## Figure 9 — new_3D_strain_fields.pdf

Computed element-center strains in the 512-element hexahedral models at $t/T=10/12$ (prescribed displacement 0.055). Top: (a) linear hereditary and (b) nonlinear-inclusion axial strain, and (c) absolute axial-strain difference. Bottom: (d) linear hereditary and (e) nonlinear-inclusion engineering shear strain, and (f) absolute shear-strain difference. Lower-half reference-geometry cutaways retain cells with centers below $z=1/2$. The prescribed inclusion section is outlined. The positive field pairs use common sequential color limits over their computed ranges; the nonnegative differences have separate scales. No nodal smoothing is applied.

## Figure 10 — D_spatial_dual_certificates.pdf

Spatial distribution of absolute dual-certificate weights aggregated by node over observation times and displacement components for the four nonlinear benchmarks. Nonzero nodal weights alone are shown as spheres, with a common color scale and size increasing with weight. Reaction contributions are included in the normalization and reported separately. The phase geometry is prescribed in advance; this is not blind localization or a damage map.

## Figure 11 — F_observation_subsets.pdf

Certified decisive upper (open) or lower (filled) bounds for spatial and temporal observation subsets of the four nonlinear three-dimensional benchmarks. The vertical dashed line is the decision tolerance $10^{-5}$. Shading separates endpoint values on either side of the decision tolerance. Far and near denote nodes whose shape-function supports do not intersect or intersect the inclusion, respectively. Complete deformation histories are retained for temporal subsets.

## Figure 12 — uncertainty.pdf

Constitutive discrepancy lower bounds and decisions under constructed coupled uncertainty. Open downward triangles mark zero bounds at a display floor on the logarithmic axis, not positive lower bounds. Counts refer to the sampled uncertainty radii. Rejection applies to the specified uncertainty set; a nonpositive lower bound is not evidence of compatibility.

## Figure 13 — G_elastomer_histories.pdf

Ten elastomer records: (a) hold-only numerical fitting errors and certified full-history nominal lower bounds; (b) conditional lower bounds under an assumed normalized stiffness cap of 20 and illustrative measurement and memory allowances. The discrepancy tolerance is 1\%.

## Figure 14 — H_synchronized_force_DIC.pdf

Trigger-synchronized NIST measurements: (a) measured force and nominal positive-spectrum fit; (b) median and 5th--95th percentiles of axial DIC strain. The initial zero-time observation is omitted on the logarithmic time axis.

## Figure 15 — nist_fields_replay.pdf

Measured axial DIC strain at export-frame indices 4, 12 and 35 on the common reference positions, with corresponding trigger-derived times and a common color scale. Only tracked measurement points are displayed; no interpolation outside the measured domain is performed. The displayed quantities are exported DIC strain components, not constitutive predictions.

## Optional mesh-overlay figure

Same element-center strain fields and scales as Figure 9, with an explicit hexahedral edge overlay.
