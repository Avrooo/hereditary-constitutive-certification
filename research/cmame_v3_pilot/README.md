# CMAME V3 — independent pilot, 14 December 2026

**Status:** V3-A scalar hierarchy and V3-B scalar stiffness frontier pilot completed. No finite-element V2 archive was available for execution. These are newly constructed synthetic tests, not a reproduction of the 14 V2 continuum benchmarks or independent experimental results. No comparison with published methods is claimed.

## Reproduction
Python 3 standard library only. Run `python run.py`. Assertions check exact rational certificates and physical witnesses; the generated CSV files include exact rational quantities alongside decimal approximations. `run_log.txt` is the executed output.

## Mechanical construction
A relaxed scalar material is loaded by a unit linear ramp over one uniform interval, then held for T-1 intervals; a second test uses twice the amplitude from the same relaxed state. With a positive transformed spectral measure ν, q = exp(-λh), the sampled responses are m_s = ∫ q^s dν and 2m_s, s=0,...,T-1. Hence A = [I; 2I]. The physical spectral mass is ∫ f(q)dν, where f(q)=-log(q)/(1-q), f(1)=1. The infinity norm is over both unnormalized stress histories. All quantities are nondimensional. The prescribed finite grid is {0.1,0.3,0.5,0.7,0.9,1}. The decision tolerance for the hierarchy is 0.001.

## Hierarchy cases
A nonpositive polynomial on the finite grid certifies grid rejection for off-grid and rapid-rate cases while a finite physical witness proves all-rate compatibility. The cap case uses f(q)≥2/(1+q), which follows from convexity of q^s on s∈[0,1] and integration. A tangent of 2/(1+q) gives a global linear lower bound for f and a cap-rejection certificate. The signed-spectrum case uses m1≤m0 for all nonnegative measures. The architectural case violates amplitude superposition. In the uncertain case both nominal rejection and a compatible realization are possible, so it is optimistically compatible but not robustly compatible or robustly rejected. The final case retains a positive lower bound after a uniform uncertainty allowance.

## Frontier
For T=2 and observations generated from m0=1, m1=0.2, the admissible moments within a residual tolerance ε satisfy |m0-1|≤ε/2 and |m1-0.2|≤ε/2. Jensen's inequality yields W≥m0 f(m1/m0) for positive m0 and 0<m1/m0≤1, with equality attained by a single atom. The bound decreases with m1 and increases with m0, since f>0 and f'≤0. For 0≤ε≤0.8, the optimal corner is m0=1-ε/2, m1=0.2+ε/2 and its ratio lies in (0,1]. Thus the exact minimum is (1-ε/2)f((0.2+ε/2)/(1-ε/2)). This result is a specialization of established convex moment theory, not a claim to a novel general moment theorem.

## Verification of logarithms
With z=(1-q)/(1+q), f(q)=2/(1+q) sum_{k≥0} z^{2k}/(2k+1). After n terms the positive tail is at most z^{2n}/((2n+1)(1-z²)) times 2/(1+q). The script uses fractions for the series, remainder, witness stiffness, exact residuals and certificates. Reported float-converted CSV values are approximations; use exact fraction columns for guaranteed enclosures. The tests are deliberately constructed proofs of mechanism, not estimates of real-world classification accuracy.

## Remaining V3 work
1. Recover original CM04/CM05 source and data archives; reproduce V2 results before altering solver.
2. Generalize hierarchy to heterogeneous FE observations and physical cap scaling with all-rate certification. Handle nonclosed uncapped positive sets explicitly; do not infer attainment from an infimum at tolerance.
3. Prove finite-tolerance termination for safeguarded all-rate refinement with verified master solves and continuous support bounds.
4. Execute matched comparisons, full physical-cap scalability, uncertain observations, and independent experimental assessment. Preserve uncertainty qualifications.
