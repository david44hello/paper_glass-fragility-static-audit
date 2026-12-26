# Tested Zero-Temperature Structural and Vibrational Descriptors Sort Glasses by Bonding Class, Not Within-Class Fragility

**Author:** Dave Goel ([ORCID 0009-0008-7568-1943](https://orcid.org/0009-0008-7568-1943))  
**Version:** `v3` (2026-12-26)  
**Permanent record:** https://mathpreprints.org/AFUGB.OLTSG  
**Preprint (Zenodo, v3):** https://doi.org/10.5281/zenodo.25643344  
**All versions (Zenodo):** https://doi.org/10.5281/zenodo.25434562

## Abstract

We test whether zero-temperature local atomic structure and finite-tolerance Hessian-spectral descriptors establish a cross-chemistry predictor of glass fragility across a uniform, replayable 47-material inorganic and metallic glass benchmark spanning 6 bonding classes (235 archived MACE-MP-0 structures and spectra plus 14 tightly converged float64 minima; offline replay, figure, and generation scripts are archived). They do not. In a retrospective slope-only leave-one-bonding-class-out (LOBCO) audit of m = 16 + A*X, the spectral-geometric descriptor Psi = R_lambda^(H) * sigma_theta^local / Z_bond (with no composition-specific band truncation) exhibits near-zero within-class correlation (r_within = +0.010) and is outperformed by a bonding-class descriptor-median reference model (r(log m) = +0.728, MRE = 16.3% vs. material-level Psi: r = +0.607, MRE = 17.4%, MeanRE = 24.7%). Under descriptive six-class cluster resampling (B = 5,000), every comparison crosses zero — including the spectral gain over pure geometry sigma_theta^local / Z_bond, all-47 gaps over matched one-parameter K/G and Poisson ratio nu, and error reduction below the 25.0% constant-median baseline. Moreover, Psi is sensitive to the covalent neighbor cutoff (16.5%-24.5% MRE), exhibits opposite endpoint biases on covalent oxides (+57.1%) and metavalent phase-change alloys (-30.4%), and degrades under source-traced alternative fragility labels (r dropping from +0.369 to +0.223 on 25 rows, and +0.663 to +0.483 excluding 1D Se). In contrast, targeted convergence and cross-protocol audits show that these descriptor values are largely stable across tested tolerances and potentials (though 33/47 benchmark glasses remain uncertified at tight float64 tolerances and the uMLIP comparisons use differing box sizes and quench schedules): float64 re-minimization on 14 spanning glasses (f_max <= 8.0e-5 eV/A, n_neg = 0) preserves Psi rank order (Spearman rho = +0.996, Pearson r = +0.993) and shifts held-out MRE only from 29.6% to 30.7%, while dimensionless spectral ratios agree across MatterSim-v1 (r = +0.991), Orb-v3-Cons (r = +0.969), and CHGNet (r = +0.879; full Psi r = +0.976) despite up to +81% raw stiffness drift and 39.3% median complex Jacobian modes in direct-force Orb-v3. Companion audits cover 6 organic molecular liquids, an exploratory metallic Voronoi correlate (r = -0.821, p_Bonf,6 = 3.5e-3), 14 classical controls, and finite-temperature dynamic propensity (14 melts, p_Holm = 0.168-0.625).

## Lean 4 Verification

Lean 4 source: https://github.com/david44hello/paper_glass-fragility-static-audit/tree/main/lean (checked with lake comparator and nanoda 0.4.32). Lemmas 2.1, 2.2 and 2.4 of this paper are proved in Lean using only Lean's three standard axioms (no result of the literature assumed), with the following scope limits: Lemma 2.1 covers the fixed-branch median estimator using fixed-vector curvatures or ordered eigenvalues (not arbitrary finite-strain estimators), with orthonormal modes for the compliance calculation; the pair-potential result in Lemma 2.4 covers finite sums over nonzero bonds with each potential twice continuously differentiable at its bond length; and Eq. (13) is proved for a given smooth family of minima. The 20 checked statements are the parts of these lemmas (15), the formula of Maloney and Lemaître for the relaxed elastic constants C_βγβγ along a given relaxed path, two facts on the definitions, and two examples. Not formalized: the side remarks inside these lemmas (numerical floor, geometric factors, m0 ≈ 16, reference pressure, embedded-atom potentials, loss of Cauchy symmetry), the inequality and the limit after Eq. (5), Eq. (6), the simulations, the data and the statistics.

Theorem numbers as in version 3 of the paper.

Blog and proof news: https://mathpreprints.org/u/davegoel/lean/repo/paper_glass-fragility-static-audit/

## Contents

- `paper/glass_fragility_static_audit_v3.pdf`: the paper (v3, 26 pages).
- `paper/glass_fragility_static_audit_v3.tex`: its LaTeX source.
- `paper/figures/fig1_fragility_scaling_audit.pdf, paper/figures/fig2_packing_gruneisen_projection.pdf, paper/figures/fig3_umlip_invariance_and_classical.pdf, paper/figures/fig4_finiteT_dynamics_and_propensity.pdf`: the figures.
- `lean/`: the Lean 4 formalization.
- `archive/`: the data of the replay archive and its description. The programs and the first drawing of the figures stay at the tag [`v1`](https://github.com/david44hello/paper_glass-fragility-static-audit/tree/v1/archive).
- `SHA256SUMS`: checksums of the files.

Earlier versions remain available at their tags.

## License

- The paper (`paper/`): Copyright (C) Dave Goel 2026–now. All rights reserved.
- The Lean 4 files and the documentation of this repository: Copyright (C) Dave Goel 2026–now. Apache License, Version 2.0.

<!-- TIMESTAMP_PROOFS_START -->
## Cryptographic Timestamp Proofs

Independent RFC 3161 and OpenTimestamps (Bitcoin blockchain) cryptographic timestamp proofs for each public release:

- **`v2`** — [`timestamps/v2/TIMESTAMP_PROOF.md`](https://github.com/david44hello/paper_glass-fragility-static-audit/blob/main/timestamps/v2/TIMESTAMP_PROOF.md) | signed manifest [`timestamps/v2/SHA256SUMS.txt`](https://github.com/david44hello/paper_glass-fragility-static-audit/blob/main/timestamps/v2/SHA256SUMS.txt) (3 files: PDF, TeX source, source archive) | RFC 3161 (DigiCert): `2026-12-24 05:30:19 UTC` (verified) | Bitcoin (OpenTimestamps): **Confirmed in Bitcoin block #981399** (`2026-12-24 05:59:36 UTC`)
- **`v3`** — [`timestamps/v3/TIMESTAMP_PROOF.md`](https://github.com/david44hello/paper_glass-fragility-static-audit/blob/main/timestamps/v3/TIMESTAMP_PROOF.md) | signed manifest [`timestamps/v3/SHA256SUMS.txt`](https://github.com/david44hello/paper_glass-fragility-static-audit/blob/main/timestamps/v3/SHA256SUMS.txt) (3 files: PDF, TeX source, source archive) | RFC 3161 (DigiCert): `2026-12-26 00:35:27 UTC` (verified) | Bitcoin (OpenTimestamps): **Confirmed in Bitcoin block #981618** (`2026-12-26 00:45:07 UTC`)

Each proof certifies its own signed `timestamps/<version>/SHA256SUMS.txt` manifest (distinct from any repository root `SHA256SUMS` file), listing the exact files covered by that release timestamp.

*Verify independently:* drag any `.ots` file together with its certified file onto [opentimestamps.org](https://opentimestamps.org), or verify any `.tsr` file with `openssl ts -verify`.
<!-- TIMESTAMP_PROOFS_END -->
