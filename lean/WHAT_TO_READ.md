# What to read

## The short way

1. `Challenge.lean` holds every definition and the 20 statements, with open proofs.
2. `GlassSpectra/Defs.lean` holds the same definitions for the library. The folder `GlassSpectra/Paper/` holds the same statements with their proofs. The proof of `hessian_symm` is in `GlassSpectra/Calculus.lean`.
3. `CLAIM_MAP.tsv` gives for each part of the paper the Lean name and its conditions.

## What is proved

| Paper | Lean | Conditions |
| --- | --- | --- |
| Lemma 2.1, scale invariance | `lemma_2_1_scale_invariance` | energy smooth at `r`, `V > 0`, a nonempty set of retained modes with positive eigenvalues, `α > 0`; nonzero denominators for `K/G` and `f_NA`; for the trimmed descriptors a nonempty set of kept modes; for the compliance orthonormal eigenvectors |
| Lemma 2.1, Grüneisen derivatives | `lemma_2_1_gruneisen` | energies smooth along the strain path near `V > 0`, eigenvalue positive near `V` and differentiable at `V`; for the finite-strain estimator `0 < v₋ < v₀ < v₊`, energies smooth at these volumes, a fixed nonempty list of modes, fixed branches, positive values at `v₋` and `v₊` (logarithmic branch) or a nonzero value at `v₀` (linearized branch) |
| Lemma 2.1, Eq. (10) | `lemma_2_1_anisotropic` | `H_str`, `H_soft` positive semidefinite, `α_soft > 0`, a nonempty set `K` of modes with positive eigenvalues that does not cut a degenerate level; orthonormal eigenvectors `e_k` of `H_str + H_soft` for its ordered eigenvalues `λ_k`, and `f(k) = e_kᵀ H_str e_k / λ_k` |
| Lemma 2.1 (i) | `lemma_2_1_soft_mode` | `M ≥ 2`; one eigenvalue is `ε > 0`, all others lie in a fixed interval `[a, b]` with `a > 0` |
| Lemma 2.1 (ii) | `lemma_2_1_trimming` | `q > 0`, `⌊q M⌋ ≥ 1`; two positive ordered spectra that differ only in the lowest eigenvalue have the same trimmed descriptors; for the bounds the kept eigenvalues lie in `[λ_min, λ_max]` with `λ_min > 0`, and the trimming keeps a mode, which is proved for `q ≤ 1/4` (both ends) and `q < 1` (low end) |
| Lemma 2.2, Cauchy–Schwarz | `lemma_2_2_width` | `M ≥ 1` positive eigenvalues |
| Lemma 2.2, Eq. (11) | `lemma_2_2_two_point` | `0 ≤ p ≤ 1`, `κ ≥ 1` |
| Lemma 2.2, shoving model | `lemma_2_2_shoving` | `τ₀, k_B, T_g > 0`; `G_∞` and `V_c` positive and differentiable at `T_g` |
| Lemma 2.2, Eq. (12) | `lemma_2_2_born_huang` | `G_aff > 0`, `0 ≤ f_NA < 1`, both moduli differentiable at `T > 0` |
| Lemma 2.2, the formula of Maloney and Lemaître | `relaxed_response` | `V > 0`; a path of configurations, continuously differentiable at `0`, on which all forces vanish near `0`; energy twice continuously differentiable there |
| Lemma 2.2, the sum over modes | `lemma_2_2_nonaffine_sum` | stable minimum of `N ≥ 1` atoms, `V > 0` |
| Lemma 2.2, Eq. (13) | `lemma_2_2_drift` | a given family of stable minima of `N ≥ 1` atoms; eigenvalues, eigenvectors and force differentiable at the point; `V > 0` and `e_IS` differentiable at `T > 0` |
| Lemma 2.2, degenerate spectra | `lemma_2_2_drift_degenerate` | a given path of stable minima of `N ≥ 1` atoms; Hessian, force and `V > 0` differentiable at `T` |
| Lemma 2.4, Eq. (14) | `lemma_2_4_isotropic` | isotropic, `G > 0`; `K > 0` for the existence of a Poisson ratio |
| Lemma 2.4, pair potentials | `lemma_2_4_pair` | cell of volume `V > 0`, finitely many pairs at nonzero distance, potentials twice continuously differentiable there, no prestress; isotropic for `C₁₂ = C₄₄` |
| Lemma 2.4, volume energy | `lemma_2_4_volume` | energy smooth at the cell of volume `V₀ > 0`, `U_vol` twice continuously differentiable at `V₀`, `U_vol'(V₀) = 0` |

`hessian_symm` and `pseudoinverse_penrose` are facts on the definitions. `stableMinimum_exists` and `pairModel_exists` are examples.

## How the statements express the paper

- **The energy.** `CellEnergy N` is a function `U(r, F)` of the `3N` coordinates `r` in the undeformed cell and of a homogeneous deformation `F` that carries the atoms along. `SmoothAt` says that it is twice continuously differentiable along every plane through a state.
- **Second derivatives.** `secondDeriv` is `∂²f/∂s∂t` of `f(x + s u + t v)`. The Hessian (`hessian`), the affine elastic constants (`affineStiffness`) and the non-affine force `Ξ` (`forceResponse`) are such derivatives of `U`. So the elastic constants are derivatives with respect to the displacement gradient. Without prestress they are the usual elastic constants.
- **The non-affine part.** `nonaffineStiffness` is `V⁻¹ Ξᵀ H⁻¹ Ξ`, the formula of Maloney and Lemaître, with `pseudoinverse` for `H⁻¹`. The paper takes this formula as the non-affine modulus and cites it. `relaxed_response` proves its meaning: if the atoms follow the deformation without forces, the second derivative of the energy, divided by the cell volume, is the affine minus the non-affine constant. The path of relaxed configurations is given there, its existence is not proved.
- **Strain paths.** A Grüneisen derivative compares cells of different volume. For each volume `v` the path gives the energy `U v` of that cell, as a function of the actual positions of the atoms in it, and the configuration `r v`. So each Hessian is the one of Eq. (2) in its own cell. In Lemma 2.2 the energies have a second label, `e_IS`, which is kept fixed in `Γ_k`.
- **Moduli.** `c44` is the response to the simple shear `F = 1 + γ e_y e_zᵀ`, which keeps the volume. It is the shear modulus `G`. `bulkModulus` is `(1/9) ∑ C_{ααββ}`.
- **Eigenvalues.** `modeEig H k` is the `k`-th eigenvalue in increasing order, with multiplicity. `retained H K` lists those with the indices `K`. The paper chooses `K` by numerical thresholds. Here `K` is any set of modes with positive eigenvalues.
- **Percentiles and trimming.** `percentile` interpolates linearly between the ordered values. `trimWindow q M` keeps the indices `k` with `⌊qM⌋ ≤ k < ⌊(1-q)M⌋`, counted from 0. `lowTrimWindow q M` keeps all `k ≥ ⌊qM⌋`. Eq. (3) prints the first. Some of the numerical scripts of the paper use the second, so both are covered.
- **Isotropy.** `IsIsotropicSolid` asks for the index symmetries of elastic constants and for invariance under every rotation. That such a tensor has two constants is used through special rotations and is part of the proof. `IsPoissonRatio` is defined by a uniaxial stress.
- **Stable minima.** `StableMinimum` says that the energy is smooth (`SmoothAt`), that all forces vanish, and that the Hessian vanishes on the translations and has `3N - 3` positive eigenvalues with orthonormal eigenvectors that are free of translations. Eq. (13) takes a smooth family of such minima as given, as the paper does.
- **Values that Lean fills in.** A quotient by zero, a derivative that does not exist, the logarithm of zero and the mean over an empty set are `0` in Lean. The hypotheses exclude these cases.

## Two conditions

- **`C₁₂ = C₄₄` for pair potentials.** Without prestress the affine elastic constants are symmetric in all four indices. In every cell this gives `C_{ααββ} = C_{αβαβ}`, in Voigt's notation `C₂₃ = C₄₄`, `C₁₃ = C₅₅` and `C₁₂ = C₆₆`. The equation `C₁₂ = C₄₄` follows if the constants are isotropic, as Lemma 2.4 says. A single small cell of a glass is only approximately isotropic.
- **A finite range.** The sum over pairs and periodic copies is finite, as for potentials with a cutoff.

## How the proofs go

- **Eq. (10) with degenerate levels** (`Paper/Anisotropic.lean`). The ordered eigenvalues need not be differentiable at a degenerate level. The sum of `g(λ_k)` over `K` is replaced by the trace of a polynomial of the matrix that agrees with `g` to first order at the eigenvalues in `K` and vanishes to first order at the others. By Weyl's inequality for ordered eigenvalues (`Spectral.lean`) the error is of second order. The derivative of the trace gives the formula for every orthonormal eigenbasis.
- **Eq. (13)** (`Paper/NonAffine.lean`). The modes and the three normalized translations form an orthonormal eigenbasis. In it the form `Ξᵀ H⁻¹ Ξ` is the sum over the modes near `T`, and the sum is differentiated term by term.
- **Degenerate spectra** (`Paper/Degenerate.lean`). Adding the projection onto the translations makes the Hessian invertible, and the inverse of a matrix is differentiated.
- **The formula of Maloney and Lemaître** (`Paper/Relaxation.lean`). The vanishing forces along the path are differentiated. This gives `H r'(0) = Ξ`, and the first Penrose condition does the rest.
- **Eq. (14)** (`Paper/Isotropic.lean`). Two half turns, the cyclic exchange of the axes and a rotation by 45 degrees give the relations between the constants.
- **Pair potentials** (`Paper/PairPotential.lean`). The second derivative of each bond energy is computed from the potential. The part without full symmetry is the prestress.

## What is not formalized

- The inequality for the relaxed rigid-body operator after Eq. (5), and Eq. (6) on bond angles.
- The choice of the retained modes by numerical thresholds, and the remark that a relative floor can drop a vanishing mode.
- The remark that geometric factors depend only on the atomic coordinates, the remark on prestress terms at a nonzero reference pressure, and the other remarks on scope in Section 2.
- The value `m₀ ≈ 16`, which is an observation.
- Sections 3 to 7: simulations, data and statistics.

## Checks

- `scripts/check.sh` compares the hashes of the statement files, scans the sources for open proofs, added axioms and unsafe constructs, builds everything, and compares Lean's axiom report for the declarations of `CLAIM_MAP.tsv` with `AUDIT.md`.
- `lake comparator` takes the 20 statements from a file with open proofs and checks with Lean's kernel and with independent checkers that the library proves exactly these statements from the three standard axioms.
- `lake env lean PrintAxioms.lean` prints the 20 statements and their axioms.

None of these checks can tell whether a statement says what the paper says. For that, compare `Challenge.lean` with the paper.

Copyright (C) Dave Goel 2026–now. Licensed under the Apache License 2.0; see LICENSE.
