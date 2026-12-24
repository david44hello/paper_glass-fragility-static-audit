/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import Mathlib

/-!
# Static descriptors of a glass: the statements

This file states Lemmas 2.1, 2.2 and 2.4 of the paper, with every definition they need, the formula of
Maloney and Lemaître that Lemma 2.2 cites, two facts on these definitions, and two examples in which
the hypotheses hold together. It imports only Mathlib. The proofs are in the library `GlassSpectra`.
No result of other authors is assumed.

An energy is a function `U(r, F)` of the atoms `r` and of a homogeneous deformation `F` of the cell.
Its second derivatives give the Hessian, the affine elastic constants and the non-affine force. The
relaxed elastic constants are built from these, and `relaxed_response` proves their meaning for a
single deformation `1 + s e_β e_γᵀ`.

Outside the range for which a definition is meant, Lean still gives a value: a quotient by zero, a
derivative that does not exist, the logarithm of zero and the mean over an empty set are `0`. The
hypotheses of each statement exclude these cases: smooth energies, positive volumes, temperatures
and eigenvalues, nonempty sets of modes, and denominators that are not zero.
-/

@[expose] public section

open Matrix

namespace GlassSpectra
noncomputable section

/-! ## The energy of a periodic cell and its second derivatives -/
section Energy

/-- The label `iα` of one Cartesian coordinate of `N` atoms. -/
abbrev Coord (N : ℕ) := Fin N × Fin 3
/-- The coordinates `r_{iα}` of `N` atoms in the undeformed cell. -/
abbrev Config (N : ℕ) := Coord N → ℝ
/-- A homogeneous deformation `F` of the cell. The undeformed cell is `F = 1`. -/
abbrev Deformation := Matrix (Fin 3) (Fin 3) ℝ
/-- A potential energy `U(r, F)`: atoms that sit at `r` in the undeformed cell are carried along by
the homogeneous deformation `F` of the cell. -/
abbrev CellEnergy (N : ℕ) := Config N × Deformation → ℝ
/-- A tensor of elastic constants `C_{αβγδ}`. The axes `x, y, z` are `0, 1, 2`. -/
abbrev Stiffness := Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ

/-- The second derivative `∂²f / ∂s ∂t` of `f (x + s u + t v)` at `s = t = 0`. -/
def secondDeriv {E : Type*} [AddCommGroup E] [Module ℝ E] (f : E → ℝ) (x u v : E) : ℝ :=
  deriv (fun s : ℝ => deriv (fun t : ℝ => f (x + s • u + t • v)) 0) 0

/-- `f` is twice continuously differentiable at `x`, along every plane through `x`. -/
def SmoothAt {E : Type*} [AddCommGroup E] [Module ℝ E] (f : E → ℝ) (x : E) : Prop :=
  ∀ u v : E, ContDiffAt ℝ 2 (fun p : ℝ × ℝ => f (x + p.1 • u + p.2 • v)) 0

variable {N : ℕ}

/-- The displacement of the single coordinate `a`. -/
def move (a : Coord N) : Config N × Deformation := (Pi.single a 1, 0)
/-- The displacement gradient `∂u_α / ∂x_β = 1`. -/
def strain (α β : Fin 3) : Config N × Deformation := (0, Matrix.single α β 1)

/-- The bare stiffness Hessian `H_{iα, jβ} = ∂²U / ∂r_{iα} ∂r_{jβ}` at the configuration `r` of the
undeformed cell. -/
def hessian (U : CellEnergy N) (r : Config N) : Matrix (Coord N) (Coord N) ℝ :=
  Matrix.of fun a b => secondDeriv U (r, 1) (move a) (move b)

/-- The affine (Born) elastic constants `V⁻¹ ∂²U / ∂F_{αβ} ∂F_{γδ}` of a cell of volume `V`. These are
derivatives with respect to the displacement gradient. For a cell without prestress they are the
usual elastic constants. -/
def affineStiffness (U : CellEnergy N) (r : Config N) (V : ℝ) : Stiffness := fun α β γ δ =>
  V⁻¹ * secondDeriv U (r, 1) (strain α β) (strain γ δ)

/-- The non-affine force `Ξ_{iα} = -∂²U / ∂r_{iα} ∂F_{βγ}`. -/
def forceResponse (U : CellEnergy N) (r : Config N) (β γ : Fin 3) : Config N := fun a =>
  -secondDeriv U (r, 1) (move a) (strain β γ)

/-- The inverse of a symmetric matrix on the orthogonal complement of its kernel, and `0` on the
kernel: the function `x ↦ x⁻¹`, with `0⁻¹ = 0`, applied to the eigenvalues. This is the
Moore–Penrose pseudoinverse, see `pseudoinverse_penrose`. -/
def pseudoinverse {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  cfc (fun x : ℝ => x⁻¹) H

/-- The Maloney–Lemaître non-affine elastic constants `V⁻¹ Ξᵀ H⁻¹ Ξ`. See `relaxed_response` for
their meaning. -/
def nonaffineStiffness (U : CellEnergy N) (r : Config N) (V : ℝ) : Stiffness := fun α β γ δ =>
  V⁻¹ * (forceResponse U r α β ⬝ᵥ (pseudoinverse (hessian U r) *ᵥ forceResponse U r γ δ))

/-- The relaxed elastic constants: affine minus non-affine. -/
def relaxedStiffness (U : CellEnergy N) (r : Config N) (V : ℝ) : Stiffness := fun α β γ δ =>
  affineStiffness U r V α β γ δ - nonaffineStiffness U r V α β γ δ

end Energy

/-! ## Elastic moduli of a tensor of elastic constants -/
section Moduli

/-- `C₁₁`. -/
def c11 (C : Stiffness) : ℝ := C 0 0 0 0
/-- `C₁₂`. -/
def c12 (C : Stiffness) : ℝ := C 0 0 1 1
/-- `C₄₄`, the response to the volume-preserving simple shear `F = 1 + γ e_y e_zᵀ`. For an isotropic
solid without prestress this is the shear modulus `G`. -/
def c44 (C : Stiffness) : ℝ := C 1 2 1 2
/-- The bulk modulus `K = (1/9) ∑ C_{ααββ}` of a solid without prestress. -/
def bulkModulus (C : Stiffness) : ℝ := (∑ α, ∑ β, C α α β β) / 9
/-- The normalized Cauchy pressure `Π_C = (C₁₂ - C₄₄) / G`. -/
def cauchyPressure (C : Stiffness) : ℝ := (c12 C - c44 C) / c44 C
/-- The non-affine fraction `f_NA = G_NA / G_aff`. -/
def nonaffineFraction {N : ℕ} (U : CellEnergy N) (r : Config N) (V : ℝ) : ℝ :=
  c44 (nonaffineStiffness U r V) / c44 (affineStiffness U r V)

/-- The stress `σ_{αβ} = ∑ C_{αβγδ} ε_{γδ}` of a linear elastic solid. -/
def stress (C : Stiffness) (ε : Matrix (Fin 3) (Fin 3) ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun α β => ∑ γ, ∑ δ, C α β γ δ * ε γ δ

/-- The elastic constants of an isotropic elastic solid: they have the symmetries
`C_{αβγδ} = C_{βαγδ} = C_{αβδγ} = C_{γδαβ}`, and every rotation leaves them unchanged. -/
structure IsIsotropicSolid (C : Stiffness) : Prop where
  swap_left : ∀ α β γ δ, C α β γ δ = C β α γ δ
  swap_right : ∀ α β γ δ, C α β γ δ = C α β δ γ
  major : ∀ α β γ δ, C α β γ δ = C γ δ α β
  rotation : ∀ Q : Matrix (Fin 3) (Fin 3) ℝ, Q ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ →
    ∀ α β γ δ, ∑ a, ∑ b, ∑ c, ∑ d, Q α a * Q β b * Q γ c * Q δ d * C a b c d = C α β γ δ

/-- `ν` is the Poisson ratio of `C`: some symmetric strain, with a stretch `ε_xx ≠ 0`, has the stress
`σ_xx ≠ 0` and no other stress component, and its lateral strains are `ε_yy = ε_zz = -ν ε_xx`. -/
def IsPoissonRatio (C : Stiffness) (ν : ℝ) : Prop :=
  ∃ ε : Matrix (Fin 3) (Fin 3) ℝ, ε.IsSymm ∧ ε 0 0 ≠ 0 ∧ stress C ε 0 0 ≠ 0 ∧
    (∀ α β, (α, β) ≠ (0, 0) → stress C ε α β = 0) ∧ ε 1 1 = -ν * ε 0 0 ∧ ε 2 2 = -ν * ε 0 0

end Moduli

/-! ## Energies made of pairs and of the cell volume -/
section PairEnergy

/-- Atoms in a periodic cell with central pair potentials. The columns of `cell` are the lattice
vectors. `bonds` lists the interacting pairs `(i, j, n)`: atom `i`, and the copy of atom `j` in the
cell `n`. The energy has the factor `1/2`, because a pair is meant to be listed in both orders. No
statement needs this. -/
structure PairModel (N : ℕ) where
  cell : Matrix (Fin 3) (Fin 3) ℝ
  bonds : Finset (Fin N × Fin N × (Fin 3 → ℤ))
  pot : Fin N → Fin N → ℝ → ℝ

variable {N : ℕ}

/-- The vector from atom `i` to the copy `n` of atom `j`, in the undeformed cell. -/
def PairModel.bondVector (P : PairModel N) (r : Config N) (b : Fin N × Fin N × (Fin 3 → ℤ)) :
    Fin 3 → ℝ := fun α =>
  r (b.2.1, α) - r (b.1, α) + ∑ k, P.cell α k * (b.2.2 k : ℝ)

/-- The Euclidean length of a vector. -/
def len (w : Fin 3 → ℝ) : ℝ := √(∑ α, w α ^ 2)

/-- The energy `½ ∑ φ_{ij}(|F r_{ij}|)` of central pair potentials. -/
def PairModel.energy (P : PairModel N) : CellEnergy N := fun x =>
  1 / 2 * ∑ b ∈ P.bonds, P.pot b.1 b.2.1 (len (x.2 *ᵥ P.bondVector x.1 b))

/-- The stress `V⁻¹ ∂U / ∂F_{αβ}` of the undeformed cell, that is, the prestress. -/
def prestress (U : CellEnergy N) (r : Config N) (V : ℝ) (α β : Fin 3) : ℝ :=
  V⁻¹ * deriv (fun s : ℝ => U ((r, 1) + s • strain α β)) 0

/-- A global cell-volume energy `U_vol(V₀ det F)`, which does not depend on the atoms. -/
def volumeEnergy (N : ℕ) (Uvol : ℝ → ℝ) (V₀ : ℝ) : CellEnergy N := fun x => Uvol (V₀ * x.2.det)

end PairEnergy

/-! ## Spectral descriptors -/
section Spectrum

/-- The eigenvalues of a symmetric matrix in increasing order, each as often as its multiplicity.
A matrix that is not symmetric gets the value `0`. -/
def modeEig {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ)
    (k : Fin (Fintype.card ι)) : ℝ :=
  open Classical in if h : H.IsHermitian then h.eigenvalues₀ (Fin.rev k) else 0

/-- The eigenvalues with the mode indices `K`, listed in increasing order. -/
def retained {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ)
    (K : Finset (Fin (Fintype.card ι))) : Fin K.card → ℝ :=
  fun j => modeEig H (K.orderEmbOfFin rfl j)

/-- The mean of `f` over a finite set of modes. -/
def mean {ι : Type*} (K : Finset ι) (f : ι → ℝ) : ℝ := (∑ k ∈ K, f k) / K.card
/-- The variance of `f` over a finite set of modes. -/
def variance {ι : Type*} (K : Finset ι) (f : ι → ℝ) : ℝ := mean K fun k => (f k - mean K f) ^ 2
/-- The spectral width `Λ_DW = ⟨λ⁻¹⟩ ⟨λ⟩` over a finite set of modes. -/
def widthDW {ι : Type*} (K : Finset ι) (lam : ι → ℝ) : ℝ :=
  mean K (fun k => (lam k)⁻¹) * mean K lam
/-- The variance of `ln λ` over a finite set of modes. -/
def varLog {ι : Type*} (K : Finset ι) (lam : ι → ℝ) : ℝ := variance K fun k => Real.log (lam k)

variable {M : ℕ}

/-- The values of `x` in increasing order. -/
def sorted (x : Fin M → ℝ) : Fin M → ℝ := x ∘ Tuple.sort x
/-- The `j`-th smallest value, counted from `0`, and `0` if `j ≥ M`. -/
def sortedAt (x : Fin M → ℝ) (j : ℕ) : ℝ := if h : j < M then sorted x ⟨j, h⟩ else 0
/-- The `p`-th percentile with linear interpolation (the default rule of NumPy), for `0 ≤ p ≤ 100` and `M ≥ 1`: the position
is `t = p (M - 1) / 100`, between the ordered values `⌊t⌋` and `⌊t⌋ + 1`. -/
def percentile (x : Fin M → ℝ) (p : ℝ) : ℝ :=
  let t := p / 100 * ((M : ℝ) - 1)
  (1 - Int.fract t) * sortedAt x ⌊t⌋₊ + Int.fract t * sortedAt x (⌊t⌋₊ + 1)
/-- The spectral compression `R_λ = (√λ)₁₀ / (√λ)₅₀`. -/
def compression (lam : Fin M → ℝ) : ℝ :=
  percentile (fun k => √(lam k)) 10 / percentile (fun k => √(lam k)) 50

/-- The trimming `[q, 1 - q]` of `M` ordered modes: it keeps the indices `k`, counted from `0`,
with `⌊q M⌋ ≤ k < ⌊(1 - q) M⌋`. -/
def trimWindow (q : ℝ) (M : ℕ) : Finset (Fin M) :=
  {k | ⌊q * M⌋₊ ≤ (k : ℕ) ∧ (k : ℕ) < ⌊(1 - q) * M⌋₊}
/-- The trimming `[q, 1]` of the low end only: it keeps the indices `k` with `⌊q M⌋ ≤ k`. -/
def lowTrimWindow (q : ℝ) (M : ℕ) : Finset (Fin M) := {k | ⌊q * M⌋₊ ≤ (k : ℕ)}
/-- The trimmed width `Λ_{DW,q}`: the width of the ordered eigenvalues with the kept indices `W`, for
example `W = trimWindow q M` or `W = lowTrimWindow q M`. -/
def trimmedWidth (W : Finset (Fin M)) (lam : Fin M → ℝ) : ℝ := widthDW W (sorted lam)
/-- The trimmed variance `V_{ln λ,q}`, for the kept indices `W`. -/
def trimmedVarLog (W : Finset (Fin M)) (lam : Fin M → ℝ) : ℝ := varLog W (sorted lam)

/-- The number `min (M, max (6, ⌊0.15 M⌋))` of soft modes in the local compliance. -/
def softCount (M : ℕ) : ℕ := min M (max 6 ⌊(15 / 100 : ℝ) * M⌋₊)
/-- The local compliance `ψ_i = ∑_{k < n_low} ‖e_{k,i}‖² / λ_k` of atom `i`. -/
def compliance {N : ℕ} (lam : Fin M → ℝ) (e : Fin M → Config N) (i : Fin N) : ℝ :=
  ∑ k ∈ Finset.univ.filter (fun k : Fin M => (k : ℕ) < softCount M), (∑ α, e k (i, α) ^ 2) / lam k
/-- The normalized compliance `ψ_i / ⟨ψ⟩`. -/
def normalizedCompliance {N : ℕ} (lam : Fin M → ℝ) (e : Fin M → Config N) (i : Fin N) : ℝ :=
  compliance lam e i / mean Finset.univ (compliance lam e)

end Spectrum

/-! ## Logarithmic derivatives and mode Grüneisen parameters -/
section LogDerivatives

/-- The derivative `df / d ln T` at `T > 0`, for `f` differentiable at `T`. -/
def derivLn (f : ℝ → ℝ) (T : ℝ) : ℝ := deriv (fun s => f (Real.exp s)) (Real.log T)
/-- The slope `β_X = -d ln X / d ln T` at `T > 0`, for `X` positive and differentiable at `T`. -/
def slope (X : ℝ → ℝ) (T : ℝ) : ℝ := -derivLn (fun T => Real.log (X T)) T

variable {N : ℕ}

/-- The mode Grüneisen derivative `-½ ∂ ln λ_k / ∂ ln V` at the volume `V > 0`, if `λ_k` is positive
and differentiable there. The strain path gives for each volume `v` the energy `U v` of the cell with
this volume, as a function of the actual positions of the atoms in it, and the configuration `r v`. -/
def modeGruneisen (U : ℝ → CellEnergy N) (r : ℝ → Config N) (k : Fin (Fintype.card (Coord N)))
    (V : ℝ) : ℝ :=
  -(1 / 2) * derivLn (fun v => Real.log (modeEig (hessian (U v) (r v)) k)) V

/-- The curvature `eᵀ H e` along a fixed vector `e`. -/
def curvature (U : CellEnergy N) (r : Config N) (e : Config N) : ℝ := e ⬝ᵥ (hessian U r *ᵥ e)

/-- The finite-strain Grüneisen estimator: `-½` times the median of `Δ ln λ_k / Δ ln V` over `n`
modes. The value `lam v k` of mode `k` is taken at the volumes `vm < v0 < vp`. The modes with
`lin k = true` use the linearized quotient `(λ⁺ - λ⁻) / (λ⁰ Δ ln V)`. -/
def finiteStrainGruneisen {n : ℕ} (lam : ℝ → Fin n → ℝ) (lin : Fin n → Bool) (vm v0 vp : ℝ) : ℝ :=
  -(1 / 2) * percentile (fun k => if lin k then
      (lam vp k - lam vm k) / (lam v0 k * (Real.log vp - Real.log vm))
    else (Real.log (lam vp k) - Real.log (lam vm k)) / (Real.log vp - Real.log vm)) 50

/-- An observable of an energy, or of a family of energies, is scale invariant at `U`: the energies
`α U` with `α > 0` all give the same value, and the derivative with respect to `α` is zero. -/
def ScaleInvariant {E : Type*} [SMul ℝ E] (obs : E → ℝ) (U : E) : Prop :=
  ∀ α : ℝ, 0 < α → obs (α • U) = obs U ∧ HasDerivAt (fun a : ℝ => obs (a • U)) 0 α

end LogDerivatives

/-! ## Stable basins, and the shoving model -/
section Basin

/-- The uniform translation of all atoms along the axis `β`. -/
def translation (N : ℕ) (β : Fin 3) : Config N := fun a => if a.2 = β then 1 else 0

/-- The full stable spectrum of a Hessian: `H` is symmetric, it vanishes on the three translations, and the
vectors `e_k` are orthonormal, free of translations, and eigenvectors with eigenvalues `λ_k > 0`, for
`k = 1, …, 3N - 3`. -/
structure StableSpectrum {N : ℕ} (H : Matrix (Coord N) (Coord N) ℝ) (lam : Fin (3 * N - 3) → ℝ)
    (e : Fin (3 * N - 3) → Config N) : Prop where
  symm : H.IsSymm
  translation_zero : ∀ β, H *ᵥ translation N β = 0
  orthonormal : ∀ j k, e j ⬝ᵥ e k = if j = k then 1 else 0
  translation_free : ∀ k β, e k ⬝ᵥ translation N β = 0
  eigen : ∀ k, H *ᵥ e k = lam k • e k
  pos : ∀ k, 0 < lam k

/-- The configuration `r` is a stable minimum of the energy `U` in the undeformed cell: `U` is smooth
there in the sense of `SmoothAt`, all forces vanish, and the Hessian has the full stable spectrum
`λ_k, e_k`. -/
structure StableMinimum {N : ℕ} (U : CellEnergy N) (r : Config N) (lam : Fin (3 * N - 3) → ℝ)
    (e : Fin (3 * N - 3) → Config N) : Prop where
  smooth : SmoothAt U (r, 1)
  stationary : ∀ a, HasDerivAt (fun s : ℝ => U ((r, 1) + s • move a)) 0 0
  spectrum : StableSpectrum (hessian U r) lam e

/-- The relaxation time `τ₀ exp (G_∞(T) V_c(T) / (k_B T))` of the shoving model. -/
def shovingTime (τ₀ kB : ℝ) (Ginf Vc : ℝ → ℝ) (T : ℝ) : ℝ :=
  τ₀ * Real.exp (Ginf T * Vc T / (kB * T))
/-- The fragility `m = ∂ log₁₀ τ / ∂ (T_g / T)` at `T = T_g`. -/
def fragility (τ : ℝ → ℝ) (Tg : ℝ) : ℝ := deriv (fun y => Real.logb 10 (τ (Tg / y))) 1

/-- The two-point measure `p δ_κ + (1 - p) δ_1`. -/
def twoPoint (p κ : ℝ) : MeasureTheory.Measure ℝ :=
  ENNReal.ofReal p • MeasureTheory.Measure.dirac κ +
    ENNReal.ofReal (1 - p) • MeasureTheory.Measure.dirac 1

/-- The Hessian `H(η) = α_soft [(1 + η) H_str + H_soft]`. -/
def anisotropic {ι : Type*} (Hstr Hsoft : Matrix ι ι ℝ) (αsoft η : ℝ) : Matrix ι ι ℝ :=
  αsoft • ((1 + η) • Hstr + Hsoft)
/-- The mean of `f` over the modes `K` with weights proportional to `w`. -/
def weightedMean {ι : Type*} (K : Finset ι) (w f : ι → ℝ) : ℝ := (∑ k ∈ K, w k * f k) / ∑ k ∈ K, w k

end Basin

/-! ## The statements -/
section Statements
open Filter Topology Asymptotics

/-- **Lemma 2.1, scale invariance.** Let `U` be smooth at the configuration `r`, in a cell of volume
`V > 0`, and let `K` be a nonempty set of mode indices with positive eigenvalues of the Hessian.
Replace `U` by `α U` with `α > 0`, and keep `r` and `K`. Then every ordered eigenvalue and every
elastic constant is multiplied by `α`. Every function of the retained eigenvalues and of the affine
and non-affine elastic constants that is homogeneous of degree `0` keeps its value and has the
derivative `0` in `α`. This holds for `R_λ`, for the trimmed `V_{ln λ,q}` and `Λ_{DW,q}` with any
nonempty set `W` of kept indices, for `K/G` and `f_NA` if their denominators are not zero, and for
the normalized compliance of every atom, where the same orthonormal eigenvectors serve for `U` and
`α U`. -/
theorem lemma_2_1_scale_invariance {N : ℕ} (U : CellEnergy N) (r : Config N) (V : ℝ) (_hV : 0 < V)
    (hU : SmoothAt U (r, 1)) (K : Finset (Fin (Fintype.card (Coord N)))) (_hK : K.Nonempty)
    (hpos : ∀ k ∈ K, 0 < modeEig (hessian U r) k) :
    (∀ α : ℝ, 0 < α → (∀ k, modeEig (hessian (α • U) r) k = α * modeEig (hessian U r) k) ∧
      affineStiffness (α • U) r V = α • affineStiffness U r V ∧
      nonaffineStiffness (α • U) r V = α • nonaffineStiffness U r V) ∧
    (∀ Φ : (Fin K.card → ℝ) → Stiffness → Stiffness → ℝ,
      (∀ c : ℝ, 0 < c → ∀ lam A B, Φ (c • lam) (c • A) (c • B) = Φ lam A B) →
      ScaleInvariant (fun W => Φ (retained (hessian W r) K) (affineStiffness W r V)
        (nonaffineStiffness W r V)) U) ∧
    ScaleInvariant (fun W => compression (retained (hessian W r) K)) U ∧
    (∀ W : Finset (Fin K.card), W.Nonempty →
      ScaleInvariant (fun U' => trimmedVarLog W (retained (hessian U' r) K)) U ∧
      ScaleInvariant (fun U' => trimmedWidth W (retained (hessian U' r) K)) U) ∧
    (c44 (relaxedStiffness U r V) ≠ 0 → ScaleInvariant
      (fun W => bulkModulus (relaxedStiffness W r V) / c44 (relaxedStiffness W r V)) U) ∧
    (c44 (affineStiffness U r V) ≠ 0 → ScaleInvariant (fun W => nonaffineFraction W r V) U) ∧
    (∀ e : Fin K.card → Config N, (∀ j k, e j ⬝ᵥ e k = if j = k then 1 else 0) →
      (∀ j, hessian U r *ᵥ e j = retained (hessian U r) K j • e j) →
      (∀ α : ℝ, 0 < α → ∀ j,
        hessian (α • U) r *ᵥ e j = retained (hessian (α • U) r) K j • e j) ∧
      ∀ i, ScaleInvariant
        (fun W => normalizedCompliance (retained (hessian W r) K) e i) U) := by
  sorry

/-- **Lemma 2.1, Grüneisen derivatives.** A strain path gives for each volume `v` the energy `U v`
of the cell with this volume and the configuration `r v`. Let `U v` be smooth at `r v` for `v` near
`V > 0`, and let the `k`-th eigenvalue be positive near `V` and differentiable at `V`. Then the mode
Grüneisen derivative at `V` is the same for the families `U` and `α U`, `α > 0`. A factor `A(v)`
that depends on the volume, is positive near `V` and differentiable at `V`, adds
`-½ d ln A / d ln V`. For volumes `0 < v₋ < v₀ < v₊` at which `U v` is smooth at `r v`, the
finite-strain estimator on a fixed nonempty list of modes and with fixed branches is also the same
for `U` and `α U`, if the modes of the logarithmic branch have positive values at `v₋` and `v₊`, and
those of the linearized branch a nonzero value at `v₀`. This holds for the curvatures along fixed
vectors, and for the ordered eigenvalues of the strained Hessians. -/
theorem lemma_2_1_gruneisen {N : ℕ} (U : ℝ → CellEnergy N) (r : ℝ → Config N) :
    (∀ (k : Fin (Fintype.card (Coord N))) (V : ℝ), 0 < V →
      (∀ᶠ v in 𝓝 V, SmoothAt (U v) (r v, 1)) → (∀ᶠ v in 𝓝 V, 0 < modeEig (hessian (U v) (r v)) k) →
      DifferentiableAt ℝ (fun v => modeEig (hessian (U v) (r v)) k) V →
      ScaleInvariant (fun W => modeGruneisen W r k V) U ∧
      ∀ A : ℝ → ℝ, (∀ᶠ v in 𝓝 V, 0 < A v) → DifferentiableAt ℝ A V →
        DifferentiableAt ℝ (fun v => modeEig (hessian (A v • U v) (r v)) k) V ∧
        modeGruneisen (fun v => A v • U v) r k V =
          modeGruneisen U r k V - 1 / 2 * derivLn (fun v => Real.log (A v)) V) ∧
    (∀ (n : ℕ) (vm v0 vp : ℝ) (lin : Fin n → Bool), 0 < n → 0 < vm → vm < v0 → v0 < vp →
      (∀ v ∈ ({vm, v0, vp} : Set ℝ), SmoothAt (U v) (r v, 1)) →
      ∀ mode : (ℝ → CellEnergy N) → ℝ → Fin n → ℝ,
        ((∃ e : Fin n → Config N, mode = fun W v k => curvature (W v) (r v) (e k)) ∨
          ∃ k' : Fin n → Fin (Fintype.card (Coord N)),
            mode = fun W v k => modeEig (hessian (W v) (r v)) (k' k)) →
        (∀ k, lin k = false → 0 < mode U vm k ∧ 0 < mode U vp k) →
        (∀ k, lin k = true → mode U v0 k ≠ 0) →
        ScaleInvariant (fun W => finiteStrainGruneisen (mode W) lin vm v0 vp) U) := by
  sorry

/-- **Lemma 2.1, Eq. (10).** Let `H_str` and `H_soft` be positive semidefinite, `α_soft > 0`, and
`H = H_str + H_soft`, with ordered eigenvalues `λ_k` and any orthonormal eigenvectors `e_k`. Let `K`
be a nonempty set of modes with `λ_k > 0` that does not cut through a degenerate level: no
eigenvalue occurs both in `K` and outside `K`. Then the derivative of `ln Λ_{DW,K}` of
`H(η) = α_soft [(1 + η) H_str + H_soft]` at `η = 0` is `E₊[f] - E₋[f]`, where
`f(k) = e_kᵀ H_str e_k / λ_k` lies in `[0, 1]` and `E_±` has the weights `λ_k^{±1}`. The difference
lies in `[-1, 1]`. Degenerate levels inside `K` are allowed. -/
theorem lemma_2_1_anisotropic {ι : Type*} [Fintype ι] [DecidableEq ι] (Hstr Hsoft : Matrix ι ι ℝ)
    (hstr : Hstr.PosSemidef) (hsoft : Hsoft.PosSemidef) (αsoft : ℝ) (hα : 0 < αsoft)
    (K : Finset (Fin (Fintype.card ι))) (hK : K.Nonempty)
    (hpos : ∀ k ∈ K, 0 < modeEig (Hstr + Hsoft) k)
    (hcut : ∀ j ∈ K, ∀ k ∉ K, modeEig (Hstr + Hsoft) j ≠ modeEig (Hstr + Hsoft) k)
    (e : Fin (Fintype.card ι) → ι → ℝ) (he : ∀ j k, e j ⬝ᵥ e k = if j = k then 1 else 0)
    (heig : ∀ k, (Hstr + Hsoft) *ᵥ e k = modeEig (Hstr + Hsoft) k • e k)
    (f : Fin (Fintype.card ι) → ℝ)
    (hf : ∀ k ∈ K, f k = e k ⬝ᵥ (Hstr *ᵥ e k) / modeEig (Hstr + Hsoft) k) :
    (∀ αstr : ℝ, anisotropic Hstr Hsoft αsoft (αstr / αsoft - 1) = αstr • Hstr + αsoft • Hsoft) ∧
    HasDerivAt (fun η => Real.log (widthDW K (modeEig (anisotropic Hstr Hsoft αsoft η))))
      (weightedMean K (modeEig (Hstr + Hsoft)) f -
        weightedMean K (fun k => (modeEig (Hstr + Hsoft) k)⁻¹) f) 0 ∧
    (∀ k ∈ K, f k ∈ Set.Icc (0 : ℝ) 1) ∧
    weightedMean K (modeEig (Hstr + Hsoft)) f -
      weightedMean K (fun k => (modeEig (Hstr + Hsoft) k)⁻¹) f ∈ Set.Icc (-1 : ℝ) 1 := by
  sorry

/-- **Lemma 2.1 (i).** Fix `M ≥ 2` and `0 < a ≤ b`. For `0 < ε` let one eigenvalue be `ε` and let
all others lie in `[a, b]`. They may depend on `ε`. As `ε → 0⁺`, the untrimmed width is `Θ(ε⁻¹)`,
and the untrimmed variance of `ln λ` is `Θ((ln ε)²)`, more exactly `(M - 1)/M² (ln ε)² + O(|ln ε|)`.
For the spectrum `(ε, 1, 1)` it is `2/9 (ln ε)²`. -/
theorem lemma_2_1_soft_mode {M : ℕ} [NeZero M] (hM : 2 ≤ M) (a b : ℝ) (ha : 0 < a) (_hab : a ≤ b)
    (lam : ℝ → Fin M → ℝ) (h0 : ∀ ε, 0 < ε → lam ε 0 = ε)
    (h1 : ∀ ε, 0 < ε → ∀ k, k ≠ 0 → lam ε k ∈ Set.Icc a b) :
    (fun ε => widthDW Finset.univ (lam ε)) =Θ[𝓝[>] 0] (fun ε => ε⁻¹) ∧
    (fun ε => varLog Finset.univ (lam ε)) =Θ[𝓝[>] 0] (fun ε => Real.log ε ^ 2) ∧
    (fun ε => varLog Finset.univ (lam ε) - ((M : ℝ) - 1) / (M : ℝ) ^ 2 * Real.log ε ^ 2)
      =O[𝓝[>] 0] (fun ε => |Real.log ε|) ∧
    ∀ ε : ℝ, 0 < ε → varLog Finset.univ ![ε, 1, 1] = 2 / 9 * Real.log ε ^ 2 := by
  sorry

/-- **Lemma 2.1 (ii).** Let `q > 0` and `⌊q M⌋ ≥ 1`. The trimming `[q, 1 - q]` of both ends and the
trimming `[q, 1]` of the low end both drop the lowest mode. The first keeps a mode if `q ≤ 1/4`, the
second if `q < 1`. For both, the trimmed descriptors of a positive spectrum do not depend on the
lowest eigenvalue, as long as it stays the lowest. If a mode is kept and the kept eigenvalues lie in
`[λ_min, λ_max]` with `λ_min > 0`, then the trimmed width is at most
`(λ_max + λ_min)² / (4 λ_max λ_min) ≤ λ_max / λ_min`, and the trimmed variance of `ln λ` is at most
`¼ (ln (λ_max / λ_min))²`. -/
theorem lemma_2_1_trimming {M : ℕ} [NeZero M] (q : ℝ) (hq : 0 < q) (hqM : 1 ≤ ⌊q * M⌋₊) :
    (q ≤ 1 / 4 → (trimWindow q M).Nonempty) ∧ (q < 1 → (lowTrimWindow q M).Nonempty) ∧
    ∀ W : Finset (Fin M), W = trimWindow q M ∨ W = lowTrimWindow q M →
      (0 : Fin M) ∉ W ∧
      (∀ lam lam' : Fin M → ℝ, Monotone lam → Monotone lam' → 0 < lam 0 → 0 < lam' 0 →
        (∀ k, k ≠ 0 → lam k = lam' k) →
        trimmedWidth W lam = trimmedWidth W lam' ∧ trimmedVarLog W lam = trimmedVarLog W lam') ∧
      (W.Nonempty → ∀ (lam : Fin M → ℝ) (lmin lmax : ℝ), 0 < lmin →
        (∀ k ∈ W, sorted lam k ∈ Set.Icc lmin lmax) →
        trimmedWidth W lam ≤ (lmax + lmin) ^ 2 / (4 * lmax * lmin) ∧
        (lmax + lmin) ^ 2 / (4 * lmax * lmin) ≤ lmax / lmin ∧
        trimmedVarLog W lam ≤ 1 / 4 * Real.log (lmax / lmin) ^ 2) := by
  sorry

/-- **Lemma 2.2, Cauchy–Schwarz.** For a nonempty positive spectrum the width is at least `1`, with
equality if and only if all eigenvalues are equal. -/
theorem lemma_2_2_width {M : ℕ} [NeZero M] (lam : Fin M → ℝ) (hlam : ∀ k, 0 < lam k) :
    1 ≤ widthDW Finset.univ lam ∧
    (widthDW Finset.univ lam = 1 ↔ ∀ j k, lam j = lam k) := by
  sorry

/-- **Lemma 2.2, Eq. (11).** For `0 ≤ p ≤ 1` and `κ ≥ 1` the two-point measure `p δ_κ + (1 - p) δ_1`
is a probability measure, its width `⟨λ⁻¹⟩ ⟨λ⟩` is `1 + p (1 - p) (κ - 1)² / κ`, and its variance of
`ln λ` is `p (1 - p) (ln κ)²`. -/
theorem lemma_2_2_two_point (p κ : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) (hκ : 1 ≤ κ) :
    MeasureTheory.IsProbabilityMeasure (twoPoint p κ) ∧
    (∫ x, x⁻¹ ∂twoPoint p κ) * (∫ x, x ∂twoPoint p κ) = 1 + p * (1 - p) * (κ - 1) ^ 2 / κ ∧
    ProbabilityTheory.variance Real.log (twoPoint p κ) = p * (1 - p) * Real.log κ ^ 2 := by
  sorry

/-- **Lemma 2.2, shoving model.** Let `τ(T) = τ₀ exp (G_∞(T) V_c(T) / (k_B T))` with constants
`τ₀, k_B > 0`, and let `G_∞` and `V_c` be positive and differentiable at `T_g > 0`. Then the
fragility exists and is `m = m₀ [1 + β_{G_∞} - T_g α_{V_c}]`, where `m₀ = log₁₀ (τ(T_g) / τ₀)`,
`β_{G_∞} = -d ln G_∞ / d ln T` and `α_{V_c} = d ln V_c / dT` at `T_g`. -/
theorem lemma_2_2_shoving (τ₀ kB Tg : ℝ) (Ginf Vc : ℝ → ℝ) (hτ : 0 < τ₀) (hkB : 0 < kB) (hTg : 0 < Tg)
    (hG : 0 < Ginf Tg) (hVc : 0 < Vc Tg) (hG' : DifferentiableAt ℝ Ginf Tg)
    (hVc' : DifferentiableAt ℝ Vc Tg) :
    DifferentiableAt ℝ (fun y => Real.logb 10 (shovingTime τ₀ kB Ginf Vc (Tg / y))) 1 ∧
    fragility (shovingTime τ₀ kB Ginf Vc) Tg =
      Real.logb 10 (shovingTime τ₀ kB Ginf Vc Tg / τ₀) *
        (1 + slope Ginf Tg - Tg * deriv (fun T => Real.log (Vc T)) Tg) := by
  sorry

/-- **Lemma 2.2, Eq. (12).** Let `G_aff` and `G_NA` be differentiable at `T > 0`, with `G_aff > 0`
and `f_NA = G_NA / G_aff` in `[0, 1)`. Then `G_rel = G_aff - G_NA` is positive, and `β_{G_rel}` is
`β_{G_aff} + (1 - f_NA)⁻¹ (f_NA β_{G_aff} + G_aff⁻¹ dG_NA / d ln T)`. -/
theorem lemma_2_2_born_huang (Gaff Gna : ℝ → ℝ) (T : ℝ) (hT : 0 < T) (hGaff : DifferentiableAt ℝ Gaff T)
    (hGna : DifferentiableAt ℝ Gna T) (hpos : 0 < Gaff T)
    (hf : Gna T / Gaff T ∈ Set.Ico (0 : ℝ) 1) :
    0 < Gaff T - Gna T ∧
    slope (fun T => Gaff T - Gna T) T = slope Gaff T + 1 / (1 - Gna T / Gaff T) *
      (Gna T / Gaff T * slope Gaff T + 1 / Gaff T * derivLn Gna T) := by
  sorry

/-- The Hessian of a smooth energy is a symmetric matrix. -/
theorem hessian_symm {N : ℕ} (U : CellEnergy N) (r : Config N) (hU : SmoothAt U (r, 1)) :
    (hessian U r).IsSymm := by
  sorry

/-- The matrix `pseudoinverse H` of a symmetric `H` satisfies the four Penrose conditions, and it
inverts `H` on every eigenvector with nonzero eigenvalue. -/
theorem pseudoinverse_penrose {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ)
    (hH : H.IsSymm) :
    H * pseudoinverse H * H = H ∧ pseudoinverse H * H * pseudoinverse H = pseudoinverse H ∧
    (H * pseudoinverse H).IsSymm ∧ (pseudoinverse H * H).IsSymm ∧
    ∀ (v : ι → ℝ) (μ : ℝ), H *ᵥ v = μ • v → pseudoinverse H *ᵥ v = μ⁻¹ • v := by
  sorry

/-- **The meaning of the relaxed elastic constants** (Maloney and Lemaître). Shear or stretch a cell
of volume `V > 0` by `F = 1 + s e_β e_γᵀ`, and let the atoms follow along a path `r(s)`,
continuously differentiable at `s = 0`, on which all forces vanish for `s` near `0`. If the energy
is twice continuously differentiable in `(r, s)` at `(r(0), 0)`, then the second derivative of the
relaxed energy `U(r(s), F)` at `s = 0`, divided by `V`, is the affine minus the non-affine elastic
constant. -/
theorem relaxed_response {N : ℕ} (U : CellEnergy N) (V : ℝ) (_hV : 0 < V) (β γ : Fin 3)
    (r : ℝ → Config N) (hr : ContDiffAt ℝ 1 r 0)
    (hU : ContDiffAt ℝ 2 (fun p : Config N × ℝ => U (p.1, 1 + p.2 • Matrix.single β γ 1)) (r 0, 0))
    (hforce : ∀ᶠ s in 𝓝 (0 : ℝ), ∀ a : Coord N,
      HasDerivAt (fun t : ℝ => U (r s + t • Pi.single a 1, 1 + s • Matrix.single β γ 1)) 0 0) :
    V⁻¹ * deriv (deriv fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) 0 =
      relaxedStiffness U (r 0) V β γ β γ := by
  sorry

/-- **Lemma 2.2, the non-affine modulus.** At a stable minimum of `N ≥ 1` atoms, in a cell of volume
`V > 0`, with the full stable spectrum `λ_1, …, λ_{3N-3}` the modulus `G_NA = V⁻¹ Ξᵀ H⁻¹ Ξ` is
`V⁻¹ ∑ Ξ_k² / λ_k`, with `Ξ_k = e_kᵀ Ξ`. -/
theorem lemma_2_2_nonaffine_sum {N : ℕ} (hN : 0 < N) (U : CellEnergy N) (r : Config N) (V : ℝ)
    (_hV : 0 < V) (lam : Fin (3 * N - 3) → ℝ) (e : Fin (3 * N - 3) → Config N)
    (h : StableMinimum U r lam e) :
    c44 (nonaffineStiffness U r V) = V⁻¹ * ∑ k, (e k ⬝ᵥ forceResponse U r 1 2) ^ 2 / lam k := by
  sorry

/-- **Lemma 2.2, Eq. (13).** A smooth family of basins of `N ≥ 1` atoms is given. It is labelled by
the volume `v` and the inherent structure energy `u` (a label, no relation to the value of `U v u`
is needed): the energy `U v u`, its stable minimum `r v u`, and the full stable spectrum
`lam k v u`, `e k v u`. The eigenvalues, the eigenvectors and the force `Ξ` are differentiable at
`(V(T), E(T))`, and `V > 0` and `E` are differentiable at `T > 0`. Then `G_NA(T)` is differentiable,
and `dG_NA / d ln T` is the printed sum, with `Γ_k = -½ ∂ ln λ_k / ∂ ln V` at fixed `u`. No `Ξ_k`
needs to be nonzero, and the eigenvalues need not be distinct. -/
theorem lemma_2_2_drift {N : ℕ} (hN : 0 < N) (U : ℝ → ℝ → CellEnergy N) (r : ℝ → ℝ → Config N)
    (lam : Fin (3 * N - 3) → ℝ → ℝ → ℝ) (e : Fin (3 * N - 3) → ℝ → ℝ → Config N)
    (V E : ℝ → ℝ) (T : ℝ) (hT : 0 < T) (hV : 0 < V T) (hV' : DifferentiableAt ℝ V T)
    (hE' : DifferentiableAt ℝ E T)
    (hmin : ∀ᶠ p : ℝ × ℝ in 𝓝 (V T, E T), StableMinimum (U p.1 p.2) (r p.1 p.2)
      (fun k => lam k p.1 p.2) (fun k => e k p.1 p.2))
    (hlam : ∀ k, DifferentiableAt ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T))
    (he : ∀ k, DifferentiableAt ℝ (fun p : ℝ × ℝ => e k p.1 p.2) (V T, E T))
    (hΞ : DifferentiableAt ℝ (fun p : ℝ × ℝ => forceResponse (U p.1 p.2) (r p.1 p.2) 1 2) (V T, E T))
    (G : ℝ → ℝ) (hG : ∀ t, G t = c44 (nonaffineStiffness (U (V t) (E t)) (r (V t) (E t)) (V t)))
    (Ξ : Fin (3 * N - 3) → ℝ → ℝ)
    (hΞk : ∀ k t, Ξ k t = e k (V t) (E t) ⬝ᵥ forceResponse (U (V t) (E t)) (r (V t) (E t)) 1 2)
    (Γ : Fin (3 * N - 3) → ℝ)
    (hΓ : ∀ k, Γ k = -(1 / 2) * derivLn (fun v => Real.log (lam k v (E T))) (V T)) :
    DifferentiableAt ℝ G T ∧
    derivLn G T = -G T * derivLn (fun t => Real.log (V t)) T + (V T)⁻¹ * ∑ k,
      (2 * Ξ k T / lam k (V T) (E T) * derivLn (Ξ k) T + Ξ k T ^ 2 / lam k (V T) (E T) *
        (2 * Γ k * derivLn (fun t => Real.log (V t)) T +
          -deriv (fun u => Real.log (lam k (V T) u)) (E T) * derivLn E T)) := by
  sorry

/-- **Lemma 2.2, degenerate spectra.** Along a given path of stable minima of `N ≥ 1` atoms the
modulus `G_NA(t)` can be differentiated without eigenvectors. Let the Hessian `H(t)`, the force
`Ξ(t)` and the volume `V(t) > 0` be differentiable at `T`, with derivatives `H'`, `Ξ'` and `V'`.
Then `dG_NA/dt = -G_NA V'/V + V⁻¹ (2 Ξᵀ H⁻¹ Ξ' - Ξᵀ H⁻¹ H' H⁻¹ Ξ)`, with `H⁻¹` the pseudoinverse.
Nothing is assumed about the smoothness of eigenvalues or eigenvectors. -/
theorem lemma_2_2_drift_degenerate {N : ℕ} (hN : 0 < N) (U : ℝ → CellEnergy N) (r : ℝ → Config N)
    (V : ℝ → ℝ) (T : ℝ) (hV : 0 < V T)
    (hmin : ∀ᶠ t in 𝓝 T, ∃ lam e, StableMinimum (U t) (r t) lam e)
    (V' : ℝ) (hV' : HasDerivAt V V' T) (H' : Matrix (Coord N) (Coord N) ℝ)
    (hH' : ∀ a b, HasDerivAt (fun t => hessian (U t) (r t) a b) (H' a b) T)
    (Ξ' : Config N) (hΞ' : ∀ a, HasDerivAt (fun t => forceResponse (U t) (r t) 1 2 a) (Ξ' a) T)
    (P : Matrix (Coord N) (Coord N) ℝ) (hP : P = pseudoinverse (hessian (U T) (r T)))
    (Ξ : Config N) (hΞ : Ξ = forceResponse (U T) (r T) 1 2) :
    HasDerivAt (fun t => c44 (nonaffineStiffness (U t) (r t) (V t)))
      (-c44 (nonaffineStiffness (U T) (r T) (V T)) * (V' / V T) +
        (V T)⁻¹ * (2 * (Ξ ⬝ᵥ (P *ᵥ Ξ')) - Ξ ⬝ᵥ (P *ᵥ (H' *ᵥ (P *ᵥ Ξ))))) T := by
  sorry

/-- **Lemma 2.4, Eq. (14).** For every isotropic elastic solid with `G > 0` the normalized Cauchy
pressure is `K/G - 5/3`. If `ν` is its Poisson ratio, then `1 - 2ν ≠ 0`, and it is also
`(4ν - 1)/(1 - 2ν)`. A Poisson ratio exists if `K > 0`. -/
theorem lemma_2_4_isotropic (C : Stiffness) (hC : IsIsotropicSolid C) (hG : 0 < c44 C) :
    cauchyPressure C = bulkModulus C / c44 C - 5 / 3 ∧
    (∀ ν, IsPoissonRatio C ν → 1 - 2 * ν ≠ 0 ∧ cauchyPressure C = (4 * ν - 1) / (1 - 2 * ν)) ∧
    (0 < bulkModulus C → ∃ ν, IsPoissonRatio C ν) := by
  sorry

/-- **Lemma 2.4, central pair potentials.** Let the energy of a cell of volume `V > 0` be a finite
sum of central pair potentials over pairs of atoms and periodic copies at nonzero distance, each
twice continuously differentiable at the distance of its pair. If the cell has zero prestress, all
nine components, then the affine elastic constants do not change under any permutation of the four
indices. So `C_{ααββ} = C_{αβαβ}` for all axes `α, β`, in every cell. If the affine elastic
constants are those of an isotropic solid, this says `C₁₂^aff = C₄₄^aff`, and `Π_C^aff = 0` if
`C₄₄^aff ≠ 0`. -/
theorem lemma_2_4_pair {N : ℕ} (P : PairModel N) (r : Config N) (V : ℝ) (hV : 0 < V)
    (hbond : ∀ b ∈ P.bonds, P.bondVector r b ≠ 0)
    (hpot : ∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector r b)))
    (hzero : ∀ α β, prestress P.energy r V α β = 0) :
    (∀ (p : Equiv.Perm (Fin 4)) (i : Fin 4 → Fin 3),
      affineStiffness P.energy r V (i (p 0)) (i (p 1)) (i (p 2)) (i (p 3)) =
        affineStiffness P.energy r V (i 0) (i 1) (i 2) (i 3)) ∧
    (∀ α β, affineStiffness P.energy r V α α β β = affineStiffness P.energy r V α β α β) ∧
    (IsIsotropicSolid (affineStiffness P.energy r V) →
      c12 (affineStiffness P.energy r V) = c44 (affineStiffness P.energy r V) ∧
      (c44 (affineStiffness P.energy r V) ≠ 0 →
        cauchyPressure (affineStiffness P.energy r V) = 0)) := by
  sorry

/-- **Lemma 2.4, cell-volume energy.** Let `U` be smooth at the undeformed cell of volume `V₀ > 0`,
and let `U_vol` be twice continuously differentiable at `V₀` with `U_vol'(V₀) = 0`. Adding
`U_vol(V₀ det F)` to the energy adds `K_vol = V₀ U_vol''(V₀)` to `K`, `C₁₁` and `C₁₂` and nothing to
`G = C₄₄`, for the affine and for the relaxed elastic constants. The volume energy itself is
constant under every simple shear `F = 1 + γ e_y e_zᵀ`. -/
theorem lemma_2_4_volume {N : ℕ} (U : CellEnergy N) (r : Config N) (V₀ : ℝ) (hV : 0 < V₀)
    (hU : SmoothAt U (r, 1)) (Uvol : ℝ → ℝ) (hvol : ContDiffAt ℝ 2 Uvol V₀)
    (hzero : deriv Uvol V₀ = 0) (C : CellEnergy N → Stiffness)
    (hC : C = (fun W => affineStiffness W r V₀) ∨ C = (fun W => relaxedStiffness W r V₀)) :
    bulkModulus (C (U + volumeEnergy N Uvol V₀)) =
      bulkModulus (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c11 (C (U + volumeEnergy N Uvol V₀)) = c11 (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c12 (C (U + volumeEnergy N Uvol V₀)) = c12 (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c44 (C (U + volumeEnergy N Uvol V₀)) = c44 (C U) ∧
    ∀ γ : ℝ, volumeEnergy N Uvol V₀ (r, 1 + γ • Matrix.single 1 2 1) =
      volumeEnergy N Uvol V₀ (r, 1) := by
  sorry

/-- The conditions on a stable minimum can hold together: there is an energy of two atoms that meets
all of them and has `G_NA = 1 / V` for every volume `V > 0`. The proof takes an isotropic spring
that couples to the shear. -/
theorem stableMinimum_exists : ∃ (U : CellEnergy 2) (lam : Fin (3 * 2 - 3) → ℝ)
    (e : Fin (3 * 2 - 3) → Config 2), StableMinimum U 0 lam e ∧
      ∀ V : ℝ, 0 < V → c44 (nonaffineStiffness U 0 V) = V⁻¹ := by
  sorry

/-- The conditions on pair potentials can hold together: there is a pair model with one atom in the
cell that meets all of them with `V = 1` and has isotropic affine elastic constants with
`C₄₄^aff > 0`. The proof takes a simple cubic crystal of unit volume with springs of equal strength,
at rest, to the first and the second neighbours. -/
theorem pairModel_exists : ∃ P : PairModel 1, (∀ b ∈ P.bonds, P.bondVector 0 b ≠ 0) ∧
    (∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector 0 b))) ∧
    (∀ α β, prestress P.energy 0 1 α β = 0) ∧ IsIsotropicSolid (affineStiffness P.energy 0 1) ∧
    0 < c44 (affineStiffness P.energy 0 1) := by
  sorry

end Statements

end
end GlassSpectra
