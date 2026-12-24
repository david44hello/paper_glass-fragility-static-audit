/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import Mathlib

/-!
# Static descriptors of a glass: the definitions

The energy of a periodic cell, its Hessian, its elastic constants, and the spectral descriptors
that are built from the ordered eigenvalues of the Hessian.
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

end
end GlassSpectra
