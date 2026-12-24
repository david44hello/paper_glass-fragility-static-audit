/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Spectral
public import GlassSpectra.Paper.Lemma22

/-!
# Lemma 2.2: the non-affine modulus and Eq. (13)
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

section Pseudoinverse
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem pseudoinverse_mulVec {H : Matrix ι ι ℝ} (hH : H.IsSymm) {v : ι → ℝ} {μ : ℝ}
    (h : H *ᵥ v = μ • v) : pseudoinverse H *ᵥ v = μ⁻¹ • v :=
  cfc_mulVec hH (fun x => x⁻¹) h

theorem ext_frame {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) {A B : Matrix ι ι ℝ}
    (h : ∀ k, A *ᵥ e k = B *ᵥ e k) : A = B := by
  refine Matrix.ext_of_mulVec_single fun i => ?_
  rw [he.expand (Pi.single i 1), mulVec_sum, mulVec_sum]
  exact Finset.sum_congr rfl fun k _ => by rw [mulVec_smul, mulVec_smul, h]

theorem pseudoinverse_symm (H : Matrix ι ι ℝ) : (pseudoinverse H).IsSymm := by
  have h : IsSelfAdjoint (pseudoinverse H) := cfc_predicate _ _
  exact isHermitian_iff_isSymm.1 h

end Pseudoinverse

/-- The matrix `pseudoinverse H` of a symmetric `H` satisfies the four Penrose conditions, and it
inverts `H` on every eigenvector with nonzero eigenvalue. -/
theorem pseudoinverse_penrose {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ)
    (hH : H.IsSymm) :
    H * pseudoinverse H * H = H ∧ pseudoinverse H * H * pseudoinverse H = pseudoinverse H ∧
    (H * pseudoinverse H).IsSymm ∧ (pseudoinverse H * H).IsSymm ∧
    ∀ (v : ι → ℝ) (μ : ℝ), H *ᵥ v = μ • v → pseudoinverse H *ᵥ v = μ⁻¹ • v := by
  obtain ⟨e, he, heH⟩ := exists_frame (isHermitian_iff_isSymm.2 hH)
  have hP : ∀ k, pseudoinverse H *ᵥ e k = (modeEig H k)⁻¹ • e k :=
    fun k => pseudoinverse_mulVec hH (heH k)
  have hcomm : H * pseudoinverse H = pseudoinverse H * H := ext_frame he fun k => by
    rw [← mulVec_mulVec, ← mulVec_mulVec, hP, heH, mulVec_smul, mulVec_smul, hP, heH, smul_comm]
  have hs : (H * pseudoinverse H).IsSymm := by
    rw [Matrix.IsSymm, transpose_mul, hH.eq, (pseudoinverse_symm H).eq, hcomm]
  refine ⟨ext_frame he fun k => ?_, ext_frame he fun k => ?_, hs, hcomm ▸ hs,
    fun v μ h => pseudoinverse_mulVec hH h⟩
  · rw [← mulVec_mulVec, ← mulVec_mulVec, heH, mulVec_smul, mulVec_smul, hP, mulVec_smul, heH,
      smul_smul, smul_smul]
    by_cases h : modeEig H k = 0
    · simp [h]
    · congr 1; field_simp
  · rw [← mulVec_mulVec, ← mulVec_mulVec, hP, mulVec_smul, mulVec_smul, heH, mulVec_smul, hP,
      smul_smul, smul_smul]
    by_cases h : modeEig H k = 0
    · simp [h]
    · congr 1; field_simp

section Stable
variable {N : ℕ}

theorem translation_dot (β γ : Fin 3) :
    translation N β ⬝ᵥ translation N γ = if β = γ then (N : ℝ) else 0 := by
  simp only [dotProduct, translation, Fintype.sum_prod_type, mul_ite, mul_one, mul_zero]
  by_cases h : β = γ
  · subst h; simp
  · simp [h, Ne.symm h]

/-- The modes and the normalized translations together are an orthonormal eigenbasis. -/
theorem StableSpectrum.exists_equiv (hN : 0 < N) {H : Matrix (Coord N) (Coord N) ℝ}
    {lam : Fin (3 * N - 3) → ℝ} {e : Fin (3 * N - 3) → Config N} (h : StableSpectrum H lam e) :
    ∃ σ : Fin (Fintype.card (Coord N)) ≃ Fin (3 * N - 3) ⊕ Fin 3,
      IsFrame (fun k => Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) (σ k)) ∧
      ∀ k, H *ᵥ Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) (σ k) =
        Sum.elim lam (fun _ => (0 : ℝ)) (σ k) •
          Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) (σ k) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hc : (√(N : ℝ))⁻¹ * (√(N : ℝ))⁻¹ * N = 1 := by
    rw [← mul_inv, Real.mul_self_sqrt hN'.le, inv_mul_cancel₀ hN'.ne']
  have hcard : Fintype.card (Fin (3 * N - 3) ⊕ Fin 3) = Fintype.card (Coord N) := by
    simp only [Fintype.card_sum, Fintype.card_fin, Fintype.card_prod]
    omega
  let σ : Fin (Fintype.card (Coord N)) ≃ Fin (3 * N - 3) ⊕ Fin 3 :=
    (Fintype.equivFinOfCardEq hcard).symm
  have hw : ∀ i j : Fin (3 * N - 3) ⊕ Fin 3,
      Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) i ⬝ᵥ
        Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) j = if i = j then 1 else 0 := by
    rintro (i | i) (j | j)
    · simpa using h.orthonormal i j
    · simp [h.translation_free]
    · simp [dotProduct_comm _ (e j), h.translation_free]
    · simp only [Sum.elim_inr, smul_dotProduct, dotProduct_smul, translation_dot, smul_eq_mul,
        Sum.inr.injEq]
      split_ifs
      · linarith
      · simp
  refine ⟨σ, fun i j => ?_, fun k => ?_⟩
  · simpa only [σ.apply_eq_iff_eq] using hw (σ i) (σ j)
  · rcases σ k with i | i
    · exact h.eigen i
    · simp [mulVec_smul, h.translation_zero]

theorem StableSpectrum.exists_frame (hN : 0 < N) {H : Matrix (Coord N) (Coord N) ℝ}
    {lam : Fin (3 * N - 3) → ℝ} {e : Fin (3 * N - 3) → Config N} (h : StableSpectrum H lam e) :
    ∃ (w : Fin (Fintype.card (Coord N)) → Config N) (μ : Fin (Fintype.card (Coord N)) → ℝ),
      IsFrame w ∧ (∀ k, H *ᵥ w k = μ k • w k) ∧
      ∀ k, (μ k ≠ 0 ∧ ∀ β, translation N β ⬝ᵥ w k = 0) ∨
        (μ k = 0 ∧ ∃ (β : Fin 3) (c : ℝ), w k = c • translation N β) := by
  obtain ⟨σ, h1, h2⟩ := h.exists_equiv hN
  refine ⟨_, _, h1, h2, fun k => ?_⟩
  rcases σ k with i | i
  · exact Or.inl ⟨(h.pos i).ne', fun β => by
      rw [dotProduct_comm]; exact h.translation_free i β⟩
  · exact Or.inr ⟨rfl, i, _, rfl⟩

/-- At a stable minimum the pseudoinverse has the spectral sum as its quadratic form. -/
theorem StableSpectrum.form (hN : 0 < N) {H : Matrix (Coord N) (Coord N) ℝ}
    {lam : Fin (3 * N - 3) → ℝ} {e : Fin (3 * N - 3) → Config N} (h : StableSpectrum H lam e)
    (x : Config N) : x ⬝ᵥ (pseudoinverse H *ᵥ x) = ∑ k, (e k ⬝ᵥ x) ^ 2 / lam k := by
  obtain ⟨σ, h1, h2⟩ := h.exists_equiv hN
  rw [h1.form (pseudoinverse_symm H) (fun k => pseudoinverse_mulVec h.symm (h2 k)) x,
    Equiv.sum_comp σ fun i => (Sum.elim lam (fun _ => (0 : ℝ)) i)⁻¹ *
      (Sum.elim e (fun β => (√(N : ℝ))⁻¹ • translation N β) i ⬝ᵥ x) ^ 2, Fintype.sum_sum_type]
  simp [div_eq_inv_mul]

/-- **Lemma 2.2, the non-affine modulus.** At a stable minimum of `N ≥ 1` atoms, in a cell of volume
`V > 0`, with the full stable spectrum `λ_1, …, λ_{3N-3}` the modulus `G_NA = V⁻¹ Ξᵀ H⁻¹ Ξ` is
`V⁻¹ ∑ Ξ_k² / λ_k`, with `Ξ_k = e_kᵀ Ξ`. -/
theorem lemma_2_2_nonaffine_sum {N : ℕ} (hN : 0 < N) (U : CellEnergy N) (r : Config N) (V : ℝ)
    (_hV : 0 < V) (lam : Fin (3 * N - 3) → ℝ) (e : Fin (3 * N - 3) → Config N)
    (h : StableMinimum U r lam e) :
    c44 (nonaffineStiffness U r V) = V⁻¹ * ∑ k, (e k ⬝ᵥ forceResponse U r 1 2) ^ 2 / lam k := by
  rw [c44, nonaffineStiffness, h.spectrum.form hN]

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
  have hspec : ∀ᶠ p : ℝ × ℝ in 𝓝 (V T, E T), StableSpectrum
      (hessian (U p.1 p.2) (r p.1 p.2)) (fun k => lam k p.1 p.2) (fun k => e k p.1 p.2) :=
    hmin.mono fun _ h => h.spectrum
  have hpos : ∀ k, 0 < lam k (V T) (E T) := hspec.self_of_nhds.pos
  have hpath : HasDerivAt (fun t => (V t, E t)) (deriv V T, deriv E T) T :=
    hV'.hasDerivAt.prodMk hE'.hasDerivAt
  -- the sum near `T`
  have hsum : G =ᶠ[𝓝 T] fun t => (V t)⁻¹ * ∑ k, Ξ k t ^ 2 / lam k (V t) (E t) := by
    have h1 : ∀ᶠ t in 𝓝 T, StableSpectrum (hessian (U (V t) (E t)) (r (V t) (E t)))
        (fun k => lam k (V t) (E t)) (fun k => e k (V t) (E t)) :=
      hpath.continuousAt.eventually hspec
    filter_upwards [h1] with t ht
    rw [hG, c44, nonaffineStiffness, ht.form hN]
    simp only [hΞk]
  -- the derivatives of the parts
  have hΞ' : ∀ k, DifferentiableAt ℝ (Ξ k) T := fun k => by
    have h1 : DifferentiableAt ℝ (fun p : ℝ × ℝ =>
        e k p.1 p.2 ⬝ᵥ forceResponse (U p.1 p.2) (r p.1 p.2) 1 2) (V T, E T) := by
      simp only [dotProduct]
      exact DifferentiableAt.fun_sum fun a _ =>
        ((differentiableAt_pi.1 (he k)) a).mul ((differentiableAt_pi.1 hΞ) a)
    have h2 : Ξ k = (fun p : ℝ × ℝ => e k p.1 p.2 ⬝ᵥ forceResponse (U p.1 p.2) (r p.1 p.2) 1 2) ∘
        fun t => (V t, E t) := funext fun t => hΞk k t
    rw [h2]
    exact DifferentiableAt.comp T h1 hpath.differentiableAt
  -- the partial derivatives of the eigenvalues
  have hlv : ∀ k, HasDerivAt (fun v => lam k v (E T))
      (fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (1, 0)) (V T) := fun k =>
    (hlam k).hasFDerivAt.comp_hasDerivAt (V T) (f := fun v => (v, E T))
      ((hasDerivAt_id (V T)).prodMk (hasDerivAt_const (V T) (E T)))
  have hlu : ∀ k, HasDerivAt (fun u => lam k (V T) u)
      (fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (0, 1)) (E T) := fun k =>
    (hlam k).hasFDerivAt.comp_hasDerivAt (E T) (f := fun u => (V T, u))
      ((hasDerivAt_const (E T) (V T)).prodMk (hasDerivAt_id (E T)))
  have hlt : ∀ k, HasDerivAt (fun t => lam k (V t) (E t))
      (deriv V T * fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (1, 0) +
        deriv E T * fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (0, 1)) T := fun k => by
    have h1 := (hlam k).hasFDerivAt.comp_hasDerivAt T hpath
    refine h1.congr_deriv ?_
    have h2 : ((deriv V T, deriv E T) : ℝ × ℝ) =
        deriv V T • ((1 : ℝ), (0 : ℝ)) + deriv E T • ((0 : ℝ), (1 : ℝ)) := by simp
    rw [h2, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  have hD := (hV'.hasDerivAt.fun_inv hV.ne').fun_mul (HasDerivAt.fun_sum (u := Finset.univ)
    fun k _ => ((hΞ' k).hasDerivAt.fun_pow 2).fun_div (hlt k) (hpos k).ne')
  have hG' : DifferentiableAt ℝ G T := (hsum.differentiableAt_iff).2 hD.differentiableAt
  refine ⟨hG', ?_⟩
  rw [derivLn_eq hT hG', hsum.deriv_eq, hD.deriv, hsum.self_of_nhds,
    derivLn_eq hT (hV'.log hV.ne'), deriv.log hV' hV.ne', derivLn_eq hT hE']
  have hΓ' : ∀ k, 2 * Γ k = -(V T * (fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (1, 0) /
      lam k (V T) (E T))) := fun k => by
    rw [hΓ, derivLn_eq hV ((hlv k).differentiableAt.log (hpos k).ne'),
      deriv.log (hlv k).differentiableAt (hpos k).ne', (hlv k).deriv]
    ring
  have hu' : ∀ k, deriv (fun u => Real.log (lam k (V T) u)) (E T) =
      fderiv ℝ (fun p : ℝ × ℝ => lam k p.1 p.2) (V T, E T) (0, 1) / lam k (V T) (E T) := fun k => by
    rw [deriv.log (hlu k).differentiableAt (hpos k).ne', (hlu k).deriv]
  simp only [hΓ', hu', fun k => derivLn_eq hT (hΞ' k)]
  rw [mul_add]
  congr 1
  · generalize ∑ k, Ξ k T ^ 2 / lam k (V T) (E T) = A
    have := hV.ne'
    field_simp
  · rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have h1 := hV.ne'
    have h2 := (hpos k).ne'
    field_simp
    ring

end Stable

end GlassSpectra
