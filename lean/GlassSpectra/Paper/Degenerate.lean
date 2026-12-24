/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Paper.NonAffine

/-!
# Lemma 2.2: the derivative of the non-affine modulus without eigenvectors
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

section Entries
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Every entry of `A` has the derivative `A'` at `T`. -/
def EntryDeriv (A : ℝ → Matrix ι ι ℝ) (A' : Matrix ι ι ℝ) (T : ℝ) : Prop :=
  ∀ i j, HasDerivAt (fun t => A t i j) (A' i j) T

omit [DecidableEq ι] in
theorem EntryDeriv.mul {A B : ℝ → Matrix ι ι ℝ} {A' B' : Matrix ι ι ℝ} {T : ℝ}
    (hA : EntryDeriv A A' T) (hB : EntryDeriv B B' T) :
    EntryDeriv (fun t => A t * B t) (A' * B T + A T * B') T := fun i j => by
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun l _ => (hA i l).fun_mul (hB l j)
  simpa [Matrix.mul_apply, Finset.sum_add_distrib] using h

omit [Fintype ι] [DecidableEq ι] in
theorem EntryDeriv.unique {A B : ℝ → Matrix ι ι ℝ} {A' B' : Matrix ι ι ℝ} {T : ℝ}
    (hA : EntryDeriv A A' T) (hB : EntryDeriv B B' T) (h : A =ᶠ[𝓝 T] B) : A' = B' := by
  ext i j
  exact (hA i j).unique ((hB i j).congr_of_eventuallyEq (h.mono fun t ht => by simp only [ht]))

omit [Fintype ι] [DecidableEq ι] in
theorem EntryDeriv.add_const {A : ℝ → Matrix ι ι ℝ} {A' : Matrix ι ι ℝ} {T : ℝ}
    (hA : EntryDeriv A A' T) (C : Matrix ι ι ℝ) : EntryDeriv (fun t => A t + C) A' T :=
  fun i j => (hA i j).add_const (C i j)

omit [Fintype ι] [DecidableEq ι] in
theorem entryDeriv_const (C : Matrix ι ι ℝ) (T : ℝ) : EntryDeriv (fun _ => C) 0 T :=
  fun i j => hasDerivAt_const T (C i j)

theorem differentiableAt_det {A : ℝ → Matrix ι ι ℝ} {T : ℝ}
    (hA : ∀ i j, DifferentiableAt ℝ (fun t => A t i j) T) :
    DifferentiableAt ℝ (fun t => (A t).det) T := by
  simp only [Matrix.det_apply]
  exact DifferentiableAt.fun_sum fun σ _ =>
    (DifferentiableAt.fun_finsetProd fun i _ => hA (σ i) i).const_smul _

theorem differentiableAt_inv {A : ℝ → Matrix ι ι ℝ} {T : ℝ}
    (hA : ∀ i j, DifferentiableAt ℝ (fun t => A t i j) T) (h0 : (A T).det ≠ 0) (i j : ι) :
    DifferentiableAt ℝ (fun t => (A t)⁻¹ i j) T := by
  have h1 : ∀ t, (A t)⁻¹ i j = ((A t).det)⁻¹ * (A t).adjugate i j := fun t => by
    rw [Matrix.inv_def, Matrix.smul_apply, smul_eq_mul, Ring.inverse_eq_inv']
  simp only [h1]
  refine ((differentiableAt_det hA).fun_inv h0).fun_mul ?_
  simp only [Matrix.adjugate_apply]
  refine differentiableAt_det fun a b => ?_
  by_cases ha : a = j
  · subst ha
    simp only [Matrix.updateRow_self]
    exact differentiableAt_const _
  · simp only [Matrix.updateRow_ne ha]
    exact hA a b

end Entries

variable {N : ℕ}

/-- The orthogonal projection onto the uniform translations. -/
noncomputable def translationProj (N : ℕ) : Matrix (Coord N) (Coord N) ℝ :=
  (N : ℝ)⁻¹ • ∑ β, vecMulVec (translation N β) (translation N β)

theorem translationProj_mulVec (x : Config N) : translationProj N *ᵥ x =
    (N : ℝ)⁻¹ • ∑ β, (translation N β ⬝ᵥ x) • translation N β := by
  rw [translationProj, smul_mulVec, Matrix.sum_mulVec]
  congr 1
  refine Finset.sum_congr rfl fun β _ => ?_
  rw [vecMulVec_mulVec]
  simp

/-- The Hessian of a stable minimum and its pseudoinverse are inverse to each other on the
translation-free vectors. -/
theorem StableSpectrum.inverse (hN : 0 < N) {H : Matrix (Coord N) (Coord N) ℝ}
    {lam : Fin (3 * N - 3) → ℝ} {e : Fin (3 * N - 3) → Config N} (h : StableSpectrum H lam e) :
    (H + translationProj N) * (pseudoinverse H + translationProj N) = 1 ∧
    H * translationProj N = 0 ∧ translationProj N * H = 0 ∧
    pseudoinverse H * translationProj N = 0 ∧ translationProj N * pseudoinverse H = 0 := by
  have hN' : (N : ℝ) ≠ 0 := (Nat.cast_pos.2 hN).ne'
  obtain ⟨w, μ, hw, hμ, hcase⟩ := h.exists_frame hN
  have hP : ∀ k, pseudoinverse H *ᵥ w k = (μ k)⁻¹ • w k := fun k => pseudoinverse_mulVec h.symm (hμ k)
  -- on the frame, the projection is `0` or `1`
  have hT : ∀ k, (μ k ≠ 0 ∧ translationProj N *ᵥ w k = 0) ∨
      (μ k = 0 ∧ translationProj N *ᵥ w k = w k) := fun k => by
    rcases hcase k with ⟨h1, h2⟩ | ⟨h1, β, c, h2⟩
    · left
      refine ⟨h1, ?_⟩
      rw [translationProj_mulVec]
      simp [h2]
    · right
      refine ⟨h1, ?_⟩
      rw [translationProj_mulVec, h2]
      simp only [dotProduct_smul, translation_dot, smul_eq_mul, mul_ite, mul_zero, ite_smul,
        zero_smul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      rw [smul_smul]
      congr 1
      field_simp
  refine ⟨ext_frame hw fun k => ?_, ext_frame hw fun k => ?_, ext_frame hw fun k => ?_,
    ext_frame hw fun k => ?_, ext_frame hw fun k => ?_⟩
  · have h3 : (pseudoinverse H + translationProj N) *ᵥ w k =
        (μ k)⁻¹ • w k + translationProj N *ᵥ w k := by rw [add_mulVec, hP]
    rw [← mulVec_mulVec, h3, one_mulVec]
    rcases hT k with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · rw [h2, add_zero, mulVec_smul, add_mulVec, hμ, h2, add_zero, smul_smul, inv_mul_cancel₀ h1,
        one_smul]
    · rw [h2, h1, _root_.inv_zero, zero_smul, zero_add, add_mulVec, hμ, h2, h1, zero_smul, zero_add]
  all_goals
    rw [← mulVec_mulVec, zero_mulVec]
    rcases hT k with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> simp [h2, hμ, hP, h1, mulVec_smul]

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
  let H : ℝ → Matrix (Coord N) (Coord N) ℝ := fun t => hessian (U t) (r t)
  let Q : ℝ → Matrix (Coord N) (Coord N) ℝ := fun t => pseudoinverse (H t)
  let Pr := translationProj N
  have hH : EntryDeriv H H' T := hH'
  have hinv : ∀ᶠ t in 𝓝 T, (H t + Pr) * (Q t + Pr) = 1 ∧ H t * Pr = 0 ∧ Pr * H t = 0 ∧
      Q t * Pr = 0 ∧ Pr * Q t = 0 := hmin.mono fun t ⟨_, _, ht⟩ => ht.spectrum.inverse hN
  obtain ⟨i1, i2, i3, i4, i5⟩ := hinv.self_of_nhds
  have hAd : EntryDeriv (fun t => H t + Pr) H' T := hH.add_const Pr
  -- the pseudoinverse is differentiable
  have hdet : (H T + Pr).det ≠ 0 := fun h => by
    have := congrArg Matrix.det i1
    rw [det_mul, h, zero_mul, det_one] at this
    exact zero_ne_one this
  have hBeq : (fun t => (H t + Pr)⁻¹) =ᶠ[𝓝 T] fun t => Q t + Pr :=
    hinv.mono fun t ht => Matrix.inv_eq_right_inv ht.1
  let B' : Matrix (Coord N) (Coord N) ℝ := Matrix.of fun i j => deriv (fun t => (H t + Pr)⁻¹ i j) T
  have hB1 : EntryDeriv (fun t => (H t + Pr)⁻¹) B' T := fun i j =>
    (differentiableAt_inv (fun a b => (hAd a b).differentiableAt) hdet i j).hasDerivAt
  have hB : EntryDeriv (fun t => Q t + Pr) B' T := fun i j =>
    (hB1 i j).congr_of_eventuallyEq (hBeq.mono fun t ht => (congrFun (congrFun ht i) j).symm)
  have hQ : EntryDeriv Q B' T := fun i j => by simpa using (hB i j).sub_const (Pr i j)
  -- its derivative
  have h1 : H' * (Q T + Pr) + (H T + Pr) * B' = 0 :=
    (hAd.mul hB).unique (entryDeriv_const 1 T) (hinv.mono fun t ht => ht.1)
  have h2 : H' * Pr = 0 := by
    have := (hH.mul (entryDeriv_const Pr T)).unique (entryDeriv_const 0 T) (hinv.mono fun t ht => ht.2.1)
    simpa using this
  have h3 : Pr * H' = 0 := by
    have := ((entryDeriv_const Pr T).mul hH).unique (entryDeriv_const 0 T)
      (hinv.mono fun t ht => ht.2.2.1)
    simpa using this
  have i6 : (Q T + Pr) * (H T + Pr) = 1 := mul_eq_one_comm.1 i1
  have hB' : B' = -(Q T * H' * Q T) := by
    have h4 : (Q T + Pr) * (H' * (Q T + Pr)) + B' = 0 := by
      have := congrArg (fun X => (Q T + Pr) * X) h1
      simpa [Matrix.mul_add, ← Matrix.mul_assoc (Q T + Pr) (H T + Pr) B', i6] using this
    have h5 : (Q T + Pr) * (H' * (Q T + Pr)) = Q T * H' * Q T := by
      rw [Matrix.mul_add H', h2, add_zero, Matrix.add_mul, ← Matrix.mul_assoc Pr, h3,
        Matrix.zero_mul, add_zero, Matrix.mul_assoc]
    rw [h5] at h4
    exact eq_neg_of_add_eq_zero_right h4
  -- the quadratic form
  have hform : HasDerivAt (fun t => ∑ a, ∑ b, forceResponse (U t) (r t) 1 2 a *
      (Q t a b * forceResponse (U t) (r t) 1 2 b))
      (∑ a, ∑ b, (Ξ' a * (Q T a b * Ξ b) + Ξ a * (B' a b * Ξ b + Q T a b * Ξ' b))) T := by
    refine HasDerivAt.fun_sum fun a _ => HasDerivAt.fun_sum fun b _ => ?_
    subst hΞ
    exact (hΞ' a).fun_mul ((hQ a b).fun_mul (hΞ' b))
  have hval : ∑ a, ∑ b, (Ξ' a * (Q T a b * Ξ b) + Ξ a * (B' a b * Ξ b + Q T a b * Ξ' b)) =
      2 * (Ξ ⬝ᵥ (P *ᵥ Ξ')) - Ξ ⬝ᵥ (P *ᵥ (H' *ᵥ (P *ᵥ Ξ))) := by
    have e1 : ∀ (x y : Config N) (A : Matrix (Coord N) (Coord N) ℝ),
        ∑ a, ∑ b, x a * (A a b * y b) = x ⬝ᵥ (A *ᵥ y) := fun x y A => by
      simp [dotProduct, mulVec, Finset.mul_sum]
    have e2 : Ξ' ⬝ᵥ (Q T *ᵥ Ξ) = Ξ ⬝ᵥ (Q T *ᵥ Ξ') := by
      rw [symm_dot (pseudoinverse_symm _), dotProduct_comm]
    simp only [mul_add, Finset.sum_add_distrib, e1, e2]
    have e3 : Q T = P := hP.symm
    rw [hB', e3, neg_mulVec, dotProduct_neg, ← mulVec_mulVec, ← mulVec_mulVec]
    ring
  have hG : (fun t => c44 (nonaffineStiffness (U t) (r t) (V t))) = fun t => (V t)⁻¹ *
      ∑ a, ∑ b, forceResponse (U t) (r t) 1 2 a * (Q t a b * forceResponse (U t) (r t) 1 2 b) := by
    funext t
    simp [c44, nonaffineStiffness, dotProduct, mulVec, Finset.mul_sum, Q, H]
  have hGT := congrFun hG T
  have h := (hV'.fun_inv hV.ne').fun_mul hform
  rw [hG]
  refine h.congr_deriv ?_
  rw [show c44 (nonaffineStiffness (U T) (r T) (V T)) = _ from hGT, hval]
  have := hV.ne'
  field_simp

end GlassSpectra
