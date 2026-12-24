/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Defs

/-!
# Ordered eigenvalues of symmetric matrices

Eigenbasis expansions, the comparison of ordered eigenvalues, and polynomials of a matrix.
-/

@[expose] public section

open Matrix Polynomial

namespace GlassSpectra

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `e` is an orthonormal family of as many vectors as the dimension. -/
def IsFrame (e : Fin (Fintype.card ι) → ι → ℝ) : Prop :=
  ∀ j k, e j ⬝ᵥ e k = if j = k then 1 else 0

/-- Parseval's identity. -/
theorem IsFrame.dot {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) (x y : ι → ℝ) :
    x ⬝ᵥ y = ∑ k, (e k ⬝ᵥ x) * (e k ⬝ᵥ y) := by
  let P : Matrix (Fin (Fintype.card ι)) ι ℝ := Matrix.of e
  have h1 : P * Pᵀ = 1 := by
    ext j k
    rw [Matrix.mul_apply', Matrix.one_apply]
    exact he j k
  have h2 : Pᵀ * P = 1 := (Matrix.mul_eq_one_comm_of_card_eq _ _ _ (Fintype.card_fin _)).1 h1
  calc x ⬝ᵥ y = x ⬝ᵥ ((Pᵀ * P) *ᵥ y) := by rw [h2, one_mulVec]
    _ = (P *ᵥ x) ⬝ᵥ (P *ᵥ y) := by
      rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
    _ = _ := rfl

theorem IsFrame.expand {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) (x : ι → ℝ) :
    x = ∑ k, (e k ⬝ᵥ x) • e k := by
  funext i
  have := he.dot (Pi.single i 1) x
  rw [single_one_dotProduct] at this
  rw [this, Finset.sum_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [dotProduct_single_one, Pi.smul_apply, smul_eq_mul, mul_comm]

omit [DecidableEq ι] in
theorem symm_dot {H : Matrix ι ι ℝ} (hH : H.IsSymm) (x y : ι → ℝ) :
    x ⬝ᵥ (H *ᵥ y) = (H *ᵥ x) ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hH.eq]

/-- The quadratic form of a symmetric matrix in an eigenbasis. -/
theorem IsFrame.form {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) {H : Matrix ι ι ℝ}
    (hH : H.IsSymm) {μ : Fin (Fintype.card ι) → ℝ} (hμ : ∀ k, H *ᵥ e k = μ k • e k) (x : ι → ℝ) :
    x ⬝ᵥ (H *ᵥ x) = ∑ k, μ k * (e k ⬝ᵥ x) ^ 2 := by
  rw [he.dot]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [symm_dot hH, hμ, smul_dotProduct, smul_eq_mul]
  ring

theorem IsFrame.trace {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) (A : Matrix ι ι ℝ) :
    A.trace = ∑ k, e k ⬝ᵥ (A *ᵥ e k) := by
  let P : Matrix (Fin (Fintype.card ι)) ι ℝ := Matrix.of e
  have h1 : P * Pᵀ = 1 := by
    ext j k
    rw [Matrix.mul_apply', Matrix.one_apply]
    exact he j k
  have h2 : Pᵀ * P = 1 := (Matrix.mul_eq_one_comm_of_card_eq _ _ _ (Fintype.card_fin _)).1 h1
  calc A.trace = (P * (A * Pᵀ)).trace := by
        rw [Matrix.trace_mul_comm, Matrix.mul_assoc, h2, Matrix.mul_one]
    _ = _ := rfl

/-- Every symmetric matrix has a frame of eigenvectors for its ordered eigenvalues. -/
theorem exists_frame {H : Matrix ι ι ℝ} (hH : H.IsHermitian) :
    ∃ e : Fin (Fintype.card ι) → ι → ℝ, IsFrame e ∧ ∀ k, H *ᵥ e k = modeEig H k • e k := by
  let σ : Fin (Fintype.card ι) ≃ ι := Fintype.equivOfCardEq (Fintype.card_fin _)
  refine ⟨fun k => ⇑(hH.eigenvectorBasis (σ (Fin.rev k))), fun j k => ?_, fun k => ?_⟩
  · have h := orthonormal_iff_ite.1 hH.eigenvectorBasis.orthonormal (σ (Fin.rev j)) (σ (Fin.rev k))
    simp only [EmbeddingLike.apply_eq_iff_eq, Fin.rev_inj] at h
    rw [← h, EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
    simp
  · have h := hH.mulVec_eigenvectorBasis (σ (Fin.rev k))
    have h2 : hH.eigenvalues (σ (Fin.rev k)) = modeEig H k := by
      rw [modeEig, dite_eq_left hH]
      simp [Matrix.IsHermitian.eigenvalues, σ]
    rw [h, h2]

theorem modeEig_monotone (H : Matrix ι ι ℝ) : Monotone (modeEig H) := by
  intro j k hjk
  unfold modeEig
  split_ifs with h
  · exact h.eigenvalues₀_antitone (Fin.rev_le_rev.2 hjk)
  · exact le_rfl

/-- Comparison of ordered eigenvalues: if the quadratic form of `A` is at most the one of `B` plus
`c |x|²`, then every ordered eigenvalue of `A` is at most the one of `B` plus `c`. -/
theorem eig_le_of_form_le {A B : Matrix ι ι ℝ} (hA : A.IsSymm) (hB : B.IsSymm)
    {a b : Fin (Fintype.card ι) → ι → ℝ} (ha : IsFrame a) (hb : IsFrame b)
    {α β : Fin (Fintype.card ι) → ℝ} (hα : Monotone α) (hβ : Monotone β)
    (hAa : ∀ k, A *ᵥ a k = α k • a k) (hBb : ∀ k, B *ᵥ b k = β k • b k) (c : ℝ)
    (h : ∀ x, x ⬝ᵥ (A *ᵥ x) ≤ x ⬝ᵥ (B *ᵥ x) + c * (x ⬝ᵥ x)) (k : Fin (Fintype.card ι)) :
    α k ≤ β k + c := by
  let v : {j // j ≠ k} → ι → ℝ := fun j => if j.1 < k then a j.1 else b j.1
  have hker : LinearMap.ker (Matrix.mulVecLin (Matrix.of v)) ≠ ⊥ := by
    apply LinearMap.ker_ne_bot_of_finrank_lt
    rw [Module.finrank_fintype_fun_eq_card, Module.finrank_fintype_fun_eq_card,
      Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_subtype_eq]
    have := k.pos
    omega
  obtain ⟨x, hx, hx0⟩ := (Submodule.ne_bot_iff _).1 hker
  have hv : ∀ j : {j // j ≠ k}, v j ⬝ᵥ x = 0 := fun j => congrFun (LinearMap.mem_ker.1 hx) j
  have hlo : ∀ j, j < k → a j ⬝ᵥ x = 0 := fun j hj => by
    simpa [v, hj] using hv ⟨j, hj.ne⟩
  have hhi : ∀ j, k < j → b j ⬝ᵥ x = 0 := fun j hj => by
    simpa [v, hj.not_gt] using hv ⟨j, hj.ne'⟩
  have hpos : 0 < x ⬝ᵥ x := by
    have := dotProduct_star_self_pos_iff (v := x)
    simpa using this.2 hx0
  have h1 : α k * (x ⬝ᵥ x) ≤ x ⬝ᵥ (A *ᵥ x) := by
    rw [ha.form hA hAa, ha.dot, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rcases lt_or_ge j k with hj | hj
    · simp [hlo j hj]
    · nlinarith [hα hj, sq_nonneg (a j ⬝ᵥ x)]
  have h2 : x ⬝ᵥ (B *ᵥ x) ≤ β k * (x ⬝ᵥ x) := by
    rw [hb.form hB hBb, hb.dot, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rcases lt_or_ge k j with hj | hj
    · simp [hhi j hj]
    · nlinarith [hβ hj, sq_nonneg (b j ⬝ᵥ x)]
  have h3 := h x
  by_contra hlt
  push Not at hlt
  nlinarith

/-- An ordered list of eigenvalues with an orthonormal eigenbasis is the list `modeEig`. -/
theorem modeEig_unique {H : Matrix ι ι ℝ} (hH : H.IsSymm) {e : Fin (Fintype.card ι) → ι → ℝ}
    (he : IsFrame e) {μ : Fin (Fintype.card ι) → ℝ} (hμ : Monotone μ)
    (h : ∀ k, H *ᵥ e k = μ k • e k) (k : Fin (Fintype.card ι)) : modeEig H k = μ k := by
  have hH' : H.IsHermitian := by rwa [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial]
  obtain ⟨a, ha, haH⟩ := exists_frame hH'
  apply le_antisymm
  · simpa using eig_le_of_form_le hH hH ha he (modeEig_monotone H) hμ haH h 0 (by simp) k
  · simpa using eig_le_of_form_le hH hH he ha hμ (modeEig_monotone H) h haH 0 (by simp) k

omit [Fintype ι] [DecidableEq ι] in
theorem isHermitian_iff_isSymm {H : Matrix ι ι ℝ} : H.IsHermitian ↔ H.IsSymm := by
  rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, Matrix.IsSymm]

/-- The ordered eigenvalues scale with a positive factor. -/
theorem modeEig_smul (H : Matrix ι ι ℝ) {c : ℝ} (hc : 0 < c) (k : Fin (Fintype.card ι)) :
    modeEig (c • H) k = c * modeEig H k := by
  by_cases hH : H.IsHermitian
  · obtain ⟨e, he, heH⟩ := exists_frame hH
    refine modeEig_unique ((isHermitian_iff_isSymm.1 hH).smul c) he (μ := fun k => c * modeEig H k)
      (fun i j hij => mul_le_mul_of_nonneg_left (modeEig_monotone H hij) hc.le) (fun j => ?_) k
    rw [smul_mulVec, heH, smul_smul]
  · have h2 : ¬ (c • H).IsHermitian := fun h => hH <| by
      have := (isHermitian_iff_isSymm.1 h).smul c⁻¹
      rw [smul_smul, inv_mul_cancel₀ hc.ne', one_smul] at this
      exact isHermitian_iff_isSymm.2 this
    rw [modeEig, modeEig, dite_eq_right hH, dite_eq_right h2, mul_zero]

/-- Weyl's inequality for a line of symmetric matrices. -/
theorem exists_modeEig_lipschitz {H S : Matrix ι ι ℝ} (hH : H.IsSymm) (hS : S.IsSymm) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (t : ℝ) (k : Fin (Fintype.card ι)),
      |modeEig (H + t • S) k - modeEig H k| ≤ C * |t| := by
  let C : ℝ := ∑ i, ∑ j, |S i j|
  have hC : ∀ x : ι → ℝ, |x ⬝ᵥ (S *ᵥ x)| ≤ C * (x ⬝ᵥ x) := by
    intro x
    have hx : ∀ i, x i ^ 2 ≤ x ⬝ᵥ x := fun i => by
      rw [dotProduct, sq]
      exact Finset.single_le_sum (f := fun i => x i * x i) (fun i _ => mul_self_nonneg _)
        (Finset.mem_univ i)
    have h1 : x ⬝ᵥ (S *ᵥ x) = ∑ i, ∑ j, x i * (S i j * x j) := by
      simp [dotProduct, mulVec, Finset.mul_sum]
    rw [h1, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    have h2 : |x i| * |x j| ≤ x ⬝ᵥ x := by
      nlinarith [hx i, hx j, sq_nonneg (|x i| - |x j|), sq_abs (x i), sq_abs (x j)]
    calc |x i * (S i j * x j)| = |S i j| * (|x i| * |x j|) := by rw [abs_mul, abs_mul]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
  refine ⟨C, Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _,
    fun t k => ?_⟩
  have hHt : (H + t • S).IsSymm := hH.add (hS.smul t)
  obtain ⟨a, ha, haH⟩ := exists_frame (isHermitian_iff_isSymm.2 hHt)
  obtain ⟨b, hb, hbH⟩ := exists_frame (isHermitian_iff_isSymm.2 hH)
  have hform : ∀ x : ι → ℝ, x ⬝ᵥ ((H + t • S) *ᵥ x) = x ⬝ᵥ (H *ᵥ x) + t * (x ⬝ᵥ (S *ᵥ x)) := by
    intro x
    rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
  have hb1 : ∀ x : ι → ℝ, |t * (x ⬝ᵥ (S *ᵥ x))| ≤ C * |t| * (x ⬝ᵥ x) := fun x => by
    rw [abs_mul]
    nlinarith [mul_le_mul_of_nonneg_left (hC x) (abs_nonneg t)]
  rw [abs_le]
  constructor
  · have := eig_le_of_form_le hH hHt hb ha (modeEig_monotone _) (modeEig_monotone _) hbH haH
      (C * |t|) (fun x => by rw [hform]; linarith [(abs_le.1 (hb1 x)).1]) k
    linarith
  · have := eig_le_of_form_le hHt hH ha hb (modeEig_monotone _) (modeEig_monotone _) haH hbH
      (C * |t|) (fun x => by rw [hform]; linarith [(abs_le.1 (hb1 x)).2]) k
    linarith

/-- A polynomial of a matrix acts on an eigenvector by its value at the eigenvalue. -/
theorem aeval_mulVec {H : Matrix ι ι ℝ} {v : ι → ℝ} {μ : ℝ} (h : H *ᵥ v = μ • v) (p : ℝ[X]) :
    (aeval H p) *ᵥ v = p.eval μ • v := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq => rw [map_add, add_mulVec, hp, hq, eval_add, add_smul]
  | monomial n a =>
    have hpow : ∀ n : ℕ, (H ^ n) *ᵥ v = μ ^ n • v := by
      intro n
      induction n with
      | zero => simp
      | succ n ih => rw [pow_succ, ← mulVec_mulVec, h, mulVec_smul, ih, smul_smul, pow_succ, mul_comm]
    rw [aeval_monomial, eval_monomial, ← Algebra.smul_def, smul_mulVec, hpow, smul_smul]

/-- A function of a symmetric matrix acts on an eigenvector by its value at the eigenvalue. -/
theorem cfc_mulVec {H : Matrix ι ι ℝ} (hH : H.IsSymm) (g : ℝ → ℝ) {v : ι → ℝ} {μ : ℝ}
    (h : H *ᵥ v = μ • v) : (cfc g H) *ᵥ v = g μ • v := by
  by_cases hv : v = 0
  · simp [hv]
  have hsa : IsSelfAdjoint H := isHermitian_iff_isSymm.2 hH
  have hfin : (spectrum ℝ H).Finite := Matrix.finite_real_spectrum
  let s : Finset ℝ := insert μ hfin.toFinset
  let p : ℝ[X] := Lagrange.interpolate s id g
  have hp : ∀ x ∈ s, p.eval x = g x := fun x hx =>
    Lagrange.eval_interpolate_at_node (v := id) g (fun _ _ _ _ h => h) hx
  have hcfc : cfc g H = aeval H p := by
    rw [← cfc_polynomial p H hsa]
    refine cfc_congr fun x hx => (hp x ?_).symm
    exact Finset.mem_insert_of_mem (hfin.mem_toFinset.2 hx)
  rw [hcfc, aeval_mulVec h, hp μ (Finset.mem_insert_self _ _)]

/-- There is a polynomial with given values and derivatives at finitely many points. -/
theorem exists_hermite (s : Finset ℝ) (v d : ℝ → ℝ) :
    ∃ p : ℝ[X], ∀ x ∈ s, p.eval x = v x ∧ p.derivative.eval x = d x := by
  induction s using Finset.induction_on with
  | empty => exact ⟨0, by simp⟩
  | insert a s ha ih =>
    obtain ⟨p, hp⟩ := ih
    let q : ℝ[X] := (∏ x ∈ s, (X - C x)) ^ 2
    have hqa : q.eval a ≠ 0 := by
      simp only [q, eval_pow, eval_prod, eval_sub, eval_X, eval_C]
      exact pow_ne_zero 2 (Finset.prod_ne_zero_iff.2 fun x hx =>
        sub_ne_zero.2 fun h => ha (h ▸ hx))
    have hq : ∀ x ∈ s, q.eval x = 0 ∧ q.derivative.eval x = 0 := fun x hx => by
      have h0 : (∏ y ∈ s, (X - C y)).eval x = 0 := by
        rw [eval_prod]; exact Finset.prod_eq_zero hx (by simp)
      constructor
      · simp only [q, eval_pow, h0]; norm_num
      · simp only [q, derivative_pow, eval_mul, eval_pow, h0]; norm_num
    let c : ℝ := (v a - p.eval a) / q.eval a
    let b : ℝ := (d a - p.derivative.eval a - c * q.derivative.eval a) / q.eval a
    refine ⟨p + (C c + C b * (X - C a)) * q, fun x hx => ?_⟩
    rcases Finset.mem_insert.1 hx with rfl | hx
    · constructor
      · simp [c, hqa]
      · simp only [derivative_add, derivative_mul, derivative_C, derivative_sub, derivative_X,
          eval_add, eval_mul, eval_C, eval_sub, eval_X, eval_zero, eval_one, sub_self]
        simp only [b]
        field_simp
        ring
    · obtain ⟨h1, h2⟩ := hq x hx
      constructor
      · simp [h1, (hp x hx).1]
      · simp [h1, h2, (hp x hx).2]

end GlassSpectra
