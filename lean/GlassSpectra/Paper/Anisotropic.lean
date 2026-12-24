/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Elementary
public import GlassSpectra.Spectral

/-!
# Lemma 2.1, Eq. (10): the first-order response of the spectral width

Sums over a set of modes that does not cut a degenerate level are differentiable along a line of
symmetric matrices. A Hermite polynomial replaces the sum by the trace of a polynomial of the
matrix, up to an error of second order.
-/

@[expose] public section

open Matrix Polynomial Filter Topology Asymptotics

namespace GlassSpectra

section Lines
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The derivative of a power along a line, inside a trace with a matrix that commutes with `H`. -/
theorem exists_deriv_pow (H S : Matrix ι ι ℝ) (n : ℕ) :
    ∃ D : Matrix ι ι ℝ, (∀ i j, HasDerivAt (fun t : ℝ => ((H + t • S) ^ n) i j) (D i j) 0) ∧
      ∀ B : Matrix ι ι ℝ, Commute H B →
        (D * B).trace = n * (H ^ (n - 1) * S * B).trace := by
  induction n with
  | zero => exact ⟨0, fun i j => by simpa using hasDerivAt_const (0 : ℝ) _, by simp⟩
  | succ n ih =>
    obtain ⟨D, hD, hB⟩ := ih
    refine ⟨D * H + H ^ n * S, fun i j => ?_, fun B hcomm => ?_⟩
    · have hline : ∀ l, HasDerivAt (fun t : ℝ => (H + t • S) l j) (S l j) 0 := fun l => by
        have h := ((hasDerivAt_id (0 : ℝ)).mul_const (S l j)).const_add (H l j)
        simpa using h
      have h := HasDerivAt.fun_sum (u := Finset.univ) fun l _ => (hD i l).fun_mul (hline l)
      simpa [pow_succ, Matrix.mul_apply, Finset.sum_add_distrib] using h
    · rw [add_mul, trace_add, Matrix.mul_assoc D, hB (H * B) ((Commute.refl H).mul_right hcomm)]
      rcases n with _ | n
      · simp
      · have h1 : (H ^ n * S * (H * B)).trace = (H ^ (n + 1) * S * B).trace := by
          rw [hcomm.eq, ← Matrix.mul_assoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc,
            ← Matrix.mul_assoc, ← pow_succ']
        simp only [Nat.add_sub_cancel]
        rw [h1]
        push_cast
        ring

/-- The derivative of the trace of a polynomial along a line of matrices. -/
theorem hasDerivAt_trace_aeval (H S : Matrix ι ι ℝ) (p : ℝ[X]) :
    HasDerivAt (fun t : ℝ => (aeval (H + t • S) p).trace) ((aeval H p.derivative * S).trace) 0 := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq =>
    simpa [add_mul, trace_add] using hp.fun_add hq
  | monomial n a =>
    obtain ⟨D, hD, hB⟩ := exists_deriv_pow H S n
    have hT : HasDerivAt (fun t : ℝ => ((H + t • S) ^ n).trace) D.trace 0 :=
      HasDerivAt.fun_sum fun i _ => hD i i
    have h2 : D.trace = n * (H ^ (n - 1) * S).trace := by
      simpa using hB 1 (Commute.one_right H)
    have h3 := hT.const_mul a
    rw [h2] at h3
    simp only [derivative_monomial, aeval_monomial, ← Algebra.smul_def, trace_smul, smul_eq_mul,
      smul_mul_assoc]
    refine h3.congr_deriv ?_
    ring

/-- The trace of a polynomial of a symmetric matrix is the sum over its ordered eigenvalues. -/
theorem trace_aeval_eq {H : Matrix ι ι ℝ} (hH : H.IsSymm) (p : ℝ[X]) :
    (aeval H p).trace = ∑ k, p.eval (modeEig H k) := by
  obtain ⟨e, he, heH⟩ := exists_frame (isHermitian_iff_isSymm.2 hH)
  rw [he.trace]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [aeval_mulVec (heH k), dotProduct_smul, he k k]
  simp

/-- A function with value and derivative zero at an ordered eigenvalue has derivative zero along a
line of symmetric matrices, although the eigenvalue itself need not be differentiable. -/
theorem hasDerivAt_eig_zero {H S : Matrix ι ι ℝ} (hH : H.IsSymm) (hS : S.IsSymm)
    (k : Fin (Fintype.card ι)) {g : ℝ → ℝ} (h0 : g (modeEig H k) = 0)
    (h1 : HasDerivAt g 0 (modeEig H k)) :
    HasDerivAt (fun t : ℝ => g (modeEig (H + t • S) k)) 0 0 := by
  obtain ⟨C, -, hC⟩ := exists_modeEig_lipschitz hH hS
  have hbig : (fun t : ℝ => modeEig (H + t • S) k - modeEig H k) =O[𝓝 0] fun t : ℝ => t :=
    IsBigO.of_bound C (Eventually.of_forall fun t => by simpa using hC t k)
  have hlim : Tendsto (fun t : ℝ => modeEig (H + t • S) k) (𝓝 0) (𝓝 (modeEig H k)) := by
    have := hbig.trans_tendsto tendsto_id
    simpa using this.add_const (modeEig H k)
  rw [hasDerivAt_iff_isLittleO] at h1 ⊢
  simp only [h0, sub_zero, smul_zero, zero_smul, add_zero] at h1 ⊢
  exact (h1.comp_tendsto hlim).trans_isBigO hbig

/-- The derivative of `∑_{k ∈ K} g(λ_k)` along a line of symmetric matrices. -/
theorem hasDerivAt_sum_eig {H S : Matrix ι ι ℝ} (hH : H.IsSymm) (hS : S.IsSymm)
    (K : Finset (Fin (Fintype.card ι))) (hcut : ∀ j ∈ K, ∀ k ∉ K, modeEig H j ≠ modeEig H k)
    {e : Fin (Fintype.card ι) → ι → ℝ} (he : IsFrame e) (heH : ∀ k, H *ᵥ e k = modeEig H k • e k)
    (g g' : ℝ → ℝ) (hg : ∀ k ∈ K, HasDerivAt g (g' (modeEig H k)) (modeEig H k)) :
    HasDerivAt (fun t : ℝ => ∑ k ∈ K, g (modeEig (H + t • S) k))
      (∑ k ∈ K, g' (modeEig H k) * (e k ⬝ᵥ (S *ᵥ e k))) 0 := by
  classical
  let T : Finset ℝ := K.image (modeEig H)
  have hT : ∀ k, modeEig H k ∈ T ↔ k ∈ K := fun k => by
    constructor
    · intro h
      obtain ⟨j, hj, hjk⟩ := Finset.mem_image.1 h
      by_contra hk
      exact hcut j hj k hk hjk
    · exact fun h => Finset.mem_image_of_mem _ h
  obtain ⟨p, hp⟩ := exists_hermite (Finset.univ.image (modeEig H))
    (fun x => if x ∈ T then g x else 0) (fun x => if x ∈ T then g' x else 0)
  have hpv : ∀ k, p.eval (modeEig H k) = if k ∈ K then g (modeEig H k) else 0 := fun k => by
    simpa [hT] using (hp _ (Finset.mem_image_of_mem _ (Finset.mem_univ k))).1
  have hpd : ∀ k, p.derivative.eval (modeEig H k) = if k ∈ K then g' (modeEig H k) else 0 :=
    fun k => by simpa [hT] using (hp _ (Finset.mem_image_of_mem _ (Finset.mem_univ k))).2
  let G : Fin (Fintype.card ι) → ℝ → ℝ := fun k x => (if k ∈ K then g x else 0) - p.eval x
  have hG : ∀ k, HasDerivAt (fun t : ℝ => G k (modeEig (H + t • S) k)) 0 0 := by
    intro k
    refine hasDerivAt_eig_zero hH hS k (by simp only [G, hpv, sub_self]) ?_
    by_cases hk : k ∈ K
    · simpa [G, hk, hpd] using (hg k hk).fun_sub (p.hasDerivAt (modeEig H k))
    · simpa [G, hk, hpd] using (p.hasDerivAt (modeEig H k)).fun_neg
  have hsum : ∀ t : ℝ, ∑ k ∈ K, g (modeEig (H + t • S) k) =
      (aeval (H + t • S) p).trace + ∑ k, G k (modeEig (H + t • S) k) := by
    intro t
    rw [trace_aeval_eq (hH.add (hS.smul t)), ← Finset.sum_add_distrib]
    simp [G, Finset.sum_ite_mem]
  have h := (hasDerivAt_trace_aeval H S p).fun_add (HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hG k)
  refine (h.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall hsum)
  rw [Finset.sum_const_zero, add_zero, Matrix.trace_mul_comm, he.trace]
  simp only [← mulVec_mulVec, aeval_mulVec (heH _), mulVec_smul, dotProduct_smul, smul_eq_mul, hpd,
    ite_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter]

end Lines

theorem weightedMean_mem {κ : Type*} {K : Finset κ} (hK : K.Nonempty) {w f : κ → ℝ}
    (hw : ∀ k ∈ K, 0 < w k) (hf : ∀ k ∈ K, f k ∈ Set.Icc (0 : ℝ) 1) :
    weightedMean K w f ∈ Set.Icc (0 : ℝ) 1 := by
  have h0 : 0 < ∑ k ∈ K, w k := Finset.sum_pos hw hK
  constructor
  · exact div_nonneg (Finset.sum_nonneg fun k hk => mul_nonneg (hw k hk).le (hf k hk).1) h0.le
  · rw [weightedMean, div_le_one h0]
    exact Finset.sum_le_sum fun k hk => mul_le_of_le_one_right (hw k hk).le (hf k hk).2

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
  set lam := modeEig (Hstr + Hsoft) with hlam
  have hS : Hstr.IsSymm := isHermitian_iff_isSymm.1 hstr.isHermitian
  have hH : (Hstr + Hsoft).IsSymm := hS.add (isHermitian_iff_isSymm.1 hsoft.isHermitian)
  have hform : ∀ k ∈ K, e k ⬝ᵥ (Hstr *ᵥ e k) = lam k * f k := fun k hk => by
    rw [hf k hk, mul_div_cancel₀ _ (hpos k hk).ne']
  have hf01 : ∀ k ∈ K, f k ∈ Set.Icc (0 : ℝ) 1 := fun k hk => by
    have h1 : 0 ≤ e k ⬝ᵥ (Hstr *ᵥ e k) := by simpa using hstr.dotProduct_mulVec_nonneg (e k)
    have h2 : 0 ≤ e k ⬝ᵥ (Hsoft *ᵥ e k) := by simpa using hsoft.dotProduct_mulVec_nonneg (e k)
    have h3 : e k ⬝ᵥ (Hstr *ᵥ e k) + e k ⬝ᵥ (Hsoft *ᵥ e k) = lam k := by
      rw [← dotProduct_add, ← add_mulVec, heig, dotProduct_smul, he k k]
      simp
    rw [hf k hk]
    exact ⟨div_nonneg h1 (hpos k hk).le, (div_le_one (hpos k hk)).2 (by linarith)⟩
  have hinv : ∀ k ∈ K, 0 < (lam k)⁻¹ := fun k hk => inv_pos.2 (hpos k hk)
  have hE1 := weightedMean_mem hK hpos hf01
  have hE2 := weightedMean_mem hK hinv hf01
  refine ⟨fun αstr => ?_, ?_, hf01, ⟨by linarith [hE1.1, hE2.2], by linarith [hE1.2, hE2.1]⟩⟩
  · rw [anisotropic, smul_add, smul_smul]
    congr 2
    field_simp
    ring
  · have hline : ∀ η : ℝ, widthDW K (modeEig (anisotropic Hstr Hsoft αsoft η)) =
        widthDW K (modeEig (Hstr + Hsoft + η • Hstr)) := fun η => by
      have h1 : anisotropic Hstr Hsoft αsoft η = αsoft • (Hstr + Hsoft + η • Hstr) := by
        rw [anisotropic, add_smul, one_smul]
        congr 1
        abel
      rw [h1, ← widthDW_smul K hα.ne' (modeEig (Hstr + Hsoft + η • Hstr))]
      exact widthDW_congr fun k _ => modeEig_smul _ hα k
    simp only [hline]
    have hd1 := hasDerivAt_sum_eig hH hS K hcut he heig (fun x => x) (fun _ => 1)
      fun k _ => hasDerivAt_id _
    have hd2 := hasDerivAt_sum_eig hH hS K hcut he heig (fun x => x⁻¹) (fun x => -(x ^ 2)⁻¹)
      fun k hk => hasDerivAt_inv (hpos k hk).ne'
    have hs1 : 0 < ∑ k ∈ K, lam k := Finset.sum_pos hpos hK
    have hs2 : 0 < ∑ k ∈ K, (lam k)⁻¹ := Finset.sum_pos hinv hK
    have hc := card_pos_real hK
    have hd := ((hd2.div_const (K.card : ℝ)).fun_mul (hd1.div_const (K.card : ℝ))).log
      (by simp only [zero_smul, add_zero]; positivity)
    refine hd.congr_deriv ?_
    simp only [zero_smul, add_zero, ← hlam]
    have e1 : ∑ k ∈ K, 1 * (e k ⬝ᵥ (Hstr *ᵥ e k)) = ∑ k ∈ K, lam k * f k :=
      Finset.sum_congr rfl fun k hk => by rw [one_mul, hform k hk]
    have e2 : ∑ k ∈ K, -(lam k ^ 2)⁻¹ * (e k ⬝ᵥ (Hstr *ᵥ e k)) = -∑ k ∈ K, (lam k)⁻¹ * f k := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [hform k hk]
      have := (hpos k hk).ne'
      field_simp
    rw [e1, e2, weightedMean, weightedMean]
    generalize ∑ k ∈ K, lam k = A at hs1 ⊢
    generalize ∑ k ∈ K, (lam k)⁻¹ = B at hs2 ⊢
    generalize ∑ k ∈ K, lam k * f k = A'
    generalize ∑ k ∈ K, (lam k)⁻¹ * f k = B'
    field_simp
    ring

end GlassSpectra
