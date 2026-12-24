/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Elementary
public import GlassSpectra.Calculus
public import GlassSpectra.Paper.NonAffine

/-!
# Lemma 2.1: scale invariance and Grüneisen derivatives
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

theorem sorted_smul {M : ℕ} (x : Fin M → ℝ) {c : ℝ} (hc : 0 < c) :
    sorted (fun k => c * x k) = fun k => c * sorted x k := by
  have hm : Monotone ((fun k => c * x k) ∘ Tuple.sort x) := fun i j hij =>
    mul_le_mul_of_nonneg_left (Tuple.monotone_sort x hij) hc.le
  exact (Tuple.comp_sort_eq_comp_iff_monotone.2 hm).symm

theorem percentile_smul {M : ℕ} (x : Fin M → ℝ) {c : ℝ} (hc : 0 < c) (p : ℝ) :
    percentile (fun k => c * x k) p = c * percentile x p := by
  have h : ∀ j, sortedAt (fun k => c * x k) j = c * sortedAt x j := fun j => by
    unfold sortedAt
    split_ifs
    · rw [sorted_smul x hc]
    · simp
  simp only [percentile, h]
  ring

theorem compression_smul {M : ℕ} (lam : Fin M → ℝ) {c : ℝ} (hc : 0 < c) :
    compression (fun k => c * lam k) = compression lam := by
  simp only [compression, Real.sqrt_mul hc.le]
  rw [percentile_smul _ (Real.sqrt_pos.2 hc), percentile_smul _ (Real.sqrt_pos.2 hc),
    mul_div_mul_left _ _ (Real.sqrt_pos.2 hc).ne']

theorem compliance_smul {M N : ℕ} (lam : Fin M → ℝ) (e : Fin M → Config N) (c : ℝ) (i : Fin N) :
    compliance (fun k => c * lam k) e i = c⁻¹ * compliance lam e i := by
  simp only [compliance, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [div_eq_mul_inv, div_eq_mul_inv, mul_inv]
  ring

theorem normalizedCompliance_smul {M N : ℕ} (lam : Fin M → ℝ) (e : Fin M → Config N) {c : ℝ}
    (hc : 0 < c) (i : Fin N) :
    normalizedCompliance (fun k => c * lam k) e i = normalizedCompliance lam e i := by
  unfold normalizedCompliance
  rw [show compliance (fun k => c * lam k) e = fun i => c⁻¹ * compliance lam e i from
    funext (compliance_smul lam e c), mean_mul_left, mul_div_mul_left _ _ (inv_pos.2 hc).ne']

theorem retained_smul {ι : Type*} [Fintype ι] [DecidableEq ι] (H : Matrix ι ι ℝ)
    (K : Finset (Fin (Fintype.card ι))) {c : ℝ} (hc : 0 < c) :
    retained (c • H) K = fun j => c * retained H K j := funext fun _ => modeEig_smul H hc _

theorem pseudoinverse_smul {ι : Type*} [Fintype ι] [DecidableEq ι] {H : Matrix ι ι ℝ}
    (hH : H.IsSymm) (c : ℝ) : pseudoinverse (c • H) = c⁻¹ • pseudoinverse H := by
  obtain ⟨e, he, heH⟩ := exists_frame (isHermitian_iff_isSymm.2 hH)
  refine ext_frame he fun k => ?_
  have h : (c • H) *ᵥ e k = (c * modeEig H k) • e k := by rw [smul_mulVec, heH, smul_smul]
  rw [pseudoinverse_mulVec (hH.smul c) h, smul_mulVec, pseudoinverse_mulVec hH (heH k), smul_smul,
    mul_inv]

variable {N : ℕ}

theorem nonaffineStiffness_smul {U : CellEnergy N} {r : Config N} (hU : SmoothAt U (r, 1)) (V : ℝ)
    {c : ℝ} (hc : 0 < c) : nonaffineStiffness (c • U) r V = c • nonaffineStiffness U r V := by
  funext α β γ δ
  have h0 := hc.ne'
  simp only [nonaffineStiffness, hessian_smul, forceResponse_smul,
    pseudoinverse_smul (hessian_symm U _ hU), mulVec_smul, smul_mulVec, smul_dotProduct,
    dotProduct_smul, Pi.smul_apply, smul_eq_mul]
  field_simp

/-- If the value is the same for all `α U`, then the derivative in `α` is zero. -/
theorem ScaleInvariant.of_eq {E : Type*} [SMul ℝ E] {obs : E → ℝ} {U : E}
    (h : ∀ α : ℝ, 0 < α → obs (α • U) = obs U) : ScaleInvariant obs U := fun α hα =>
  ⟨h α hα, (hasDerivAt_const α (obs U)).congr_of_eventuallyEq
    ((lt_mem_nhds hα).mono fun a ha => h a ha)⟩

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
  have hret : ∀ α : ℝ, 0 < α → retained (hessian (α • U) r) K =
      fun j => α * retained (hessian U r) K j := fun α hα => by
    rw [hessian_smul, retained_smul _ _ hα]
  have hretpos : ∀ j, 0 < sorted (retained (hessian U r) K) j := fun j =>
    hpos _ (K.orderEmbOfFin_mem rfl _)
  have hrel : ∀ α : ℝ, 0 < α → relaxedStiffness (α • U) r V = α • relaxedStiffness U r V :=
    fun α hα => by
      funext i j k l
      simp only [relaxedStiffness, affineStiffness_smul, nonaffineStiffness_smul hU V hα,
        Pi.smul_apply, smul_eq_mul]
      ring
  refine ⟨fun α hα => ⟨fun k => ?_, affineStiffness_smul _ _ _ _, nonaffineStiffness_smul hU V hα⟩,
    fun Φ hΦ => .of_eq fun α hα => ?_, .of_eq fun α hα => ?_,
    fun W hne => ⟨.of_eq fun α hα => ?_, .of_eq fun α hα => ?_⟩,
    fun _ => .of_eq fun α hα => ?_, fun _ => .of_eq fun α hα => ?_, fun e _ he => ⟨fun α hα j => ?_,
    fun i => .of_eq fun α hα => ?_⟩⟩
  · rw [hessian_smul, modeEig_smul _ hα]
  · simp only [hret α hα, affineStiffness_smul, nonaffineStiffness_smul hU V hα]
    exact hΦ α hα _ _ _
  · simp only [hret α hα]
    exact compression_smul _ hα
  · simp only [hret α hα, trimmedVarLog, sorted_smul _ hα]
    exact varLog_smul hne hα fun k _ => hretpos k
  · simp only [hret α hα, trimmedWidth, sorted_smul _ hα]
    exact widthDW_smul _ hα.ne' _
  · simp only [hrel α hα, bulkModulus, c44, Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum]
    rw [mul_div_assoc, mul_div_mul_left _ _ hα.ne']
  · simp only [nonaffineFraction, affineStiffness_smul, nonaffineStiffness_smul hU V hα, c44,
      Pi.smul_apply, smul_eq_mul]
    exact mul_div_mul_left _ _ hα.ne'
  · simp only [hret α hα]
    rw [hessian_smul, smul_mulVec, he, smul_smul]
  · simp only [hret α hα]
    exact normalizedCompliance_smul _ _ hα i

theorem curvature_smul (U : CellEnergy N) (r : Config N) (e : Config N) (c : ℝ) :
    curvature (c • U) r e = c * curvature U r e := by
  rw [curvature, hessian_smul, smul_mulVec, dotProduct_smul, smul_eq_mul, curvature]

theorem gruneisen_factor (U : ℝ → CellEnergy N) (r : ℝ → Config N)
    (k : Fin (Fintype.card (Coord N))) {V : ℝ} (hV : 0 < V)
    (hpos : ∀ᶠ v in 𝓝 V, 0 < modeEig (hessian (U v) (r v)) k)
    (hd : DifferentiableAt ℝ (fun v => modeEig (hessian (U v) (r v)) k) V) {A : ℝ → ℝ}
    (hA : ∀ᶠ v in 𝓝 V, 0 < A v) (hA' : DifferentiableAt ℝ A V) :
    DifferentiableAt ℝ (fun v => modeEig (hessian (A v • U v) (r v)) k) V ∧
    modeGruneisen (fun v => A v • U v) r k V =
      modeGruneisen U r k V - 1 / 2 * derivLn (fun v => Real.log (A v)) V := by
  have h1 : (fun v => modeEig (hessian (A v • U v) (r v)) k) =ᶠ[𝓝 V]
      fun v => A v * modeEig (hessian (U v) (r v)) k := hA.mono fun v hv => by
    simp only [hessian_smul]
    exact modeEig_smul _ hv k
  have hd1 : DifferentiableAt ℝ (fun v => modeEig (hessian (A v • U v) (r v)) k) V :=
    h1.differentiableAt_iff.2 (hA'.fun_mul hd)
  have h0 := hpos.self_of_nhds
  have hA0 := hA.self_of_nhds
  have h2 : modeEig (hessian (A V • U V) (r V)) k = A V * modeEig (hessian (U V) (r V)) k :=
    h1.self_of_nhds
  refine ⟨hd1, ?_⟩
  rw [modeGruneisen, modeGruneisen, derivLn_eq hV (hd1.log (by rw [h2]; positivity)),
    derivLn_eq hV (hd.log h0.ne'), derivLn_eq hV (hA'.log hA0.ne'),
    deriv.log hd1 (by rw [h2]; positivity), deriv.log hd h0.ne', deriv.log hA' hA0.ne',
    h1.deriv_eq, deriv_fun_mul hA' hd, h2]
  have e1 := h0.ne'
  have e2 := hA0.ne'
  field_simp
  ring

/-- The finite-strain estimator does not change if all values are multiplied by `α > 0`. -/
theorem finiteStrainGruneisen_smul {n : ℕ} {lam lam' : ℝ → Fin n → ℝ} {α : ℝ} (hα : 0 < α)
    (h : ∀ v k, lam' v k = α * lam v k) (lin : Fin n → Bool) (vm v0 vp : ℝ)
    (hlog : ∀ k, lin k = false → 0 < lam vm k ∧ 0 < lam vp k) :
    finiteStrainGruneisen lam' lin vm v0 vp = finiteStrainGruneisen lam lin vm v0 vp := by
  unfold finiteStrainGruneisen
  congr 2
  funext k
  simp only [h]
  cases hk : lin k
  · obtain ⟨h1, h2⟩ := hlog k hk
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [Real.log_mul hα.ne' h1.ne', Real.log_mul hα.ne' h2.ne', add_sub_add_left_eq_sub]
  · simp only [↓reduceIte]
    rw [← mul_sub, mul_assoc, mul_div_mul_left _ _ hα.ne']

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
  refine ⟨fun k V hV _ hpos hd => ⟨.of_eq fun α hα => ?_, fun A hA hA' =>
    gruneisen_factor U r k hV hpos hd hA hA'⟩,
    fun n vm v0 vp lin _ _ _ _ _ mode hmode hlog _ => .of_eq fun α hα => ?_⟩
  · have h := (gruneisen_factor U r k hV hpos hd (A := fun _ => α) (Eventually.of_forall fun _ => hα)
      (differentiableAt_const α)).2
    rw [show α • U = fun v => α • U v from rfl, h, derivLn]
    simp
  · refine finiteStrainGruneisen_smul hα (fun v k => ?_) lin vm v0 vp hlog
    rcases hmode with ⟨e, rfl⟩ | ⟨k', rfl⟩
    · exact curvature_smul (U v) (r v) (e k) α
    · change modeEig (hessian (α • U v) (r v)) (k' k) = _
      rw [hessian_smul, modeEig_smul _ hα]

end GlassSpectra
