/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Elementary

/-!
# Lemma 2.2: widths, the two-point spectrum, the shoving model and Eq. (12)
-/

@[expose] public section

namespace GlassSpectra
open MeasureTheory

/-- **Lemma 2.2, Cauchy–Schwarz.** For a nonempty positive spectrum the width is at least `1`, with
equality if and only if all eigenvalues are equal. -/
theorem lemma_2_2_width {M : ℕ} [NeZero M] (lam : Fin M → ℝ) (hlam : ∀ k, 0 < lam k) :
    1 ≤ widthDW Finset.univ lam ∧
    (widthDW Finset.univ lam = 1 ↔ ∀ j k, lam j = lam k) := by
  have hne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨0, Finset.mem_univ _⟩
  exact ⟨one_le_widthDW hne fun k _ => hlam k,
    (widthDW_eq_one_iff hne fun k _ => hlam k).trans (by simp)⟩

theorem integral_twoPoint (p κ : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) (g : ℝ → ℝ) :
    ∫ x, g x ∂twoPoint p κ = p * g κ + (1 - p) * g 1 := by
  have h : ∀ a c : ℝ, Integrable g (ENNReal.ofReal c • Measure.dirac a) := fun a c =>
    (integrable_dirac (by simp)).smul_measure ENNReal.ofReal_ne_top
  rw [twoPoint, integral_add_measure (h _ _) (h _ _), integral_smul_measure, integral_smul_measure,
    integral_dirac, integral_dirac, ENNReal.toReal_ofReal hp, ENNReal.toReal_ofReal (by linarith)]
  simp

/-- **Lemma 2.2, Eq. (11).** For `0 ≤ p ≤ 1` and `κ ≥ 1` the two-point measure `p δ_κ + (1 - p) δ_1`
is a probability measure, its width `⟨λ⁻¹⟩ ⟨λ⟩` is `1 + p (1 - p) (κ - 1)² / κ`, and its variance of
`ln λ` is `p (1 - p) (ln κ)²`. -/
theorem lemma_2_2_two_point (p κ : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) (hκ : 1 ≤ κ) :
    MeasureTheory.IsProbabilityMeasure (twoPoint p κ) ∧
    (∫ x, x⁻¹ ∂twoPoint p κ) * (∫ x, x ∂twoPoint p κ) = 1 + p * (1 - p) * (κ - 1) ^ 2 / κ ∧
    ProbabilityTheory.variance Real.log (twoPoint p κ) = p * (1 - p) * Real.log κ ^ 2 := by
  have hκ0 : κ ≠ 0 := by positivity
  refine ⟨⟨?_⟩, ?_, ?_⟩
  · simp only [twoPoint, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add hp (by linarith)]
    simp
  · rw [integral_twoPoint p κ hp hp' (fun x => x⁻¹), integral_twoPoint p κ hp hp' (fun x => x)]
    field_simp
    ring
  · rw [ProbabilityTheory.variance_eq_integral Real.measurable_log.aemeasurable,
      integral_twoPoint p κ hp hp' Real.log, integral_twoPoint p κ hp hp']
    simp only [Real.log_one]
    ring

theorem derivLn_eq {f : ℝ → ℝ} {T : ℝ} (hT : 0 < T) (hf : DifferentiableAt ℝ f T) :
    derivLn f T = T * deriv f T := by
  have h : HasDerivAt f (deriv f T) (Real.exp (Real.log T)) := by
    rw [Real.exp_log hT]; exact hf.hasDerivAt
  have := (h.comp _ (Real.hasDerivAt_exp (Real.log T))).deriv
  rw [derivLn, show (fun s => f (Real.exp s)) = f ∘ Real.exp from rfl, this, Real.exp_log hT, mul_comm]

theorem slope_eq {X : ℝ → ℝ} {T : ℝ} (hT : 0 < T) (hX : DifferentiableAt ℝ X T) (h0 : X T ≠ 0) :
    slope X T = -(T * (deriv X T / X T)) := by
  rw [slope, derivLn_eq hT (hX.log h0), deriv.log hX h0]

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
  have hlog : ∀ T, Real.logb 10 (shovingTime τ₀ kB Ginf Vc T) =
      (Real.log τ₀ + Ginf T * Vc T / (kB * T)) / Real.log 10 := fun T => by
    rw [shovingTime, Real.logb, Real.log_mul hτ.ne' (Real.exp_pos _).ne', Real.log_exp]
  have h10 : Real.log 10 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  have hy : HasDerivAt (fun y : ℝ => Tg / y) (-Tg) 1 := by
    simpa [div_eq_mul_inv] using (hasDerivAt_inv (one_ne_zero (α := ℝ))).const_mul Tg
  have hg : HasDerivAt (fun T => (Real.log τ₀ + Ginf T * Vc T / (kB * T)) / Real.log 10)
      ((((deriv Ginf Tg * Vc Tg + Ginf Tg * deriv Vc Tg) * (kB * Tg) -
        Ginf Tg * Vc Tg * (kB * 1)) / (kB * Tg) ^ 2) / Real.log 10) (Tg / 1) := by
    rw [div_one]
    exact (((hG'.hasDerivAt.mul hVc'.hasDerivAt).div ((hasDerivAt_id Tg).const_mul kB)
      (mul_pos hkB hTg).ne').const_add _).div_const _
  have h := hg.comp 1 hy
  have hfun : (fun y => Real.logb 10 (shovingTime τ₀ kB Ginf Vc (Tg / y))) =
      (fun T => (Real.log τ₀ + Ginf T * Vc T / (kB * T)) / Real.log 10) ∘ fun y => Tg / y := by
    funext y; exact hlog _
  refine ⟨hfun ▸ h.differentiableAt, ?_⟩
  rw [fragility, hfun, h.deriv, slope_eq hTg hG' hG.ne', deriv.log hVc' hVc.ne', shovingTime,
    mul_div_cancel_left₀ _ hτ.ne', Real.logb, Real.log_exp]
  field_simp
  ring

/-- **Lemma 2.2, Eq. (12).** Let `G_aff` and `G_NA` be differentiable at `T > 0`, with `G_aff > 0`
and `f_NA = G_NA / G_aff` in `[0, 1)`. Then `G_rel = G_aff - G_NA` is positive, and `β_{G_rel}` is
`β_{G_aff} + (1 - f_NA)⁻¹ (f_NA β_{G_aff} + G_aff⁻¹ dG_NA / d ln T)`. -/
theorem lemma_2_2_born_huang (Gaff Gna : ℝ → ℝ) (T : ℝ) (hT : 0 < T) (hGaff : DifferentiableAt ℝ Gaff T)
    (hGna : DifferentiableAt ℝ Gna T) (hpos : 0 < Gaff T)
    (hf : Gna T / Gaff T ∈ Set.Ico (0 : ℝ) 1) :
    0 < Gaff T - Gna T ∧
    slope (fun T => Gaff T - Gna T) T = slope Gaff T + 1 / (1 - Gna T / Gaff T) *
      (Gna T / Gaff T * slope Gaff T + 1 / Gaff T * derivLn Gna T) := by
  have h1 : 0 < Gaff T - Gna T := sub_pos.2 ((div_lt_one hpos).1 hf.2)
  refine ⟨h1, ?_⟩
  have h2 : 1 - Gna T / Gaff T ≠ 0 := (sub_pos.2 hf.2).ne'
  rw [slope_eq (X := fun T => Gaff T - Gna T) hT (hGaff.sub hGna) h1.ne',
    slope_eq hT hGaff hpos.ne', derivLn_eq hT hGna,
    deriv_fun_sub hGaff hGna]
  have h3 : 1 - Gna T / Gaff T = (Gaff T - Gna T) / Gaff T := by field_simp
  rw [h3]
  have h4 := h1.ne'
  field_simp
  ring

end GlassSpectra
