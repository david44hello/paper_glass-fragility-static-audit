/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Defs

/-!
# Means, variances and widths over finite sets of modes
-/

@[expose] public section

namespace GlassSpectra

variable {ι : Type*}

theorem card_pos_real {K : Finset ι} (hK : K.Nonempty) : (0 : ℝ) < K.card :=
  Nat.cast_pos.mpr hK.card_pos

theorem mean_const {K : Finset ι} (hK : K.Nonempty) (c : ℝ) : mean K (fun _ => c) = c := by
  have := (card_pos_real hK).ne'
  simp [mean, this]

theorem mean_add (K : Finset ι) (f g : ι → ℝ) :
    mean K (fun k => f k + g k) = mean K f + mean K g := by
  simp [mean, Finset.sum_add_distrib, add_div]

theorem mean_sub (K : Finset ι) (f g : ι → ℝ) :
    mean K (fun k => f k - g k) = mean K f - mean K g := by
  simp [mean, Finset.sum_sub_distrib, sub_div]

theorem mean_mul_left (K : Finset ι) (c : ℝ) (f : ι → ℝ) :
    mean K (fun k => c * f k) = c * mean K f := by
  simp [mean, ← Finset.mul_sum, mul_div_assoc]

theorem mean_congr {K : Finset ι} {f g : ι → ℝ} (h : ∀ k ∈ K, f k = g k) : mean K f = mean K g := by
  simp only [mean, Finset.sum_congr rfl h]

theorem mean_le_mean {K : Finset ι} {f g : ι → ℝ} (h : ∀ k ∈ K, f k ≤ g k) : mean K f ≤ mean K g :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum h) (Nat.cast_nonneg _)

theorem mean_nonneg {K : Finset ι} {f : ι → ℝ} (h : ∀ k ∈ K, 0 ≤ f k) : 0 ≤ mean K f :=
  div_nonneg (Finset.sum_nonneg h) (Nat.cast_nonneg _)

theorem variance_congr {K : Finset ι} {f g : ι → ℝ} (h : ∀ k ∈ K, f k = g k) :
    variance K f = variance K g := by
  unfold variance
  rw [mean_congr h]
  exact mean_congr fun k hk => by rw [h k hk]

theorem widthDW_congr {K : Finset ι} {f g : ι → ℝ} (h : ∀ k ∈ K, f k = g k) :
    widthDW K f = widthDW K g := by
  unfold widthDW
  rw [mean_congr h, mean_congr fun k hk => by rw [h k hk]]

theorem varLog_congr {K : Finset ι} {f g : ι → ℝ} (h : ∀ k ∈ K, f k = g k) :
    varLog K f = varLog K g := variance_congr fun k hk => by rw [h k hk]

/-- The variance around the mean is smaller than the mean square around any other point. -/
theorem variance_add_sq {K : Finset ι} (hK : K.Nonempty) (f : ι → ℝ) (c : ℝ) :
    variance K f + (mean K f - c) ^ 2 = mean K fun k => (f k - c) ^ 2 := by
  have h : mean K (fun k => (f k - c) ^ 2) = mean K (fun k => (f k - mean K f) ^ 2 +
      (2 * (mean K f - c) * (f k - mean K f) + (mean K f - c) ^ 2)) :=
    mean_congr fun k _ => by ring
  rw [h, mean_add, mean_add, mean_mul_left, mean_sub, mean_const hK, mean_const hK, sub_self]
  simp [variance]

/-- Adding a constant does not change the variance. -/
theorem variance_add_const {K : Finset ι} (hK : K.Nonempty) (f : ι → ℝ) (c : ℝ) :
    variance K (fun k => c + f k) = variance K f := by
  unfold variance
  rw [mean_add, mean_const hK]
  exact mean_congr fun k _ => by ring

theorem widthDW_smul (K : Finset ι) {c : ℝ} (hc : c ≠ 0) (lam : ι → ℝ) :
    widthDW K (fun k => c * lam k) = widthDW K lam := by
  unfold widthDW
  simp only [mul_inv, mean_mul_left]
  field_simp

theorem varLog_smul {K : Finset ι} (hK : K.Nonempty) {c : ℝ} (hc : 0 < c) {lam : ι → ℝ}
    (h : ∀ k ∈ K, 0 < lam k) : varLog K (fun k => c * lam k) = varLog K lam := by
  unfold varLog
  rw [variance_congr (g := fun k => Real.log c + Real.log (lam k)) fun k hk =>
    Real.log_mul hc.ne' (h k hk).ne', variance_add_const hK]

/-- Kantorovich's inequality. -/
theorem widthDW_le {K : Finset ι} (hK : K.Nonempty) {lam : ι → ℝ} {a b : ℝ} (ha : 0 < a)
    (h : ∀ k ∈ K, lam k ∈ Set.Icc a b) : widthDW K lam ≤ (b + a) ^ 2 / (4 * b * a) := by
  obtain ⟨k₀, hk₀⟩ := hK
  have hb : 0 < b := ha.trans_le ((h k₀ hk₀).1.trans (h k₀ hk₀).2)
  have hK : K.Nonempty := ⟨k₀, hk₀⟩
  have h1 : mean K (fun k => lam k + a * b * (lam k)⁻¹) ≤ mean K (fun _ => b + a) := by
    refine mean_le_mean fun k hk => ?_
    obtain ⟨hl, hr⟩ := h k hk
    have hp : 0 < lam k := ha.trans_le hl
    rw [← sub_nonneg]
    have : b + a - (lam k + a * b * (lam k)⁻¹) = (b - lam k) * (lam k - a) * (lam k)⁻¹ := by
      field_simp; ring
    rw [this]
    exact mul_nonneg (mul_nonneg (sub_nonneg.2 hr) (sub_nonneg.2 hl)) (inv_nonneg.2 hp.le)
  rw [mean_add, mean_mul_left, mean_const hK] at h1
  unfold widthDW
  rw [le_div_iff₀ (by positivity)]
  have hx : 0 ≤ mean K lam := mean_nonneg fun k hk => ha.le.trans (h k hk).1
  have hy : 0 ≤ mean K (fun k => (lam k)⁻¹) :=
    mean_nonneg fun k hk => inv_nonneg.2 (ha.le.trans (h k hk).1)
  have h2 : 0 ≤ mean K lam + a * b * mean K (fun k => (lam k)⁻¹) := by positivity
  nlinarith [sq_nonneg (mean K lam - a * b * mean K (fun k => (lam k)⁻¹)), mul_self_le_mul_self h2 h1]

theorem kantorovich_le_ratio {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    (b + a) ^ 2 / (4 * b * a) ≤ b / a := by
  have hb : 0 < b := ha.trans_le hab
  rw [div_le_div_iff₀ (by positivity) ha]
  have : b * (4 * b * a) - (b + a) ^ 2 * a = a * ((b - a) * (3 * b + a)) := by ring
  nlinarith [mul_nonneg ha.le (mul_nonneg (sub_nonneg.2 hab) (by positivity : 0 ≤ 3 * b + a))]

/-- Popoviciu's inequality. -/
theorem variance_le {K : Finset ι} (hK : K.Nonempty) {f : ι → ℝ} {a b : ℝ}
    (h : ∀ k ∈ K, f k ∈ Set.Icc a b) : variance K f ≤ 1 / 4 * (b - a) ^ 2 := by
  have h1 := variance_add_sq hK f ((a + b) / 2)
  have h2 : mean K (fun k => (f k - (a + b) / 2) ^ 2) ≤ mean K (fun _ => 1 / 4 * (b - a) ^ 2) :=
    mean_le_mean fun k hk => by
      obtain ⟨hl, hr⟩ := h k hk
      nlinarith [mul_nonneg (sub_nonneg.2 hl) (sub_nonneg.2 hr)]
  rw [mean_const hK] at h2
  nlinarith [sq_nonneg (mean K f - (a + b) / 2)]

theorem varLog_le {K : Finset ι} (hK : K.Nonempty) {lam : ι → ℝ} {a b : ℝ} (ha : 0 < a)
    (h : ∀ k ∈ K, lam k ∈ Set.Icc a b) : varLog K lam ≤ 1 / 4 * Real.log (b / a) ^ 2 := by
  obtain ⟨k₀, hk₀⟩ := hK
  have hb : 0 < b := ha.trans_le ((h k₀ hk₀).1.trans (h k₀ hk₀).2)
  rw [Real.log_div hb.ne' ha.ne']
  exact variance_le ⟨k₀, hk₀⟩ fun k hk =>
    ⟨Real.log_le_log ha (h k hk).1, Real.log_le_log (ha.trans_le (h k hk).1) (h k hk).2⟩

/-- The width of a positive spectrum is `1` plus a weighted sum of squares. -/
theorem widthDW_eq {K : Finset ι} (hK : K.Nonempty) {lam : ι → ℝ} (h : ∀ k ∈ K, 0 < lam k) :
    mean K lam * (widthDW K lam - 1) = mean K fun k => (lam k)⁻¹ * (lam k - mean K lam) ^ 2 := by
  have h1 : mean K (fun k => (lam k)⁻¹ * (lam k - mean K lam) ^ 2) =
      mean K (fun k => (lam k - 2 * mean K lam) + mean K lam ^ 2 * (lam k)⁻¹) :=
    mean_congr fun k hk => by have := (h k hk).ne'; field_simp; ring
  rw [h1, mean_add, mean_sub, mean_const hK, mean_mul_left]
  unfold widthDW
  ring

theorem mean_pos {K : Finset ι} (hK : K.Nonempty) {f : ι → ℝ} (h : ∀ k ∈ K, 0 < f k) :
    0 < mean K f := div_pos (Finset.sum_pos h hK) (card_pos_real hK)

theorem one_le_widthDW {K : Finset ι} (hK : K.Nonempty) {lam : ι → ℝ} (h : ∀ k ∈ K, 0 < lam k) :
    1 ≤ widthDW K lam := by
  have h1 := widthDW_eq hK h
  have h2 : 0 ≤ mean K fun k => (lam k)⁻¹ * (lam k - mean K lam) ^ 2 :=
    mean_nonneg fun k hk => mul_nonneg (inv_nonneg.2 (h k hk).le) (sq_nonneg _)
  rw [← h1] at h2
  linarith [nonneg_of_mul_nonneg_right h2 (mean_pos hK h)]

theorem widthDW_eq_one_iff {K : Finset ι} (hK : K.Nonempty) {lam : ι → ℝ} (h : ∀ k ∈ K, 0 < lam k) :
    widthDW K lam = 1 ↔ ∀ j ∈ K, ∀ k ∈ K, lam j = lam k := by
  constructor
  · intro h1
    have h2 := widthDW_eq hK h
    rw [h1, sub_self, mul_zero, mean, eq_comm, div_eq_zero_iff,
      or_iff_left (card_pos_real hK).ne', Finset.sum_eq_zero_iff_of_nonneg fun k hk =>
        mul_nonneg (inv_nonneg.2 (h k hk).le) (sq_nonneg _)] at h2
    have h3 : ∀ k ∈ K, lam k = mean K lam := fun k hk => by
      have := (mul_eq_zero.1 (h2 k hk)).resolve_left (inv_ne_zero (h k hk).ne')
      exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)
    exact fun j hj k hk => (h3 j hj).trans (h3 k hk).symm
  · intro h1
    obtain ⟨k₀, hk₀⟩ := hK
    have hK : K.Nonempty := ⟨k₀, hk₀⟩
    rw [widthDW_congr (g := fun _ => lam k₀) fun k hk => h1 k hk k₀ hk₀, widthDW, mean_const hK,
      mean_const hK, inv_mul_cancel₀ (h k₀ hk₀).ne']

end GlassSpectra
