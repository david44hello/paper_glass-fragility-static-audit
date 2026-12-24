/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Elementary

/-!
# Lemma 2.1 (i) and (ii): a vanishing soft mode, and trimming
-/

@[expose] public section

open Filter Topology Asymptotics

namespace GlassSpectra

theorem sum_split {M : ℕ} [NeZero M] (f : Fin M → ℝ) :
    ∑ k, f k = f 0 + ∑ k ∈ Finset.univ.erase 0, f k :=
  (Finset.add_sum_erase _ _ (Finset.mem_univ _)).symm

theorem card_erase {M : ℕ} [NeZero M] : ((Finset.univ.erase (0 : Fin M)).card : ℝ) = M - 1 := by
  rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin,
    Nat.cast_sub (NeZero.one_le), Nat.cast_one]

/-- The variance in terms of the mean square. -/
theorem variance_eq {ι : Type*} {K : Finset ι} (hK : K.Nonempty) (f : ι → ℝ) :
    variance K f = mean K (fun k => f k ^ 2) - mean K f ^ 2 := by
  have := variance_add_sq hK f 0
  simp only [sub_zero] at this
  linarith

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
  have hM2 : (2 : ℝ) ≤ M := by exact_mod_cast hM
  have hM0 : (0 : ℝ) < M := by linarith
  have hb : 0 < b := ha.trans_le _hab
  have hne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨0, Finset.mem_univ _⟩
  have hcard : ((Finset.univ : Finset (Fin M)).card : ℝ) = M := by simp
  have hpos : ∀ᶠ ε : ℝ in 𝓝[>] 0, 0 < ε := eventually_mem_nhdsWithin
  have hlt : ∀ c : ℝ, 0 < c → ∀ᶠ ε : ℝ in 𝓝[>] 0, ε < c := fun c hc =>
    mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hc)
  -- bounds of sums over the other modes
  have hub : ∀ (g : Fin M → ℝ) (c : ℝ), (∀ k, k ≠ 0 → g k ≤ c) →
      ∑ k ∈ Finset.univ.erase 0, g k ≤ (M - 1) * c := fun g c h => by
    have := Finset.sum_le_card_nsmul (Finset.univ.erase (0 : Fin M)) g c fun k hk =>
      h k (Finset.ne_of_mem_erase hk)
    rwa [nsmul_eq_mul, card_erase] at this
  have hlb : ∀ (g : Fin M → ℝ) (c : ℝ), (∀ k, k ≠ 0 → c ≤ g k) →
      (M - 1) * c ≤ ∑ k ∈ Finset.univ.erase 0, g k := fun g c h => by
    have := Finset.card_nsmul_le_sum (Finset.univ.erase (0 : Fin M)) g c fun k hk =>
      h k (Finset.ne_of_mem_erase hk)
    rwa [nsmul_eq_mul, card_erase] at this
  -- the refined asymptotics of the variance
  set B : ℝ := |Real.log a| + |Real.log b| with hB
  have hB0 : 0 ≤ B := by positivity
  have hlog : ∀ ε, 0 < ε → ∀ k, k ≠ 0 → |Real.log (lam ε k)| ≤ B := fun ε hε k hk => by
    obtain ⟨hl, hr⟩ := h1 ε hε k hk
    have e1 := Real.log_le_log ha hl
    have e2 := Real.log_le_log (ha.trans_le hl) hr
    rw [abs_le]
    constructor
    · linarith [neg_abs_le (Real.log a), abs_nonneg (Real.log b)]
    · linarith [le_abs_self (Real.log b), abs_nonneg (Real.log a)]
  have hvar : ∀ ε, 0 < ε → varLog Finset.univ (lam ε) - ((M : ℝ) - 1) / (M : ℝ) ^ 2 *
      Real.log ε ^ 2 = (∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k) ^ 2) / M -
        (2 * Real.log ε * ∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k)) / M ^ 2 -
        (∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k)) ^ 2 / M ^ 2 := fun ε hε => by
    rw [varLog, variance_eq hne, mean, mean, sum_split, sum_split (fun k => Real.log (lam ε k)),
      h0 ε hε, hcard]
    field_simp
    ring
  have hrest : ∀ ε, 0 < ε → |∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k)| ≤ M * B := fun ε hε => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    have := hub (fun k => |Real.log (lam ε k)|) B (hlog ε hε)
    nlinarith
  have hrest2 : ∀ ε, 0 < ε → |∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k) ^ 2| ≤ M * B ^ 2 :=
    fun ε hε => by
      rw [abs_of_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      have := hub (fun k => Real.log (lam ε k) ^ 2) (B ^ 2) fun k hk => by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hlog ε hε k hk) 2
      nlinarith [sq_nonneg B]
  have hO : (fun ε => varLog Finset.univ (lam ε) - ((M : ℝ) - 1) / (M : ℝ) ^ 2 * Real.log ε ^ 2)
      =O[𝓝[>] 0] (fun ε => |Real.log ε|) := by
    refine IsBigO.of_bound (2 * B ^ 2 + 2 * B) ?_
    filter_upwards [hpos, hlt (Real.exp (-1)) (Real.exp_pos _)] with ε hε hε1
    have hL : 1 ≤ |Real.log ε| := by
      have : Real.log ε < -1 := by simpa using Real.log_lt_log hε hε1
      rw [abs_of_neg (by linarith)]
      linarith
    rw [hvar ε hε, Real.norm_eq_abs, Real.norm_eq_abs, abs_abs]
    set S := ∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k)
    set Q := ∑ k ∈ Finset.univ.erase 0, Real.log (lam ε k) ^ 2
    have hS := hrest ε hε
    have hQ := hrest2 ε hε
    have t1 : |Q / M| ≤ B ^ 2 := by
      rw [abs_div, abs_of_pos hM0, div_le_iff₀ hM0]
      linarith
    have t2 : |2 * Real.log ε * S / M ^ 2| ≤ 2 * B * |Real.log ε| := by
      rw [abs_div, abs_of_pos (pow_pos hM0 2), div_le_iff₀ (pow_pos hM0 2), abs_mul, abs_mul,
        abs_two]
      have : |Real.log ε| * |S| ≤ |Real.log ε| * (M * B) :=
        mul_le_mul_of_nonneg_left hS (abs_nonneg _)
      have h3 : |Real.log ε| * (M * B) ≤ |Real.log ε| * (M ^ 2 * B) := by
        apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
        apply mul_le_mul_of_nonneg_right _ hB0
        nlinarith
      nlinarith
    have t3 : |S ^ 2 / M ^ 2| ≤ B ^ 2 := by
      rw [abs_div, abs_of_pos (pow_pos hM0 2), div_le_iff₀ (pow_pos hM0 2), abs_pow]
      calc |S| ^ 2 ≤ (M * B) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hS 2
        _ = B ^ 2 * M ^ 2 := by ring
    calc |Q / M - 2 * Real.log ε * S / M ^ 2 - S ^ 2 / M ^ 2|
        ≤ |Q / M| + |2 * Real.log ε * S / M ^ 2| + |S ^ 2 / M ^ 2| :=
          (abs_sub _ _).trans (add_le_add_left (abs_sub _ _) _)
      _ ≤ B ^ 2 + 2 * B * |Real.log ε| + B ^ 2 := by linarith
      _ ≤ (2 * B ^ 2 + 2 * B) * |Real.log ε| := by nlinarith [sq_nonneg B]
  have hloginf : Tendsto (fun ε : ℝ => |Real.log ε|) (𝓝[>] 0) atTop :=
    tendsto_abs_atBot_atTop.comp Real.tendsto_log_nhdsGT_zero
  have hsmall : (fun ε : ℝ => |Real.log ε|) =o[𝓝[>] 0] fun ε => Real.log ε ^ 2 := by
    have h2 : (fun ε : ℝ => Real.log ε ^ 2) = fun ε => |Real.log ε| ^ 2 := by simp
    rw [h2]
    have := (isLittleO_pow_pow_atTop_of_lt (𝕜 := ℝ) (show 1 < 2 by norm_num)).comp_tendsto hloginf
    simpa [Function.comp_def] using this
  have hcoef : ((M : ℝ) - 1) / (M : ℝ) ^ 2 ≠ 0 := by
    have : 0 < ((M : ℝ) - 1) / (M : ℝ) ^ 2 := div_pos (by linarith) (pow_pos hM0 2)
    exact this.ne'
  refine ⟨⟨?_, ?_⟩, ?_, hO, fun ε hε => ?_⟩
  · -- upper bound of the width
    refine IsBigO.of_bound ((1 + b) * (1 + 1 / a)) ?_
    filter_upwards [hpos, hlt 1 one_pos] with ε hε hε1
    have e1 : mean Finset.univ (lam ε) ≤ 1 + b := by
      rw [mean, sum_split, h0 ε hε, hcard, div_le_iff₀ hM0]
      have := hub (lam ε) b fun k hk => (h1 ε hε k hk).2
      nlinarith
    have e2 : mean Finset.univ (fun k => (lam ε k)⁻¹) ≤ (1 + 1 / a) * ε⁻¹ := by
      rw [mean, sum_split, h0 ε hε, hcard, div_le_iff₀ hM0]
      have e3 := hub (fun k => (lam ε k)⁻¹) (1 / a) fun k hk => by
        rw [one_div]; exact inv_anti₀ ha (h1 ε hε k hk).1
      have e4 : 1 ≤ ε⁻¹ := (one_le_inv₀ hε).2 hε1.le
      have e5 : 0 < 1 / a := by positivity
      nlinarith [mul_le_mul_of_nonneg_left e4 e5.le]
    have p1 : 0 ≤ mean Finset.univ (lam ε) := mean_nonneg fun k _ => by
      by_cases hk : k = 0
      · rw [hk, h0 ε hε]; exact hε.le
      · exact ha.le.trans (h1 ε hε k hk).1
    have p2 : 0 ≤ mean Finset.univ (fun k => (lam ε k)⁻¹) := mean_nonneg fun k _ => inv_nonneg.2 <| by
      by_cases hk : k = 0
      · rw [hk, h0 ε hε]; exact hε.le
      · exact ha.le.trans (h1 ε hε k hk).1
    rw [widthDW, Real.norm_of_nonneg (mul_nonneg p2 p1), Real.norm_of_nonneg (inv_nonneg.2 hε.le)]
    calc _ ≤ ((1 + 1 / a) * ε⁻¹) * (1 + b) := mul_le_mul e2 e1 p1 (by positivity)
      _ = _ := by ring
  · -- lower bound of the width
    refine IsBigO.of_bound (2 * M / a) ?_
    filter_upwards [hpos] with ε hε
    have e1 : a / 2 ≤ mean Finset.univ (lam ε) := by
      rw [mean, sum_split, h0 ε hε, hcard, le_div_iff₀ hM0]
      have := hlb (lam ε) a fun k hk => (h1 ε hε k hk).1
      nlinarith
    have e2 : ε⁻¹ / M ≤ mean Finset.univ (fun k => (lam ε k)⁻¹) := by
      rw [mean, sum_split, h0 ε hε, hcard]
      refine div_le_div_of_nonneg_right (le_add_of_nonneg_right ?_) hM0.le
      exact Finset.sum_nonneg fun k hk =>
        inv_nonneg.2 (ha.le.trans (h1 ε hε k (Finset.ne_of_mem_erase hk)).1)
    have hi : 0 < ε⁻¹ := inv_pos.2 hε
    have e3 : ε⁻¹ / M * (a / 2) ≤ widthDW Finset.univ (lam ε) :=
      mul_le_mul e2 e1 (by positivity) ((by positivity : 0 ≤ ε⁻¹ / M).trans e2)
    rw [Real.norm_of_nonneg hi.le, Real.norm_of_nonneg
      ((by positivity : (0 : ℝ) ≤ ε⁻¹ / M * (a / 2)).trans e3)]
    calc ε⁻¹ = 2 * M / a * (ε⁻¹ / M * (a / 2)) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left e3 (by positivity)
  · -- the variance
    have h2 : (fun ε => ((M : ℝ) - 1) / (M : ℝ) ^ 2 * Real.log ε ^ 2) =Θ[𝓝[>] 0]
        fun ε => Real.log ε ^ 2 := (isTheta_refl _ _).const_mul_left hcoef
    have h3 := (hO.trans_isLittleO hsmall).trans_isTheta h2.symm
    have h4 : (fun ε => varLog Finset.univ (lam ε)) ~[𝓝[>] 0]
        fun ε => ((M : ℝ) - 1) / (M : ℝ) ^ 2 * Real.log ε ^ 2 := h3
    exact h4.isTheta.trans h2
  · rw [varLog, variance_eq ⟨0, Finset.mem_univ _⟩, mean, mean]
    simp [Fin.sum_univ_three]
    ring

theorem sorted_of_monotone {M : ℕ} {x : Fin M → ℝ} (hx : Monotone x) : sorted x = x := by
  rw [sorted, Tuple.sort_eq_refl_iff_monotone.2 hx]
  rfl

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
  have hM0 : (0 : ℝ) < M := Nat.cast_pos.2 (Nat.pos_of_ne_zero (NeZero.ne M))
  have h1 : (1 : ℝ) ≤ q * M := (Nat.one_le_floor_iff _).1 hqM
  have hfl : (⌊q * M⌋₊ : ℝ) ≤ q * M := Nat.floor_le (by positivity)
  have hne : q ≤ 1 / 4 → (trimWindow q M).Nonempty := fun hq' => by
    have hM4 : (4 : ℝ) ≤ M := by nlinarith
    have hwin : ⌊q * (M : ℝ)⌋₊ < ⌊(1 - q) * (M : ℝ)⌋₊ := by
      refine Nat.lt_of_succ_le (Nat.le_floor ?_)
      push_cast
      nlinarith
    have hltM : ⌊q * (M : ℝ)⌋₊ < M := by
      have : (⌊q * M⌋₊ : ℝ) < M := by nlinarith
      exact_mod_cast this
    exact ⟨⟨_, hltM⟩, by simp [trimWindow, hwin]⟩
  have hlow : q < 1 → (lowTrimWindow q M).Nonempty := fun hq1 => by
    have hltM : ⌊q * (M : ℝ)⌋₊ < M := by
      have : (⌊q * M⌋₊ : ℝ) < M := by nlinarith
      exact_mod_cast this
    exact ⟨⟨_, hltM⟩, by simp [lowTrimWindow]⟩
  refine ⟨hne, hlow, fun W hW => ?_⟩
  have h0 : (0 : Fin M) ∉ W := by
    rcases hW with rfl | rfl
    · simp only [trimWindow, Finset.mem_filter, Finset.mem_univ, true_and, Fin.val_zero, not_and]
      intro h
      omega
    · simp only [lowTrimWindow, Finset.mem_filter, Finset.mem_univ, true_and, Fin.val_zero]
      omega
  refine ⟨h0, fun lam lam' hm hm' _ _ h => ?_, fun hne lam lmin lmax hpos hin => ?_⟩
  · have h2 : ∀ k ∈ W, sorted lam k = sorted lam' k := fun k hk => by
      rw [sorted_of_monotone hm, sorted_of_monotone hm']
      exact h k fun hk0 => h0 (hk0 ▸ hk)
    exact ⟨widthDW_congr h2, varLog_congr h2⟩
  · obtain ⟨k₀, hk₀⟩ := hne
    exact ⟨widthDW_le ⟨k₀, hk₀⟩ hpos hin,
      kantorovich_le_ratio hpos ((hin k₀ hk₀).1.trans (hin k₀ hk₀).2),
      varLog_le ⟨k₀, hk₀⟩ hpos hin⟩

end GlassSpectra
