/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Defs

/-!
# Lemma 2.4, Eq. (14): the Cauchy pressure of an isotropic solid
-/

@[expose] public section

open Matrix

namespace GlassSpectra

/-- The half turn about the axis `x`. -/
theorem halfTurn_x : (!![1, 0, 0; 0, -1, 0; 0, 0, -1] : Matrix (Fin 3) (Fin 3) ℝ) ∈
    Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  rw [Matrix.mem_specialOrthogonalGroup_iff, Matrix.mem_orthogonalGroup_iff]
  constructor
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three]
  · simp [Matrix.det_fin_three]

/-- The half turn about the axis `y`. -/
theorem halfTurn_y : (!![-1, 0, 0; 0, 1, 0; 0, 0, -1] : Matrix (Fin 3) (Fin 3) ℝ) ∈
    Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  rw [Matrix.mem_specialOrthogonalGroup_iff, Matrix.mem_orthogonalGroup_iff]
  constructor
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three]
  · simp [Matrix.det_fin_three]

/-- The rotation that permutes the three axes cyclically. -/
theorem cyclic_turn : (!![0, 1, 0; 0, 0, 1; 1, 0, 0] : Matrix (Fin 3) (Fin 3) ℝ) ∈
    Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  rw [Matrix.mem_specialOrthogonalGroup_iff, Matrix.mem_orthogonalGroup_iff]
  constructor
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three]
  · simp [Matrix.det_fin_three]

/-- A rotation about the axis `x`. -/
theorem turn_x {c s : ℝ} (h : c * c + s * s = 1) :
    (!![1, 0, 0; 0, c, -s; 0, s, c] : Matrix (Fin 3) (Fin 3) ℝ) ∈
      Matrix.specialOrthogonalGroup (Fin 3) ℝ := by
  rw [Matrix.mem_specialOrthogonalGroup_iff, Matrix.mem_orthogonalGroup_iff]
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three] <;> linarith
  · simp [Matrix.det_fin_three]; linarith

variable {C : Stiffness}

/-- Components with an axis that occurs an odd number of times vanish. -/
theorem IsIsotropicSolid.odd (h : IsIsotropicSolid C) (i : Fin 3) {j k : Fin 3} (hjk : j ≠ k) :
    C i i j k = 0 := by
  have h1 := h.rotation _ halfTurn_x i i j k
  have h2 := h.rotation _ halfTurn_y i i j k
  revert h1 h2 hjk
  fin_cases i <;> fin_cases j <;> fin_cases k <;> simp [Fin.sum_univ_three] <;> intros <;> linarith

theorem IsIsotropicSolid.odd' (h : IsIsotropicSolid C) (i : Fin 3) {j k : Fin 3} (hjk : j ≠ k) :
    C j k i i = 0 := by rw [h.major, h.odd i hjk]

theorem IsIsotropicSolid.cyclic (h : IsIsotropicSolid C) (i j k l : Fin 3) :
    C (i + 1) (j + 1) (k + 1) (l + 1) = C i j k l := by
  have h1 := h.rotation _ cyclic_turn i j k l
  revert h1
  fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;> simp [Fin.sum_univ_three]

theorem IsIsotropicSolid.diag (h : IsIsotropicSolid C) :
    C 1 1 1 1 = C 0 0 0 0 ∧ C 2 2 2 2 = C 0 0 0 0 ∧ C 1 1 2 2 = C 0 0 1 1 ∧ C 2 2 0 0 = C 0 0 1 1 ∧
    C 1 1 0 0 = C 0 0 1 1 ∧ C 2 2 1 1 = C 0 0 1 1 ∧ C 0 0 2 2 = C 0 0 1 1 := by
  have a1 := h.cyclic 0 0 0 0
  have a2 := h.cyclic 1 1 1 1
  have b1 := h.cyclic 0 0 1 1
  have b2 := h.cyclic 1 1 2 2
  have m1 := h.major 1 1 0 0
  have m2 := h.major 2 2 1 1
  have m3 := h.major 0 0 2 2
  simp only [Fin.isValue, zero_add, Fin.reduceAdd] at a1 a2 b1 b2
  refine ⟨a1, a2.trans a1, b1, b2.trans b1, m1, m2.trans b1, m3.trans (b2.trans b1)⟩

/-- `C₁₁ = C₁₂ + 2 C₄₄`, from the rotation by 45 degrees. -/
theorem IsIsotropicSolid.cross (h : IsIsotropicSolid C) :
    C 0 0 0 0 = C 0 0 1 1 + 2 * C 1 2 1 2 := by
  have hc : (√2 / 2) * (√2 / 2) = (1 : ℝ) / 2 := by
    have := Real.mul_self_sqrt (show (0 : ℝ) ≤ 2 by norm_num)
    linarith
  have h1 := h.rotation _ (turn_x (c := √2 / 2) (s := √2 / 2) (by linarith)) 1 1 1 1
  obtain ⟨d1, d2, d3, -, -, d4, -⟩ := h.diag
  have o1 := h.odd 1 (show (1 : Fin 3) ≠ 2 by decide)
  have o2 := h.odd 1 (show (2 : Fin 3) ≠ 1 by decide)
  have o3 := h.odd 2 (show (1 : Fin 3) ≠ 2 by decide)
  have o4 := h.odd 2 (show (2 : Fin 3) ≠ 1 by decide)
  have o5 := h.odd' 1 (show (1 : Fin 3) ≠ 2 by decide)
  have o6 := h.odd' 1 (show (2 : Fin 3) ≠ 1 by decide)
  have o7 := h.odd' 2 (show (1 : Fin 3) ≠ 2 by decide)
  have o8 := h.odd' 2 (show (2 : Fin 3) ≠ 1 by decide)
  have s1 := h.swap_right 1 2 1 2
  have s2 := h.swap_left 1 2 1 2
  have s3 := h.swap_left 1 2 2 1
  simp [Fin.sum_univ_three, d1, d2, d3, d4, o1, o2, o3, o4, o5, o6, o7, o8, ← s1, ← s2, ← s3] at h1
  have h2 : (√2 / 2) * (√2 / 2) * (√2 / 2) * (√2 / 2) = (1 : ℝ) / 4 := by
    rw [mul_assoc, hc]; norm_num
  simp only [h2] at h1
  linarith

/-- **Lemma 2.4, Eq. (14).** For every isotropic elastic solid with `G > 0` the normalized Cauchy
pressure is `K/G - 5/3`. If `ν` is its Poisson ratio, then `1 - 2ν ≠ 0`, and it is also
`(4ν - 1)/(1 - 2ν)`. A Poisson ratio exists if `K > 0`. -/
theorem lemma_2_4_isotropic (C : Stiffness) (hC : IsIsotropicSolid C) (hG : 0 < c44 C) :
    cauchyPressure C = bulkModulus C / c44 C - 5 / 3 ∧
    (∀ ν, IsPoissonRatio C ν → 1 - 2 * ν ≠ 0 ∧ cauchyPressure C = (4 * ν - 1) / (1 - 2 * ν)) ∧
    (0 < bulkModulus C → ∃ ν, IsPoissonRatio C ν) := by
  obtain ⟨d1, d2, d3, d4, d5, d6, d7⟩ := hC.diag
  have hx := hC.cross
  have hK : bulkModulus C = C 0 0 1 1 + 2 / 3 * C 1 2 1 2 := by
    simp only [bulkModulus, Fin.sum_univ_three, d1, d2, d3, d4, d5, d6, d7]
    linarith
  simp only [c44] at hG ⊢
  have hdiag : ∀ (ε : Matrix (Fin 3) (Fin 3) ℝ) (i : Fin 3), stress C ε i i =
      C 0 0 1 1 * (ε 0 0 + ε 1 1 + ε 2 2) + 2 * C 1 2 1 2 * ε i i := by
    intro ε i
    have o := fun j k (h : j ≠ k) => hC.odd i (j := j) (k := k) h
    have o1 := o 0 1 (by decide)
    have o2 := o 0 2 (by decide)
    have o3 := o 1 0 (by decide)
    have o4 := o 1 2 (by decide)
    have o5 := o 2 0 (by decide)
    have o6 := o 2 1 (by decide)
    simp only [stress, Matrix.of_apply, Fin.sum_univ_three, o1, o2, o3, o4, o5, o6]
    fin_cases i <;> simp [d1, d2, d3, d4, d5, d6, d7, hx] <;> ring
  refine ⟨?_, ?_, ?_⟩
  · rw [cauchyPressure, hK, c12, c44]
    field_simp
    ring
  · rintro ν ⟨ε, -, h0, -, hσ, h1, h2⟩
    have h3 := hσ 1 1 (by decide)
    rw [hdiag, h1, h2] at h3
    have h4 : C 0 0 1 1 * (1 - 2 * ν) = 2 * C 1 2 1 2 * ν := by
      have : ε 0 0 * (C 0 0 1 1 * (1 - 2 * ν) - 2 * C 1 2 1 2 * ν) = 0 := by linear_combination h3
      exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left h0)
    have h5 : 1 - 2 * ν ≠ 0 := fun h => by
      rw [h, mul_zero] at h4
      have : ν = 1 / 2 := by linarith
      rw [this] at h4
      linarith
    refine ⟨h5, ?_⟩
    rw [cauchyPressure, c12, c44, div_eq_div_iff hG.ne' h5]
    linear_combination h4
  · intro hpos
    rw [hK] at hpos
    have h3 : C 0 0 1 1 + C 1 2 1 2 ≠ 0 := by
      have : 0 < C 0 0 1 1 + C 1 2 1 2 := by linarith
      exact this.ne'
    let ν := C 0 0 1 1 / (2 * (C 0 0 1 1 + C 1 2 1 2))
    have hν : 2 * (C 0 0 1 1 + C 1 2 1 2) * ν = C 0 0 1 1 := by
      simp only [ν]; field_simp
    refine ⟨ν, Matrix.diagonal ![1, -ν, -ν], Matrix.isSymm_diagonal _, by simp, ?_, ?_, by simp, by simp⟩
    · -- the axial stress is `3 K G / (λ + μ)` times the stretch
      have hv : stress C (Matrix.diagonal ![1, -ν, -ν]) 0 0 =
          C 0 0 1 1 * (1 + -ν + -ν) + 2 * C 1 2 1 2 := by
        rw [hdiag]; simp
      rw [hv]
      intro h
      have h4 : (C 0 0 1 1 + C 1 2 1 2) * (C 0 0 1 1 * (1 + -ν + -ν) + 2 * C 1 2 1 2) =
          3 * C 1 2 1 2 * (C 0 0 1 1 + 2 / 3 * C 1 2 1 2) := by linear_combination -C 0 0 1 1 * hν
      rw [h, mul_zero] at h4
      exact (mul_pos (by linarith) hpos).ne h4
    intro i j hij
    by_cases h : i = j
    · subst h
      rw [hdiag]
      fin_cases i
      · exact absurd rfl hij
      · simp; linear_combination -hν
      · simp; linear_combination -hν
    · have e1 := hC.odd' 0 h
      have e2 := hC.odd' 1 h
      have e3 := hC.odd' 2 h
      simp [stress, Fin.sum_univ_three, Matrix.diagonal, e1, e2, e3]

end GlassSpectra
