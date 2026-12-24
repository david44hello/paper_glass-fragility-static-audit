/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Calculus

/-!
# Lemma 2.4: a global cell-volume energy
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

variable {N : ℕ}

/-- The determinant along a plane of deformations. -/
theorem det_plane (α β γ δ : Fin 3) (s t : ℝ) :
    (1 + s • Matrix.single α β (1 : ℝ) + t • Matrix.single γ δ (1 : ℝ)).det =
      1 + s * (if α = β then 1 else 0) + t * (if γ = δ then 1 else 0) +
        s * t * ((if α = β then 1 else 0) * (if γ = δ then 1 else 0) -
          (if α = δ then 1 else 0) * (if β = γ then 1 else 0)) := by
  rw [Matrix.det_fin_three]
  fin_cases α <;> fin_cases β <;> fin_cases γ <;> fin_cases δ <;>
    simp <;> ring

theorem volumeEnergy_smooth (r : Config N) {V₀ : ℝ} {Uvol : ℝ → ℝ}
    (hvol : ContDiffAt ℝ 2 Uvol V₀) : SmoothAt (volumeEnergy N Uvol V₀) (r, 1) := by
  intro u v
  have h1 : ContDiff ℝ 2 fun p : ℝ × ℝ => V₀ * (1 + p.1 • u.2 + p.2 • v.2).det := by
    simp only [Matrix.det_fin_three, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    fun_prop
  have h2 : ContDiffAt ℝ 2 Uvol (V₀ * (1 + (0 : ℝ × ℝ).1 • u.2 + (0 : ℝ × ℝ).2 • v.2).det) := by
    simpa using hvol
  exact h2.comp (0 : ℝ × ℝ) h1.contDiffAt

theorem volumeEnergy_strain (r : Config N) {V₀ : ℝ} {Uvol : ℝ → ℝ} (hvol : ContDiffAt ℝ 2 Uvol V₀)
    (hzero : deriv Uvol V₀ = 0) (α β γ δ : Fin 3) :
    secondDeriv (volumeEnergy N Uvol V₀) (r, 1) (strain α β) (strain γ δ) =
      if α = β ∧ γ = δ then V₀ ^ 2 * deriv (deriv Uvol) V₀ else 0 := by
  set a : ℝ := if α = β then 1 else 0 with ha
  set b : ℝ := if γ = δ then 1 else 0 with hb
  set c : ℝ := a * b - (if α = δ then 1 else 0) * (if β = γ then 1 else 0) with hc
  have hE : ∀ s t : ℝ, volumeEnergy N Uvol V₀ ((r, 1) + s • strain α β + t • strain γ δ) =
      Uvol (V₀ * (1 + s * a) + t * (V₀ * (b + s * c))) := by
    intro s t
    have h1 : ((r, 1) + s • strain α β + t • strain γ δ : Config N × Deformation) =
        (r, 1 + s • Matrix.single α β (1 : ℝ) + t • Matrix.single γ δ (1 : ℝ)) := by
      simp [strain]
    rw [h1, volumeEnergy, det_plane]
    congr 1
    ring
  have hline : HasDerivAt (fun s : ℝ => V₀ * (1 + s * a)) (V₀ * a) 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).mul_const a).const_add 1).const_mul V₀
  have hval : V₀ * (1 + (0 : ℝ) * a) = V₀ := by ring
  have hmain : secondDeriv (volumeEnergy N Uvol V₀) (r, 1) (strain α β) (strain γ δ) =
      deriv (deriv Uvol) V₀ * (V₀ * a) * (V₀ * b) := by
    refine secondDeriv_eq (D := fun s => deriv Uvol (V₀ * (1 + s * a)) * (V₀ * (b + s * c))) ?_ ?_
    · have h1 : ∀ᶠ y in 𝓝 V₀, DifferentiableAt ℝ Uvol y :=
        (hvol.eventually (by simp)).mono fun y hy => hy.differentiableAt (by simp)
      have h2 : Tendsto (fun s : ℝ => V₀ * (1 + s * a)) (𝓝 0) (𝓝 V₀) := by
        have := hline.continuousAt.tendsto
        rwa [hval] at this
      filter_upwards [h2.eventually h1] with s hs
      simp only [hE]
      have h3 : HasDerivAt (fun t : ℝ => V₀ * (1 + s * a) + t * (V₀ * (b + s * c)))
          (V₀ * (b + s * c)) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (V₀ * (b + s * c))).const_add
          (V₀ * (1 + s * a))
      have h4 : HasDerivAt Uvol (deriv Uvol (V₀ * (1 + s * a)))
          (V₀ * (1 + s * a) + (0 : ℝ) * (V₀ * (b + s * c))) := by
        rw [zero_mul, add_zero]; exact hs.hasDerivAt
      exact h4.comp 0 h3
    · have h1 : HasDerivAt (deriv Uvol) (deriv (deriv Uvol) V₀) (V₀ * (1 + (0 : ℝ) * a)) := by
        rw [hval]; exact (differentiableAt_deriv hvol).hasDerivAt
      have h2 : HasDerivAt (fun s : ℝ => V₀ * (b + s * c)) (V₀ * c) 0 := by
        simpa using (((hasDerivAt_id (0 : ℝ)).mul_const c).const_add b).const_mul V₀
      refine ((h1.comp 0 hline).fun_mul h2).congr_deriv ?_
      simp [hzero]
  rw [hmain, ha, hb]
  by_cases h1 : α = β <;> by_cases h2 : γ = δ <;> simp [h1, h2]
  ring

theorem volumeEnergy_move_left (r : Config N) (Uvol : ℝ → ℝ) (V₀ : ℝ) (a : Coord N)
    (v : Config N × Deformation) :
    secondDeriv (volumeEnergy N Uvol V₀) (r, 1) (move a) v = 0 := by
  simp [secondDeriv, volumeEnergy, move]

/-- **Lemma 2.4, cell-volume energy.** Let `U` be smooth at the undeformed cell of volume `V₀ > 0`,
and let `U_vol` be twice continuously differentiable at `V₀` with `U_vol'(V₀) = 0`. Adding
`U_vol(V₀ det F)` to the energy adds `K_vol = V₀ U_vol''(V₀)` to `K`, `C₁₁` and `C₁₂` and nothing to
`G = C₄₄`, for the affine and for the relaxed elastic constants. The volume energy itself is
constant under every simple shear `F = 1 + γ e_y e_zᵀ`. -/
theorem lemma_2_4_volume {N : ℕ} (U : CellEnergy N) (r : Config N) (V₀ : ℝ) (hV : 0 < V₀)
    (hU : SmoothAt U (r, 1)) (Uvol : ℝ → ℝ) (hvol : ContDiffAt ℝ 2 Uvol V₀)
    (hzero : deriv Uvol V₀ = 0) (C : CellEnergy N → Stiffness)
    (hC : C = (fun W => affineStiffness W r V₀) ∨ C = (fun W => relaxedStiffness W r V₀)) :
    bulkModulus (C (U + volumeEnergy N Uvol V₀)) =
      bulkModulus (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c11 (C (U + volumeEnergy N Uvol V₀)) = c11 (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c12 (C (U + volumeEnergy N Uvol V₀)) = c12 (C U) + V₀ * deriv (deriv Uvol) V₀ ∧
    c44 (C (U + volumeEnergy N Uvol V₀)) = c44 (C U) ∧
    ∀ γ : ℝ, volumeEnergy N Uvol V₀ (r, 1 + γ • Matrix.single 1 2 1) =
      volumeEnergy N Uvol V₀ (r, 1) := by
  have hsm := volumeEnergy_smooth r hvol
  have haff : ∀ α β γ δ, affineStiffness (U + volumeEnergy N Uvol V₀) r V₀ α β γ δ =
      affineStiffness U r V₀ α β γ δ +
        if α = β ∧ γ = δ then V₀ * deriv (deriv Uvol) V₀ else 0 := by
    intro α β γ δ
    rw [affineStiffness, hU.secondDeriv_add hsm, volumeEnergy_strain r hvol hzero, affineStiffness,
      mul_add]
    congr 1
    split_ifs
    · field_simp
    · simp
  have hhess : hessian (U + volumeEnergy N Uvol V₀) r = hessian U r := by
    ext a b
    simp only [hessian, Matrix.of_apply]
    rw [hU.secondDeriv_add hsm, volumeEnergy_move_left, add_zero]
  have hforce : ∀ β γ, forceResponse (U + volumeEnergy N Uvol V₀) r β γ = forceResponse U r β γ := by
    intro β γ
    funext a
    simp only [forceResponse]
    rw [hU.secondDeriv_add hsm, volumeEnergy_move_left, add_zero]
  have hCC : ∀ α β γ δ, C (U + volumeEnergy N Uvol V₀) α β γ δ =
      C U α β γ δ + if α = β ∧ γ = δ then V₀ * deriv (deriv Uvol) V₀ else 0 := by
    intro α β γ δ
    rcases hC with rfl | rfl
    · exact haff α β γ δ
    · simp only [relaxedStiffness, nonaffineStiffness, haff, hhess, hforce]
      ring
  refine ⟨?_, ?_, ?_, ?_, fun γ => ?_⟩
  · simp only [bulkModulus, hCC, Fin.sum_univ_three]
    simp
    ring
  · simp [c11, hCC]
  · simp [c12, hCC]
  · simp [c44, hCC]
  · simp only [volumeEnergy]
    congr 2
    simp [Matrix.det_fin_three]

end GlassSpectra
