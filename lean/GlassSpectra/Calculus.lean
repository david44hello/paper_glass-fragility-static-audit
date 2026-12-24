/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Defs

/-!
# Second derivatives along planes

How `secondDeriv` is computed, and how it behaves for sums, multiples and exchanged directions.
-/

@[expose] public section

open Filter Topology

namespace GlassSpectra

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The second derivative, from the first derivatives along the lines near the point. -/
theorem secondDeriv_eq {f : E → ℝ} {x u v : E} {D : ℝ → ℝ} {c : ℝ}
    (h1 : ∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun t : ℝ => f (x + s • u + t • v)) (D s) 0)
    (h2 : HasDerivAt D c 0) : secondDeriv f x u v = c := by
  have h : (fun s : ℝ => deriv (fun t : ℝ => f (x + s • u + t • v)) 0) =ᶠ[𝓝 0] D :=
    h1.mono fun s hs => hs.deriv
  rw [secondDeriv, h.deriv_eq, h2.deriv]

theorem plane_deriv {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] {g : G → ℝ}
    (hg : ContDiffAt ℝ 2 g 0) (a b : G) :
    (∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun t : ℝ => g (s • a + t • b)) (fderiv ℝ g (s • a) b) 0) ∧
    HasDerivAt (fun s : ℝ => fderiv ℝ g (s • a) b) (fderiv ℝ (fderiv ℝ g) 0 a b) 0 := by
  have hline : HasDerivAt (fun s : ℝ => s • a) a 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).smul_const a
  constructor
  · have h1 : ∀ᶠ p in 𝓝 (0 : G), DifferentiableAt ℝ g p :=
      (hg.eventually (by simp)).mono fun p hp => hp.differentiableAt (by simp)
    have h2 : Tendsto (fun s : ℝ => s • a) (𝓝 0) (𝓝 0) := by
      simpa using hline.continuousAt.tendsto
    filter_upwards [h2.eventually h1] with s hs
    have h3 : HasDerivAt (fun t : ℝ => s • a + t • b) b 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const b).const_add (s • a)
    have h4 : HasFDerivAt g (fderiv ℝ g (s • a)) (s • a + (0 : ℝ) • b) := by
      simpa using hs.hasFDerivAt
    exact h4.comp_hasDerivAt (0 : ℝ) h3
  · have h0 : ContDiffAt ℝ 1 (fderiv ℝ g) 0 := hg.fderiv_right (by norm_num)
    have h1 : HasFDerivAt (fderiv ℝ g) (fderiv ℝ (fderiv ℝ g) 0) 0 :=
      (h0.differentiableAt one_ne_zero).hasFDerivAt
    have h2 : HasFDerivAt (fderiv ℝ g) (fderiv ℝ (fderiv ℝ g) 0) ((0 : ℝ) • a) := by
      rw [zero_smul]; exact h1
    have h3 : HasDerivAt (fun s : ℝ => fderiv ℝ g (s • a)) (fderiv ℝ (fderiv ℝ g) 0 a) 0 :=
      h2.comp_hasDerivAt (0 : ℝ) hline
    have h4 := h3.clm_apply (hasDerivAt_const (0 : ℝ) b)
    simpa using h4

theorem differentiableAt_deriv {f : ℝ → ℝ} {y : ℝ} (hf : ContDiffAt ℝ 2 f y) :
    DifferentiableAt ℝ (deriv f) y := by
  have h0 : ContDiffAt ℝ 1 (fderiv ℝ f) y := hf.fderiv_right (by norm_num)
  exact (h0.differentiableAt one_ne_zero).clm_apply (differentiableAt_const (1 : ℝ))

/-- For a smooth function the two derivatives in `secondDeriv` exist. -/
theorem SmoothAt.exists_deriv {f : E → ℝ} {x : E} (h : SmoothAt f x) (u v : E) :
    ∃ D : ℝ → ℝ, (∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun t : ℝ => f (x + s • u + t • v)) (D s) 0) ∧
      HasDerivAt D (secondDeriv f x u v) 0 := by
  obtain ⟨h1, h2⟩ := plane_deriv (h u v) (1, 0) (0, 1)
  have h1' : ∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun t : ℝ => f (x + s • u + t • v))
      (fderiv ℝ (fun p : ℝ × ℝ => f (x + p.1 • u + p.2 • v)) (s • (1, 0)) (0, 1)) 0 :=
    h1.mono fun s hs => by simpa using hs
  exact ⟨_, h1', secondDeriv_eq h1' h2 ▸ h2⟩

theorem SmoothAt.secondDeriv_comm {f : E → ℝ} {x : E} (h : SmoothAt f x) (u v : E) :
    secondDeriv f x u v = secondDeriv f x v u := by
  obtain ⟨h1, h2⟩ := plane_deriv (h u v) (1, 0) (0, 1)
  obtain ⟨h3, h4⟩ := plane_deriv (h u v) (0, 1) (1, 0)
  have hsymm : IsSymmSndFDerivAt ℝ (fun p : ℝ × ℝ => f (x + p.1 • u + p.2 • v)) 0 :=
    (h u v).isSymmSndFDerivAt (by simp)
  rw [secondDeriv_eq (h1.mono fun s hs => by simpa using hs) h2,
    secondDeriv_eq (h3.mono fun s hs => by simpa [add_right_comm] using hs) h4]
  exact hsymm _ _

theorem secondDeriv_smul (c : ℝ) (f : E → ℝ) (x u v : E) :
    secondDeriv (c • f) x u v = c * secondDeriv f x u v := by
  simp only [secondDeriv, Pi.smul_apply, smul_eq_mul, deriv_const_mul_field]

theorem SmoothAt.secondDeriv_add {f g : E → ℝ} {x : E} (hf : SmoothAt f x) (hg : SmoothAt g x)
    (u v : E) : secondDeriv (f + g) x u v = secondDeriv f x u v + secondDeriv g x u v := by
  obtain ⟨D, h1, h2⟩ := hf.exists_deriv u v
  obtain ⟨D', h3, h4⟩ := hg.exists_deriv u v
  exact secondDeriv_eq (D := fun s => D s + D' s)
    ((h1.and h3).mono fun s hs => hs.1.add hs.2) (h2.add h4)

/-- The Hessian of a smooth energy is a symmetric matrix. -/
theorem hessian_symm {N : ℕ} (U : CellEnergy N) (r : Config N) (hU : SmoothAt U (r, 1)) :
    (hessian U r).IsSymm := by
  ext a b
  exact hU.secondDeriv_comm _ _

theorem hessian_smul {N : ℕ} (c : ℝ) (U : CellEnergy N) (r : Config N) :
    hessian (c • U) r = c • hessian U r := by
  ext a b
  exact secondDeriv_smul c U _ _ _

theorem affineStiffness_smul {N : ℕ} (c : ℝ) (U : CellEnergy N) (r : Config N) (V : ℝ) :
    affineStiffness (c • U) r V = c • affineStiffness U r V := by
  funext α β γ δ
  simp only [affineStiffness, secondDeriv_smul, Pi.smul_apply, smul_eq_mul]
  ring

theorem forceResponse_smul {N : ℕ} (c : ℝ) (U : CellEnergy N) (r : Config N) (β γ : Fin 3) :
    forceResponse (c • U) r β γ = c • forceResponse U r β γ := by
  funext a
  simp only [forceResponse, secondDeriv_smul, Pi.smul_apply, smul_eq_mul]
  ring

end GlassSpectra
