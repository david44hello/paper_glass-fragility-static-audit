/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Calculus
public import GlassSpectra.Paper.NonAffine

/-!
# The meaning of the relaxed elastic constants

The second derivative of the energy along a path of relaxed configurations is the affine minus the
non-affine elastic constant (Maloney and Lemaître).
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

/-- **The meaning of the relaxed elastic constants** (Maloney and Lemaître). Shear or stretch a cell
of volume `V > 0` by `F = 1 + s e_β e_γᵀ`, and let the atoms follow along a path `r(s)`,
continuously differentiable at `s = 0`, on which all forces vanish for `s` near `0`. If the energy
is twice continuously differentiable in `(r, s)` at `(r(0), 0)`, then the second derivative of the
relaxed energy `U(r(s), F)` at `s = 0`, divided by `V`, is the affine minus the non-affine elastic
constant. -/
theorem relaxed_response {N : ℕ} (U : CellEnergy N) (V : ℝ) (_hV : 0 < V) (β γ : Fin 3)
    (r : ℝ → Config N) (hr : ContDiffAt ℝ 1 r 0)
    (hU : ContDiffAt ℝ 2 (fun p : Config N × ℝ => U (p.1, 1 + p.2 • Matrix.single β γ 1)) (r 0, 0))
    (hforce : ∀ᶠ s in 𝓝 (0 : ℝ), ∀ a : Coord N,
      HasDerivAt (fun t : ℝ => U (r s + t • Pi.single a 1, 1 + s • Matrix.single β γ 1)) 0 0) :
    V⁻¹ * deriv (deriv fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) 0 =
      relaxedStiffness U (r 0) V β γ β γ := by
  let E : Deformation := Matrix.single β γ 1
  let g : Config N × ℝ → ℝ := fun p => U (r 0 + p.1, 1 + p.2 • E)
  have hg : ContDiffAt ℝ 2 g 0 := by
    have h1 : ContDiffAt ℝ 2 (fun p : Config N × ℝ => ((r 0 + p.1, p.2) : Config N × ℝ)) 0 := by
      fun_prop
    have h2 : ContDiffAt ℝ 2 (fun p : Config N × ℝ => U (p.1, 1 + p.2 • Matrix.single β γ 1))
        ((fun p : Config N × ℝ => ((r 0 + p.1, p.2) : Config N × ℝ)) 0) := by
      simpa using hU
    exact ContDiffAt.comp (g := fun p : Config N × ℝ => U (p.1, 1 + p.2 • Matrix.single β γ 1))
      (0 : Config N × ℝ) h2 h1
  -- second derivatives of `U` are second derivatives of `g`
  have hsecond : ∀ (x y : Config N) (σ τ : ℝ), secondDeriv U (r 0, 1) (x, σ • E) (y, τ • E) =
      fderiv ℝ (fderiv ℝ g) 0 (x, σ) (y, τ) := by
    intro x y σ τ
    obtain ⟨h1, h2⟩ := plane_deriv hg (x, σ) (y, τ)
    refine secondDeriv_eq (h1.mono fun s hs => ?_) h2
    refine hs.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp only [g, Prod.smul_mk, Prod.mk_add_mk, smul_smul, smul_eq_mul, add_smul, add_assoc]
  let d : Config N := deriv r 0
  let c : ℝ → Config N × ℝ := fun s => (r s - r 0, s)
  have hc0 : c 0 = 0 := by simp [c]
  have hrd : ∀ᶠ s in 𝓝 (0 : ℝ), DifferentiableAt ℝ r s :=
    (hr.eventually (by simp)).mono fun s hs => hs.differentiableAt (by simp)
  have hc : ∀ s, DifferentiableAt ℝ r s → HasDerivAt c (deriv r s, 1) s := fun s hs =>
    (hs.hasDerivAt.sub_const (r 0)).prodMk (hasDerivAt_id s)
  have hcd : HasDerivAt c (d, 1) 0 := hc 0 hrd.self_of_nhds
  have hclim : Tendsto c (𝓝 0) (𝓝 0) := by
    have := hcd.continuousAt.tendsto
    rwa [hc0] at this
  have hgd : ∀ᶠ s in 𝓝 (0 : ℝ), DifferentiableAt ℝ g (c s) :=
    hclim.eventually ((hg.eventually (by simp)).mono fun p hp => hp.differentiableAt (by simp))
  -- the forces vanish along the path
  have hF : ∀ᶠ s in 𝓝 (0 : ℝ), ∀ x : Config N, fderiv ℝ g (c s) (x, 0) = 0 := by
    filter_upwards [hgd, hforce] with s hs hfs x
    have h1 : ∀ a : Coord N, fderiv ℝ g (c s) (Pi.single a 1, 0) = 0 := fun a => by
      have h2 : HasDerivAt (fun t : ℝ => c s + t • ((Pi.single a 1, 0) : Config N × ℝ))
          (Pi.single a 1, 0) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).smul_const
          ((Pi.single a 1, 0) : Config N × ℝ)).const_add (c s)
      have h3 : HasFDerivAt g (fderiv ℝ g (c s))
          (c s + (0 : ℝ) • ((Pi.single a 1, 0) : Config N × ℝ)) := by
        simpa using hs.hasFDerivAt
      have h4 := h3.comp_hasDerivAt (0 : ℝ) h2
      refine h4.unique ((hfs a).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_))
      have h6 : r 0 + (r s - r 0 + t • Pi.single a 1) = r s + t • Pi.single a 1 := by abel
      simp [g, c, E, h6]
    have h5 : ((x, 0) : Config N × ℝ) = ∑ a, x a • ((Pi.single a 1, 0) : Config N × ℝ) := by
      ext a
      · simp [Prod.fst_sum, Finset.sum_apply, Pi.single_apply]
      · simp [Prod.snd_sum]
    rw [h5, map_sum]
    exact Finset.sum_eq_zero fun a _ => by rw [map_smul, h1, smul_zero]
  -- the first derivative of the relaxed energy
  have hfirst : (fun s : ℝ => deriv (fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) s) =ᶠ[𝓝 0]
      fun s => fderiv ℝ g (c s) (0, 1) := by
    filter_upwards [hgd, hF, hrd] with s hs hfs hrs
    have h1 := hs.hasFDerivAt.comp_hasDerivAt s (hc s hrs)
    have h2 : (fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) = g ∘ c := by
      funext s; simp [g, c, E]
    rw [h2, h1.deriv]
    have h3 : ((deriv r s, 1) : Config N × ℝ) = (deriv r s, 0) + (0, 1) := by simp
    rw [h3, map_add, hfs, zero_add]
  have hD : HasDerivAt (fun s => fderiv ℝ g (c s)) (fderiv ℝ (fderiv ℝ g) 0 (d, 1)) 0 := by
    have h0 : ContDiffAt ℝ 1 (fderiv ℝ g) 0 := hg.fderiv_right (by norm_num)
    have h1 : HasFDerivAt (fderiv ℝ g) (fderiv ℝ (fderiv ℝ g) 0) (c 0) := by
      rw [hc0]; exact (h0.differentiableAt one_ne_zero).hasFDerivAt
    exact h1.comp_hasDerivAt (0 : ℝ) hcd
  have hDv : ∀ v : Config N × ℝ, HasDerivAt (fun s => fderiv ℝ g (c s) v)
      (fderiv ℝ (fderiv ℝ g) 0 (d, 1) v) 0 := fun v => by
    simpa using hD.clm_apply (hasDerivAt_const (0 : ℝ) v)
  have hsplit : ∀ v : Config N × ℝ, fderiv ℝ (fderiv ℝ g) 0 (d, 1) v =
      fderiv ℝ (fderiv ℝ g) 0 (d, 0) v + fderiv ℝ (fderiv ℝ g) 0 (0, 1) v := fun v => by
    have h3 : ((d, 1) : Config N × ℝ) = (d, 0) + (0, 1) := by simp
    rw [h3, map_add, _root_.add_apply]
  have hsymm : ∀ v w : Config N × ℝ, fderiv ℝ (fderiv ℝ g) 0 v w = fderiv ℝ (fderiv ℝ g) 0 w v :=
    fun v w => (hg.isSymmSndFDerivAt (by simp)) v w
  -- translate into the Hessian and the force
  let H := hessian U (r 0)
  let Ξ := forceResponse U (r 0) β γ
  have hdsum : ((d, 0) : Config N × ℝ) = ∑ a, d a • ((Pi.single a 1, 0) : Config N × ℝ) := by
    ext a
    · simp [Prod.fst_sum, Finset.sum_apply, Pi.single_apply]
    · simp [Prod.snd_sum]
  have hHab : ∀ a b : Coord N, H a b =
      fderiv ℝ (fderiv ℝ g) 0 (Pi.single a 1, 0) (Pi.single b 1, 0) := fun a b => by
    have := hsecond (Pi.single a 1) (Pi.single b 1) 0 0
    simpa [H, hessian, move] using this
  have hΞa : ∀ a : Coord N, Ξ a = -fderiv ℝ (fderiv ℝ g) 0 (Pi.single a 1, 0) (0, 1) := fun a => by
    have := hsecond (Pi.single a 1) 0 0 1
    simpa [Ξ, forceResponse, move, strain, E] using this
  have hCaff : secondDeriv U (r 0, 1) (strain β γ) (strain β γ) =
      fderiv ℝ (fderiv ℝ g) 0 (0, 1) (0, 1) := by
    have := hsecond 0 0 1 1
    simpa [strain, E] using this
  have hHd : H *ᵥ d = Ξ := by
    funext a
    have h1 : fderiv ℝ (fderiv ℝ g) 0 (d, 1) (Pi.single a 1, 0) = 0 :=
      (hDv (Pi.single a 1, 0)).unique ((hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq
        (hF.mono fun s hs => hs _))
    rw [hsplit, hdsum, map_sum, _root_.sum_apply] at h1
    have h2 : (H *ᵥ d) a = ∑ b, d b * fderiv ℝ (fderiv ℝ g) 0 (Pi.single b 1, 0) (Pi.single a 1, 0) := by
      simp only [mulVec, dotProduct]
      exact Finset.sum_congr rfl fun b _ => by rw [hHab, hsymm, mul_comm]
    have h3 : fderiv ℝ (fderiv ℝ g) 0 (0, 1) (Pi.single a 1, 0) = -Ξ a := by
      rw [hsymm, hΞa, neg_neg]
    simp only [map_smul, _root_.smul_apply, smul_eq_mul] at h1
    rw [h2]
    linarith
  have hHsymm : H.IsSymm := by
    ext a b
    rw [transpose_apply, hHab, hHab, hsymm]
  have hΞd : fderiv ℝ (fderiv ℝ g) 0 (d, 0) (0, 1) = -(Ξ ⬝ᵥ d) := by
    rw [hdsum, map_sum, _root_.sum_apply, dotProduct, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [map_smul, _root_.smul_apply, smul_eq_mul, hΞa]
    ring
  have hNA : Ξ ⬝ᵥ (pseudoinverse H *ᵥ Ξ) = Ξ ⬝ᵥ d := by
    obtain ⟨p1, -⟩ := pseudoinverse_penrose H hHsymm
    rw [← hHd, ← symm_dot hHsymm, mulVec_mulVec, mulVec_mulVec, p1,
      symm_dot hHsymm]
  have hlast : deriv (deriv fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) 0 =
      -(Ξ ⬝ᵥ d) + fderiv ℝ (fderiv ℝ g) 0 (0, 1) (0, 1) := by
    have h1 : deriv (fun s : ℝ => U (r s, 1 + s • Matrix.single β γ 1)) =ᶠ[𝓝 0]
        fun s => fderiv ℝ g (c s) (0, 1) := hfirst
    rw [h1.deriv_eq, (hDv (0, 1)).deriv, hsplit, hΞd]
  rw [hlast, relaxedStiffness, affineStiffness, nonaffineStiffness, hCaff,
    show forceResponse U (r 0) β γ = Ξ from rfl, show hessian U (r 0) = H from rfl, hNA]
  ring

end GlassSpectra
