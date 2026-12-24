/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Calculus
public import GlassSpectra.Paper.Isotropic

/-!
# Lemma 2.4: the affine elastic constants of central pair potentials
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

theorem len_sq (w : Fin 3 → ℝ) : len w ^ 2 = w ⬝ᵥ w := by
  rw [len, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  simp [dotProduct, sq]

theorem len_pos {w : Fin 3 → ℝ} (hw : w ≠ 0) : 0 < len w := by
  refine Real.sqrt_pos.2 ?_
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hw
  exact Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨i, Finset.mem_univ _, by
    have : w i ≠ 0 := hi
    positivity⟩

/-- The derivative of the length along a line. -/
theorem hasDerivAt_len {w : Fin 3 → ℝ} (hw : w ≠ 0) (B : Fin 3 → ℝ) :
    HasDerivAt (fun t : ℝ => len (w + t • B)) (w ⬝ᵥ B / len w) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => ∑ α, (w + t • B) α ^ 2) (∑ α, 2 * w α * B α) 0 := by
    refine HasDerivAt.fun_sum fun α _ => ?_
    have h : HasDerivAt (fun t : ℝ => w α + t * B α) (B α) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (B α)).const_add (w α)
    simpa using h.fun_pow 2
  have h0 : ∑ α, (w + (0 : ℝ) • B) α ^ 2 ≠ 0 := by
    have := pow_pos (len_pos hw) 2
    rw [len, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at this
    simpa using this.ne'
  have h2 := h1.sqrt h0
  refine h2.congr_deriv ?_
  have h3 : √(∑ α, (w + (0 : ℝ) • B) α ^ 2) = len w := by simp [len]
  rw [h3, dotProduct, show ∑ α, 2 * w α * B α = 2 * ∑ α, w α * B α by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring]
  exact mul_div_mul_left _ _ two_ne_zero

theorem continuous_len_line (w A : Fin 3 → ℝ) : Continuous fun s : ℝ => len (w + s • A) := by
  unfold len
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  fun_prop

/-- The derivatives of a central potential along a plane of bond vectors. -/
theorem pair_deriv {φ : ℝ → ℝ} {R : Fin 3 → ℝ} (hR : R ≠ 0) (hφ : ContDiffAt ℝ 2 φ (len R))
    (A B : Fin 3 → ℝ) :
    (∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun t : ℝ => φ (len (R + s • A + t • B)))
      (deriv φ (len (R + s • A)) * ((R + s • A) ⬝ᵥ B / len (R + s • A))) 0) ∧
    HasDerivAt (fun s : ℝ => deriv φ (len (R + s • A)) * ((R + s • A) ⬝ᵥ B / len (R + s • A)))
      ((deriv (deriv φ) (len R) / len R ^ 2 - deriv φ (len R) / len R ^ 3) * (R ⬝ᵥ A) * (R ⬝ᵥ B) +
        deriv φ (len R) / len R * (A ⬝ᵥ B)) 0 := by
  have hcont := (continuous_len_line R A).tendsto 0
  rw [zero_smul, add_zero] at hcont
  have hpos := len_pos hR
  constructor
  · have h1 : ∀ᶠ y in 𝓝 (len R), DifferentiableAt ℝ φ y :=
      (hφ.eventually (by simp)).mono fun y hy => hy.differentiableAt (by simp)
    filter_upwards [hcont.eventually h1, hcont.eventually (lt_mem_nhds hpos)] with s hs hs'
    have hne : R + s • A ≠ 0 := fun h => by rw [h] at hs'; simp [len] at hs'
    have h2 : HasDerivAt φ (deriv φ (len (R + s • A))) (len (R + s • A + (0 : ℝ) • B)) := by
      rw [zero_smul, add_zero]; exact hs.hasDerivAt
    exact h2.comp 0 (hasDerivAt_len hne B)
  · have hd : DifferentiableAt ℝ (deriv φ) (len R) := differentiableAt_deriv hφ
    have hl := hasDerivAt_len hR A
    have h1 : HasDerivAt (fun s : ℝ => deriv φ (len (R + s • A)))
        (deriv (deriv φ) (len R) * (R ⬝ᵥ A / len R)) 0 := by
      have h2 : HasDerivAt (deriv φ) (deriv (deriv φ) (len R)) (len (R + (0 : ℝ) • A)) := by
        rw [zero_smul, add_zero]; exact hd.hasDerivAt
      exact h2.comp 0 hl
    have h3 : HasDerivAt (fun s : ℝ => (R + s • A) ⬝ᵥ B) (A ⬝ᵥ B) 0 := by
      have : (fun s : ℝ => (R + s • A) ⬝ᵥ B) = fun s : ℝ => R ⬝ᵥ B + s * (A ⬝ᵥ B) := by
        funext s; rw [add_dotProduct, smul_dotProduct, smul_eq_mul]
      rw [this]
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (A ⬝ᵥ B)).const_add (R ⬝ᵥ B)
    have h4 := h1.fun_mul (h3.fun_div hl (by simpa using hpos.ne'))
    refine h4.congr_deriv ?_
    simp only [zero_smul, add_zero]
    have := hpos.ne'
    field_simp
    ring

variable {N : ℕ}

/-- The change of the bond vector `R` under the displacement gradient `∂u_α / ∂x_β = 1`. -/
theorem deform_bond (R : Fin 3 → ℝ) (α β γ δ : Fin 3) (s t : ℝ) :
    (1 + s • Matrix.single α β (1 : ℝ) + t • Matrix.single γ δ (1 : ℝ)) *ᵥ R =
      R + s • Pi.single α (R β) + t • Pi.single γ (R δ) := by
  rw [add_mulVec, add_mulVec, one_mulVec, smul_mulVec, smul_mulVec]
  congr 2 <;> congr 1
  all_goals
    funext i
    simp [mulVec, dotProduct, Matrix.single_apply, Pi.single_apply, ite_and]
    split_ifs <;> simp_all

/-- The stiffness `(φ''/r² - φ'/r³)` of one bond. -/
noncomputable def bondWeight (φ : ℝ → ℝ) (R : Fin 3 → ℝ) : ℝ :=
  deriv (deriv φ) (len R) / len R ^ 2 - deriv φ (len R) / len R ^ 3

theorem deform_bond_one (R : Fin 3 → ℝ) (β δ : Fin 3) (s : ℝ) :
    (1 + s • Matrix.single β δ (1 : ℝ)) *ᵥ R = R + s • Pi.single β (R δ) := by
  simpa using deform_bond R β δ β δ s 0

theorem pair_secondDeriv (P : PairModel N) (r : Config N)
    (hbond : ∀ b ∈ P.bonds, P.bondVector r b ≠ 0)
    (hpot : ∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector r b)))
    (α β γ δ : Fin 3) :
    secondDeriv P.energy (r, 1) (strain α β) (strain γ δ) =
      1 / 2 * ∑ b ∈ P.bonds, (bondWeight (P.pot b.1 b.2.1) (P.bondVector r b) *
        (P.bondVector r b α * P.bondVector r b β) * (P.bondVector r b γ * P.bondVector r b δ) +
        deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)) / len (P.bondVector r b) *
          (if α = γ then P.bondVector r b β * P.bondVector r b δ else 0)) := by
  have hE : ∀ s t : ℝ, P.energy ((r, 1) + s • strain α β + t • strain γ δ) =
      1 / 2 * ∑ b ∈ P.bonds, P.pot b.1 b.2.1 (len (P.bondVector r b +
        s • Pi.single α (P.bondVector r b β) + t • Pi.single γ (P.bondVector r b δ))) := by
    intro s t
    have h1 : ((r, 1) + s • strain α β + t • strain γ δ : Config N × Deformation) =
        (r, 1 + s • Matrix.single α β (1 : ℝ) + t • Matrix.single γ δ (1 : ℝ)) := by
      simp [strain]
    rw [h1, PairModel.energy]
    simp only [deform_bond]
  have hp := fun b (hb : b ∈ P.bonds) => pair_deriv (hbond b hb) (hpot b hb)
    (Pi.single α (P.bondVector r b β)) (Pi.single γ (P.bondVector r b δ))
  refine secondDeriv_eq (D := fun s => 1 / 2 * ∑ b ∈ P.bonds,
    deriv (P.pot b.1 b.2.1) (len (P.bondVector r b + s • Pi.single α (P.bondVector r b β))) *
      ((P.bondVector r b + s • Pi.single α (P.bondVector r b β)) ⬝ᵥ
        Pi.single γ (P.bondVector r b δ) /
        len (P.bondVector r b + s • Pi.single α (P.bondVector r b β)))) ?_ ?_
  · have h1 := (Finset.eventually_all P.bonds).2 fun b hb => (hp b hb).1
    filter_upwards [h1] with s hs
    simp only [hE]
    exact (HasDerivAt.fun_sum fun b hb => hs b hb).const_mul _
  · refine ((HasDerivAt.fun_sum fun b hb => (hp b hb).2).const_mul (1 / 2 : ℝ)).congr_deriv ?_
    congr 1
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [dotProduct_single, bondWeight]
    by_cases h : α = γ
    · subst h; simp
    · simp [h, Ne.symm h]

theorem pair_prestress (P : PairModel N) (r : Config N) (V : ℝ)
    (hbond : ∀ b ∈ P.bonds, P.bondVector r b ≠ 0)
    (hpot : ∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector r b)))
    (β δ : Fin 3) :
    prestress P.energy r V β δ = V⁻¹ * (1 / 2 * ∑ b ∈ P.bonds,
      deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)) / len (P.bondVector r b) *
        (P.bondVector r b β * P.bondVector r b δ)) := by
  have hE : ∀ s : ℝ, P.energy ((r, 1) + s • strain β δ) =
      1 / 2 * ∑ b ∈ P.bonds, P.pot b.1 b.2.1 (len (P.bondVector r b +
        s • Pi.single β (P.bondVector r b δ))) := by
    intro s
    have h1 : ((r, 1) + s • strain β δ : Config N × Deformation) =
        (r, 1 + s • Matrix.single β δ (1 : ℝ)) := by
      simp [strain]
    rw [h1, PairModel.energy]
    simp only [deform_bond_one]
  rw [prestress]
  congr 1
  simp only [hE]
  have h : ∀ b ∈ P.bonds, HasDerivAt (fun s : ℝ => P.pot b.1 b.2.1 (len (P.bondVector r b +
      s • Pi.single β (P.bondVector r b δ)))) (deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)) /
        len (P.bondVector r b) * (P.bondVector r b β * P.bondVector r b δ)) 0 := by
    intro b hb
    have h1 : HasDerivAt (P.pot b.1 b.2.1) (deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)))
        (len (P.bondVector r b + (0 : ℝ) • Pi.single β (P.bondVector r b δ))) := by
      rw [zero_smul, add_zero]; exact ((hpot b hb).differentiableAt (by simp)).hasDerivAt
    refine (h1.comp 0 (hasDerivAt_len (hbond b hb) _)).congr_deriv ?_
    rw [dotProduct_single]
    ring
  exact ((HasDerivAt.fun_sum h).const_mul (1 / 2 : ℝ)).deriv

/-- **Lemma 2.4, central pair potentials.** Let the energy of a cell of volume `V > 0` be a finite
sum of central pair potentials over pairs of atoms and periodic copies at nonzero distance, each
twice continuously differentiable at the distance of its pair. If the cell has zero prestress, all
nine components, then the affine elastic constants do not change under any permutation of the four
indices. So `C_{ααββ} = C_{αβαβ}` for all axes `α, β`, in every cell. If the affine elastic
constants are those of an isotropic solid, this says `C₁₂^aff = C₄₄^aff`, and `Π_C^aff = 0` if
`C₄₄^aff ≠ 0`. -/
theorem lemma_2_4_pair {N : ℕ} (P : PairModel N) (r : Config N) (V : ℝ) (hV : 0 < V)
    (hbond : ∀ b ∈ P.bonds, P.bondVector r b ≠ 0)
    (hpot : ∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector r b)))
    (hzero : ∀ α β, prestress P.energy r V α β = 0) :
    (∀ (p : Equiv.Perm (Fin 4)) (i : Fin 4 → Fin 3),
      affineStiffness P.energy r V (i (p 0)) (i (p 1)) (i (p 2)) (i (p 3)) =
        affineStiffness P.energy r V (i 0) (i 1) (i 2) (i 3)) ∧
    (∀ α β, affineStiffness P.energy r V α α β β = affineStiffness P.energy r V α β α β) ∧
    (IsIsotropicSolid (affineStiffness P.energy r V) →
      c12 (affineStiffness P.energy r V) = c44 (affineStiffness P.energy r V) ∧
      (c44 (affineStiffness P.energy r V) ≠ 0 →
        cauchyPressure (affineStiffness P.energy r V) = 0)) := by
  have hz : ∀ β δ, ∑ b ∈ P.bonds, deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)) /
      len (P.bondVector r b) * (P.bondVector r b β * P.bondVector r b δ) = 0 := fun β δ => by
    have h := hzero β δ
    rw [pair_prestress P r V hbond hpot] at h
    simpa [hV.ne'] using h
  have hC : ∀ i : Fin 4 → Fin 3, affineStiffness P.energy r V (i 0) (i 1) (i 2) (i 3) =
      V⁻¹ * (1 / 2 * ∑ b ∈ P.bonds, bondWeight (P.pot b.1 b.2.1) (P.bondVector r b) *
        ∏ j, P.bondVector r b (i j)) := by
    intro i
    rw [affineStiffness, pair_secondDeriv P r hbond hpot, Finset.sum_add_distrib]
    have h0 : ∑ b ∈ P.bonds, deriv (P.pot b.1 b.2.1) (len (P.bondVector r b)) /
        len (P.bondVector r b) * (if i 0 = i 2 then P.bondVector r b (i 1) * P.bondVector r b (i 3)
          else 0) = 0 := by
      split_ifs
      · exact hz _ _
      · simp
    rw [h0, add_zero]
    congr 2
    exact Finset.sum_congr rfl fun b _ => by rw [Fin.prod_univ_four]; ring
  have hperm : ∀ (p : Equiv.Perm (Fin 4)) (i : Fin 4 → Fin 3),
      affineStiffness P.energy r V (i (p 0)) (i (p 1)) (i (p 2)) (i (p 3)) =
        affineStiffness P.energy r V (i 0) (i 1) (i 2) (i 3) := by
    intro p i
    rw [hC i, show affineStiffness P.energy r V (i (p 0)) (i (p 1)) (i (p 2)) (i (p 3)) = _ from
      hC (i ∘ p)]
    congr 2
    refine Finset.sum_congr rfl fun b _ => ?_
    congr 1
    exact Equiv.prod_comp p fun j => P.bondVector r b (i j)
  have h12 : ∀ α β, affineStiffness P.energy r V α α β β = affineStiffness P.energy r V α β α β := by
    intro α β
    exact hperm (Equiv.swap 1 2) ![α, β, α, β]
  refine ⟨hperm, h12, fun hiso => ?_⟩
  have h : c12 (affineStiffness P.energy r V) = c44 (affineStiffness P.energy r V) :=
    hiso.diag.2.2.1.symm.trans (h12 1 2)
  exact ⟨h, fun _ => by rw [cauchyPressure, h, sub_self, zero_div]⟩

end GlassSpectra
