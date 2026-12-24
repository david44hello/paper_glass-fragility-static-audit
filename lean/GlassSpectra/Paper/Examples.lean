/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
-/
module

public import GlassSpectra.Paper.NonAffine
public import GlassSpectra.Paper.PairPotential

/-!
# Examples in which all hypotheses hold together

Two atoms with an isotropic spring that couples to shear, and a simple cubic crystal with equal
spring constants for the first and the second neighbours.
-/

@[expose] public section

open Matrix Filter Topology

namespace GlassSpectra

section Spring

/-- The extension of the spring along the axis `α`, as a linear function of the state. -/
def extension (α : Fin 3) (x : Config 2 × Deformation) : ℝ :=
  x.1 (1, α) - x.1 (0, α) - if α = 0 then x.2 1 2 else 0

/-- The energy of the spring. -/
noncomputable def springEnergy : CellEnergy 2 := fun x => 1 / 2 * ∑ α, extension α x ^ 2

theorem springEnergy_plane (u v : Config 2 × Deformation) (s t : ℝ) :
    springEnergy (((0 : Config 2), (1 : Deformation)) + s • u + t • v) =
      1 / 2 * ∑ α, (s * extension α u + t * extension α v) ^ 2 := by
  unfold springEnergy
  congr 1
  refine Finset.sum_congr rfl fun α _ => ?_
  congr 1
  simp only [extension, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Pi.add_apply,
    Pi.smul_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Pi.zero_apply]
  split_ifs <;> simp <;> ring

theorem springEnergy_secondDeriv (u v : Config 2 × Deformation) :
    secondDeriv springEnergy ((0 : Config 2), (1 : Deformation)) u v =
      ∑ α, extension α u * extension α v := by
  refine secondDeriv_eq (D := fun s => s * ∑ α, extension α u * extension α v)
    (Eventually.of_forall fun s => ?_) ?_
  · simp only [springEnergy_plane]
    have h : ∀ α : Fin 3, HasDerivAt (fun t : ℝ => (s * extension α u + t * extension α v) ^ 2)
        (2 * (s * extension α u) * extension α v) 0 := fun α => by
      have h1 : HasDerivAt (fun t : ℝ => s * extension α u + t * extension α v)
          (extension α v) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (extension α v)).const_add
          (s * extension α u)
      simpa using h1.fun_pow 2
    refine ((HasDerivAt.fun_sum fun α _ => h α).const_mul (1 / 2 : ℝ)).congr_deriv ?_
    rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun α _ => by ring
  · simpa using (hasDerivAt_id (0 : ℝ)).mul_const (∑ α, extension α u * extension α v)

/-- The unit vector of the relative motion along the axis `k`. -/
noncomputable def springMode (k : Fin 3) : Config 2 := fun a =>
  if a.2 = k then (if a.1 = 1 then (√2)⁻¹ else -(√2)⁻¹) else 0

theorem sqrt_two_inv_sq : (√2 : ℝ)⁻¹ * (√2)⁻¹ = 1 / 2 := by
  rw [← mul_inv, Real.mul_self_sqrt (by norm_num)]; norm_num

theorem springHessian (a b : Coord 2) :
    hessian springEnergy 0 a b =
      if a.2 = b.2 then (if a.1 = b.1 then 1 else -1) else 0 := by
  rw [hessian, Matrix.of_apply, springEnergy_secondDeriv]
  obtain ⟨i, α⟩ := a
  obtain ⟨j, β⟩ := b
  fin_cases i <;> fin_cases j <;> fin_cases α <;> fin_cases β <;>
    simp [extension, move, Pi.single_apply]

theorem springForce : forceResponse springEnergy 0 1 2 = √2 • springMode 0 := by
  funext a
  rw [forceResponse, springEnergy_secondDeriv]
  obtain ⟨i, α⟩ := a
  have h : (√2 : ℝ) ≠ 0 := by positivity
  fin_cases i <;> fin_cases α <;>
    simp [extension, move, strain, springMode, Pi.single_apply, h]

/-- The conditions on a stable minimum can hold together: there is an energy of two atoms that meets
all of them and has `G_NA = 1 / V` for every volume `V > 0`. The proof takes an isotropic spring
that couples to the shear. -/
theorem stableMinimum_exists : ∃ (U : CellEnergy 2) (lam : Fin (3 * 2 - 3) → ℝ)
    (e : Fin (3 * 2 - 3) → Config 2), StableMinimum U 0 lam e ∧
      ∀ V : ℝ, 0 < V → c44 (nonaffineStiffness U 0 V) = V⁻¹ := by
  have horth : ∀ j k : Fin 3, springMode j ⬝ᵥ springMode k = if j = k then 1 else 0 := by
    intro j k
    have h := sqrt_two_inv_sq
    fin_cases j <;> fin_cases k <;>
      simp [springMode, dotProduct, Fintype.sum_prod_type] <;> linarith
  have hspec : StableSpectrum (hessian springEnergy 0)
      (fun _ : Fin 3 => 2) springMode := by
    refine ⟨?_, ?_, horth, ?_, ?_, fun _ => two_pos⟩
    · ext a b
      rw [transpose_apply, springHessian, springHessian]
      simp only [eq_comm]
    · intro β
      funext a
      simp only [mulVec, dotProduct, springHessian, Fintype.sum_prod_type, translation]
      obtain ⟨i, α⟩ := a
      fin_cases i <;> fin_cases α <;> fin_cases β <;> simp
    · intro k β
      fin_cases k <;> fin_cases β <;>
        simp [springMode, translation, dotProduct, Fintype.sum_prod_type]
    · intro k
      funext a
      simp only [mulVec, dotProduct, springHessian, Fintype.sum_prod_type]
      obtain ⟨i, α⟩ := a
      fin_cases i <;> fin_cases α <;> fin_cases k <;>
        simp [springMode] <;> ring
  refine ⟨springEnergy, fun _ => 2, springMode, ⟨fun u v => ?_, fun a => ?_, hspec⟩, fun V _ => ?_⟩
  · simp only [springEnergy_plane]
    fun_prop
  · have h : ∀ s : ℝ, springEnergy (((0 : Config 2), (1 : Deformation)) + s • move a) =
        s ^ 2 * springEnergy (((0 : Config 2), (1 : Deformation)) + (1 : ℝ) • move a) := fun s => by
      have h1 := springEnergy_plane (move a) 0 s 0
      have h2 := springEnergy_plane (move a) 0 1 0
      simp only [smul_zero, add_zero, zero_mul, one_mul] at h1 h2
      rw [h1, h2, Fin.sum_univ_three, Fin.sum_univ_three]
      ring
    rw [show (fun s : ℝ => springEnergy (((0 : Config 2), (1 : Deformation)) + s • move a)) = _ from
      funext h]
    have h1 : HasDerivAt (fun s : ℝ => s ^ 2) 0 0 := by simpa using hasDerivAt_pow 2 (0 : ℝ)
    exact (h1.mul_const _).congr_deriv (zero_mul _)
  · rw [c44, nonaffineStiffness, StableSpectrum.form two_pos hspec, springForce]
    have h : (√2 : ℝ) * √2 = 2 := Real.mul_self_sqrt (by norm_num)
    simp only [dotProduct_smul, horth, smul_eq_mul]
    have h1 : ∀ x : Fin (3 * 2 - 3), (√2 * if x = 0 then 1 else 0) ^ 2 / 2 =
        if x = 0 then (1 : ℝ) else 0 := fun x => by
      split_ifs
      · rw [mul_one, sq, h]; norm_num
      · simp
    simp only [h1]
    simp

end Spring

section Cubic

theorem ite_symm_eq (i j : Fin 3) : (if i = j then (1 : ℝ) else 0) = if j = i then 1 else 0 := by
  simp only [eq_comm]

/-- The tensor `a δ δ + b (δ δ + δ δ)` belongs to an isotropic solid. -/
theorem isIsotropicSolid_of_lame (a b : ℝ) : IsIsotropicSolid fun i j k l =>
    a * ((if i = j then 1 else 0) * (if k = l then 1 else 0)) +
      b * ((if i = k then 1 else 0) * (if j = l then 1 else 0) +
        (if i = l then 1 else 0) * (if j = k then 1 else 0)) := by
  refine ⟨fun i j k l => ?_, fun i j k l => ?_, fun i j k l => ?_, fun Q hQ i j k l => ?_⟩
  · simp only [ite_symm_eq j i]; ring
  · simp only [ite_symm_eq l k]; ring
  · simp only [ite_symm_eq k i, ite_symm_eq l j, ite_symm_eq k j, ite_symm_eq l i]; ring
  · have h : ∀ i j, ∑ c, Q i c * Q j c = if i = j then 1 else 0 := fun i j => by
      have h1 := (Matrix.mem_orthogonalGroup_iff _ _).1 (Matrix.mem_specialOrthogonalGroup_iff.1 hQ).1
      have h2 := congrFun (congrFun h1 i) j
      simpa [Matrix.mul_apply, Matrix.one_apply] using h2
    rw [← h i j, ← h k l, ← h i k, ← h j l, ← h i l, ← h j k]
    simp only [Fin.sum_univ_three]
    simp
    ring

/-- The first and the second neighbours in the simple cubic lattice. -/
def cubicShell : Finset (Fin 3 → ℤ) :=
  (Fintype.piFinset fun _ => ({-1, 0, 1} : Finset ℤ)).filter
    fun n => n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 ∨ n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 2

theorem cubicShell_sum (i j k l : Fin 3) :
    ∑ n ∈ cubicShell, (if n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 then 2 else 1) *
      (n i * n j * (n k * n l)) = (4 : ℤ) * ((if i = j then 1 else 0) * (if k = l then 1 else 0)) +
        4 * ((if i = k then 1 else 0) * (if j = l then 1 else 0) +
          (if i = l then 1 else 0) * (if j = k then 1 else 0)) := by
  revert i j k l
  decide +kernel

/-- A pair potential with two wells of the same curvature, at the distances `1` and `√2`. -/
noncomputable def twoWells (y : ℝ) : ℝ := (y - 1) ^ 2 * (y - √2) ^ 2

/-- One atom per cell of the simple cubic lattice, with springs to 6 first and 12 second
neighbours. -/
noncomputable def cubicModel : PairModel 1 where
  cell := 1
  bonds := cubicShell.map ⟨fun n => (0, 0, n), fun _ _ h => by simpa using h⟩
  pot := fun _ _ => twoWells

theorem twoWells_deriv (y : ℝ) : deriv twoWells y =
    2 * (y - 1) * (y - √2) ^ 2 + (y - 1) ^ 2 * (2 * (y - √2)) := by
  have h1 : HasDerivAt (fun y : ℝ => (y - 1) ^ 2) (2 * (y - 1)) y := by
    simpa using ((hasDerivAt_id y).sub_const 1).fun_pow 2
  have h2 : HasDerivAt (fun y : ℝ => (y - √2) ^ 2) (2 * (y - √2)) y := by
    simpa using ((hasDerivAt_id y).sub_const √2).fun_pow 2
  exact (h1.fun_mul h2).deriv

theorem twoWells_deriv2 (y : ℝ) : deriv (deriv twoWells) y =
    2 * (y - √2) ^ 2 + 8 * (y - 1) * (y - √2) + 2 * (y - 1) ^ 2 := by
  have h0 : deriv twoWells = fun y => 2 * (y - 1) * (y - √2) ^ 2 + (y - 1) ^ 2 * (2 * (y - √2)) :=
    funext twoWells_deriv
  have h1 : HasDerivAt (fun y : ℝ => (y - 1) ^ 2) (2 * (y - 1)) y := by
    simpa using ((hasDerivAt_id y).sub_const 1).fun_pow 2
  have h2 : HasDerivAt (fun y : ℝ => (y - √2) ^ 2) (2 * (y - √2)) y := by
    simpa using ((hasDerivAt_id y).sub_const √2).fun_pow 2
  have h3 : HasDerivAt (fun y : ℝ => 2 * (y - 1)) 2 y := by
    simpa using ((hasDerivAt_id y).sub_const 1).const_mul 2
  have h4 : HasDerivAt (fun y : ℝ => 2 * (y - √2)) 2 y := by
    simpa using ((hasDerivAt_id y).sub_const √2).const_mul 2
  rw [h0, ((h3.fun_mul h2).fun_add (h1.fun_mul h4)).deriv]
  ring

theorem cubic_bondVector (n : Fin 3 → ℤ) :
    cubicModel.bondVector 0 (0, 0, n) = fun α => (n α : ℝ) := by
  funext α
  simp [PairModel.bondVector, cubicModel, Matrix.one_apply]

theorem cubic_len {n : Fin 3 → ℤ} (hn : n ∈ cubicShell) :
    (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 ∧ len (fun α => (n α : ℝ)) = 1) ∨
      (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 2 ∧ len (fun α => (n α : ℝ)) = √2) := by
  have h1 : len (fun α => (n α : ℝ)) = √((n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 : ℤ) : ℝ) := by
    rw [len, Fin.sum_univ_three]; push_cast; rfl
  rcases (Finset.mem_filter.1 hn).2 with h | h
  · exact Or.inl ⟨h, by rw [h1, h]; simp⟩
  · exact Or.inr ⟨h, by rw [h1, h]; simp⟩

/-- The conditions on pair potentials can hold together: there is a pair model with one atom in the
cell that meets all of them with `V = 1` and has isotropic affine elastic constants with
`C₄₄^aff > 0`. The proof takes a simple cubic crystal of unit volume with springs of equal strength,
at rest, to the first and the second neighbours. -/
theorem pairModel_exists : ∃ P : PairModel 1, (∀ b ∈ P.bonds, P.bondVector 0 b ≠ 0) ∧
    (∀ b ∈ P.bonds, ContDiffAt ℝ 2 (P.pot b.1 b.2.1) (len (P.bondVector 0 b))) ∧
    (∀ α β, prestress P.energy 0 1 α β = 0) ∧ IsIsotropicSolid (affineStiffness P.energy 0 1) ∧
    0 < c44 (affineStiffness P.energy 0 1) := by
  have h2 : (√2 : ℝ) * √2 = 2 := Real.mul_self_sqrt (by norm_num)
  have h20 : (√2 : ℝ) ≠ 0 := by positivity
  have h21 : (1 : ℝ) < √2 := by
    rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hbond : ∀ b ∈ cubicModel.bonds, cubicModel.bondVector 0 b ≠ 0 := by
    intro b hb h
    obtain ⟨n, hn, rfl⟩ := Finset.mem_map.1 hb
    have h3 : len (cubicModel.bondVector 0 (0, 0, n)) = 0 := by
      have : cubicModel.bondVector 0 (0, 0, n) = 0 := h
      rw [this]; simp [len]
    rw [cubic_bondVector] at h3
    rcases cubic_len hn with h4 | h4
    · rw [h4.2] at h3; exact one_ne_zero h3
    · rw [h4.2] at h3; exact h20 h3
  have hpot : ∀ b ∈ cubicModel.bonds,
      ContDiffAt ℝ 2 (cubicModel.pot b.1 b.2.1) (len (cubicModel.bondVector 0 b)) := by
    intro b _
    have : ContDiff ℝ 2 twoWells := by unfold twoWells; fun_prop
    exact this.contDiffAt
  have hd0 : ∀ n ∈ cubicShell, deriv twoWells (len fun α => (n α : ℝ)) = 0 := by
    intro n hn
    rcases cubic_len hn with h | h <;> rw [h.2, twoWells_deriv] <;> ring
  have hzero : ∀ α β, prestress cubicModel.energy 0 1 α β = 0 := by
    intro α β
    rw [pair_prestress _ _ _ hbond hpot, Finset.sum_eq_zero, mul_zero, mul_zero]
    intro b hb
    obtain ⟨n, hn, rfl⟩ := Finset.mem_map.1 hb
    change deriv twoWells (len (cubicModel.bondVector 0 (0, 0, n))) /
      len (cubicModel.bondVector 0 (0, 0, n)) * _ = 0
    rw [cubic_bondVector, hd0 n hn, zero_div, zero_mul]
  have hC : affineStiffness cubicModel.energy 0 1 = fun i j k l =>
      2 * (√2 - 1) ^ 2 * ((if i = j then 1 else 0) * (if k = l then 1 else 0)) +
        2 * (√2 - 1) ^ 2 * ((if i = k then 1 else 0) * (if j = l then 1 else 0) +
          (if i = l then 1 else 0) * (if j = k then 1 else 0)) := by
    funext i j k l
    rw [affineStiffness, pair_secondDeriv _ _ hbond hpot]
    have hsum : ∑ b ∈ cubicModel.bonds, (bondWeight (cubicModel.pot b.1 b.2.1)
        (cubicModel.bondVector 0 b) * (cubicModel.bondVector 0 b i * cubicModel.bondVector 0 b j) *
        (cubicModel.bondVector 0 b k * cubicModel.bondVector 0 b l) +
        deriv (cubicModel.pot b.1 b.2.1) (len (cubicModel.bondVector 0 b)) /
          len (cubicModel.bondVector 0 b) * (if i = k then cubicModel.bondVector 0 b j *
            cubicModel.bondVector 0 b l else 0)) =
        ∑ n ∈ cubicShell, (√2 - 1) ^ 2 * (((if n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 then 2 else 1) *
          (n i * n j * (n k * n l)) : ℤ) : ℝ) := by
      rw [show cubicModel.bonds = cubicShell.map ⟨fun n => (0, 0, n), fun _ _ h => by simpa using h⟩
        from rfl, Finset.sum_map]
      refine Finset.sum_congr rfl fun n hn => ?_
      change bondWeight twoWells (cubicModel.bondVector 0 (0, 0, n)) *
        (cubicModel.bondVector 0 (0, 0, n) i * cubicModel.bondVector 0 (0, 0, n) j) *
        (cubicModel.bondVector 0 (0, 0, n) k * cubicModel.bondVector 0 (0, 0, n) l) +
        deriv twoWells (len (cubicModel.bondVector 0 (0, 0, n))) /
          len (cubicModel.bondVector 0 (0, 0, n)) * (if i = k then
            cubicModel.bondVector 0 (0, 0, n) j * cubicModel.bondVector 0 (0, 0, n) l else 0) = _
      rw [cubic_bondVector, bondWeight, hd0 n hn, twoWells_deriv2]
      rcases cubic_len hn with h | h
      · rw [h.2, h.1]
        push_cast
        simp
        ring
      · rw [h.2, h.1]
        push_cast
        have h6 : (√2 : ℝ) ^ 2 = 2 := by rw [sq, h2]
        simp [h6]
        ring
    rw [hsum, ← Finset.mul_sum, ← Int.cast_sum, cubicShell_sum]
    push_cast
    ring
  refine ⟨cubicModel, hbond, hpot, hzero, hC ▸ isIsotropicSolid_of_lame _ _, ?_⟩
  rw [hC, c44]
  have : 0 < (√2 - 1) ^ 2 := pow_pos (by linarith) 2
  simp
  linarith

end Cubic

end GlassSpectra
