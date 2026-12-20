#!/usr/bin/env python3
"""
Phase-1B Standalone MatterSim-v1 Independent Core-13 Glass-Former Suite
Runs MatterSim-v1.0.0-1M in a clean isolated environment (no mace/e3nn clash) across
all 13 spanning core glass formers (incl. all Novikov-Sokolov outliers: Pd40Ni40P20,
CaAl2O4, Ge2Sb2Te5, Ni80P20) with independent MatterSim melt-quench IS (M=2).

Includes ALL Hydrogen Deep Think v0.20 theoretical observables:
  - Exact Jacobian curl eta_curl = ||J - J^T||_F / ||J||_F
  - Bare mass-stripped stiffness H_ij AND dynamical matrix D_ij:
      Var(ln lambda_H), Var(ln w2_D), trimmed Lambda_DW_05, raw Lambda_DW, sk10/sk50, w10/w50, PR_low5
  - Static soft-mode Gruneisen parameter gamma_G_low = -0.5 * <d ln(lambda_k) / d ln(V)>_low (exact +-0.5% volume strain!)
  - Exact epsilon=1.5e-3 Born & relaxed K, G, f_na, K/G, and Cauchy pressure Pi_C = K/G - 5/3
  - Topological frustration: Z_bond, sigma_theta_deg, S_coord, and Peierls bond asymmetry delta_Peierls
"""
import os, sys, json, time, math, hashlib, subprocess, traceback
import numpy as np

CORE_13 = [
    {"id": "SiO2",        "cls": "covalent_oxide", "m_exp": 20.0, "KG_exp": 1.18, "Tm_K": 1996.0, "Tg_K": 1480.0, "rho": 2.20, "counts": {"Si": 36, "O": 72}},
    {"id": "GeO2",        "cls": "covalent_oxide", "m_exp": 20.0, "KG_exp": 1.30, "Tm_K": 1389.0, "Tg_K":  810.0, "rho": 3.65, "counts": {"Ge": 36, "O": 72}},
    {"id": "BeF2",        "cls": "ionic_halide",   "m_exp": 24.0, "KG_exp": 1.09, "Tm_K":  828.0, "Tg_K":  598.0, "rho": 1.99, "counts": {"Be": 36, "F": 72}},
    {"id": "ZnCl2",       "cls": "ionic_halide",   "m_exp": 30.0, "KG_exp": 1.85, "Tm_K":  591.0, "Tg_K":  375.0, "rho": 2.72, "counts": {"Zn": 36, "Cl": 72}},
    {"id": "GeSe2",       "cls": "chalcogenide",   "m_exp": 31.0, "KG_exp": 1.94, "Tm_K": 1013.0, "Tg_K":  670.0, "rho": 4.16, "counts": {"Ge": 36, "Se": 72}},
    {"id": "B2O3",        "cls": "covalent_oxide", "m_exp": 32.0, "KG_exp": 1.96, "Tm_K":  723.0, "Tg_K":  554.0, "rho": 1.83, "counts": {"B":  44, "O": 66}},
    {"id": "As2Se3",      "cls": "chalcogenide",   "m_exp": 40.0, "KG_exp": 2.02, "Tm_K":  650.0, "Tg_K":  455.0, "rho": 4.62, "counts": {"As": 44, "Se": 66}},
    {"id": "Pd40Ni40P20", "cls": "metallic",       "m_exp": 41.0, "KG_exp": 4.86, "Tm_K":  970.0, "Tg_K":  580.0, "rho": 9.40, "counts": {"Pd": 44, "Ni": 44, "P": 22}},
    {"id": "Na2Si2O5",    "cls": "modified_oxide", "m_exp": 45.0, "KG_exp": 1.54, "Tm_K": 1147.0, "Tg_K":  735.0, "rho": 2.49, "counts": {"Na": 24, "Si": 24, "O": 60}},
    {"id": "Cu50Zr50",    "cls": "metallic",       "m_exp": 62.0, "KG_exp": 3.32, "Tm_K": 1226.0, "Tg_K":  670.0, "rho": 7.33, "counts": {"Cu": 54, "Zr": 54}},
    {"id": "Ni80P20",     "cls": "metallic",       "m_exp": 68.0, "KG_exp": 4.80, "Tm_K": 1153.0, "Tg_K":  618.0, "rho": 8.02, "counts": {"Ni": 88, "P": 22}},
    {"id": "CaAl2O4",     "cls": "modified_oxide", "m_exp": 73.0, "KG_exp": 2.05, "Tm_K": 1878.0, "Tg_K": 1178.0, "rho": 2.91, "counts": {"Ca": 16, "Al": 32, "O": 64}},
    {"id": "Ge2Sb2Te5",   "cls": "phase_change",   "m_exp": 90.0, "KG_exp": 2.41, "Tm_K":  889.0, "Tg_K":  423.0, "rho": 6.10, "counts": {"Ge": 24, "Sb": 24, "Te": 60}},
]

def setup():
    print("[setup] Installing ase, scipy, mattersim...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "scipy", "mattersim"])

setup()

import torch
from scipy import stats
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE
from mattersim.forcefield import MatterSimCalculator

def build_initial_box(mat, seed):
    rng = np.random.default_rng(seed)
    syms = []
    tot_mass = 0.0
    for el, cnt in mat["counts"].items():
        syms.extend([el] * cnt)
        tot_mass += cnt * atomic_masses[atomic_numbers[el]]
    N = len(syms)
    V_A3 = tot_mass * 1.6605390666 / mat["rho"]
    L = V_A3 ** (1.0 / 3.0)
    n_side = int(math.ceil(N ** (1.0 / 3.0)))
    sp = L / n_side
    coords = []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(coords) < N:
                    coords.append([(ix + 0.5)*sp, (iy + 0.5)*sp, (iz + 0.5)*sp])
    coords = np.array(coords, dtype=np.float64) + rng.uniform(-0.15*sp, 0.15*sp, size=(N, 3))
    perm = rng.permutation(N)
    syms = [syms[i] for i in perm]
    atoms = Atoms(symbols=syms, positions=coords, cell=[L, L, L], pbc=True)
    atoms.wrap()
    return atoms

def compute_hessian(atoms, calc, delta=0.005):
    N = len(atoms)
    dim = 3 * N
    J = np.zeros((dim, dim), dtype=np.float64)
    pos0 = atoms.get_positions().copy()
    atoms.calc = calc
    for i in range(N):
        for c in range(3):
            a = 3 * i + c
            pp = pos0.copy(); pp[i, c] += delta
            atoms.set_positions(pp)
            fp = atoms.get_forces().ravel()
            pm = pos0.copy(); pm[i, c] -= delta
            atoms.set_positions(pm)
            fm = atoms.get_forces().ravel()
            J[a, :] = -(fp - fm) / (2.0 * delta)
    atoms.set_positions(pos0)
    return J

def spectral_metrics(M_sym, N):
    evals, evecs = np.linalg.eigh(M_sym)
    pos_all = evals[evals > 0]
    med = float(np.median(pos_all)) if len(pos_all) > 0 else 1.0
    pos_mask = evals > 1e-4 * med
    n_neg = int(np.sum(evals < -1e-3 * med))
    lam = evals[pos_mask]
    V = evecs[:, pos_mask]
    s = np.sqrt(lam)
    s10, s25, s50, s75 = np.percentile(s, [10, 25, 50, 75])
    # Soft-mode-safe logarithmic spectral variance Var(ln lambda)
    var_ln = float(np.var(np.log(lam)))
    # Raw & trimmed Lambda_DW (q=0.05 trims bottom 5% QLM tail)
    lam_dw = float(np.mean(1.0 / lam) * np.mean(lam))
    i05 = max(1, int(0.05 * len(lam)))
    lam_t = lam[i05:]
    lam_dw_05 = float(np.mean(1.0 / lam_t) * np.mean(lam_t))
    n_low = max(5, int(0.05 * len(lam)))
    pr_low5 = float(np.mean([1.0 / (N * np.sum(np.sum(V[:, m].reshape(N, 3)**2, axis=1)**2)) for m in range(n_low)]))
    return dict(
        n_neg=n_neg, s10_s50=float(s10/s50), s25_s75=float(s25/s75),
        var_ln=var_ln, lam_dw=lam_dw, lam_dw_05=lam_dw_05,
        mean_lam=float(np.mean(lam)), pr_low5=pr_low5,
        low_vecs=V[:, :max(10, int(0.10*len(lam)))], low_lams=lam[:max(10, int(0.10*len(lam)))]
    )

def analyze_material(mat, calc, n_snaps=2):
    snap_rows = []
    for s_i in range(n_snaps):
        t0 = time.time()
        seed = 6000 + int(hashlib.md5(mat["id"].encode()).hexdigest()[:6], 16) % 10000 + s_i * 101
        atoms = build_initial_box(mat, seed)
        atoms.calc = calc
        FIRE(atoms, logfile=None).run(fmax=0.5, steps=40)
        T_melt = min(max(2.2 * mat["Tm_K"], 1800.0), 3600.0)
        T_mid  = max(1.2 * mat["Tg_K"], 600.0)
        rng = np.random.default_rng(seed + 1)
        MaxwellBoltzmannDistribution(atoms, temperature_K=T_melt, rng=rng)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_melt, friction=0.02/units.fs, rng=rng).run(800)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_mid,  friction=0.05/units.fs, rng=rng).run(450)
        atoms.wrap()
        FIRE(atoms, logfile=None).run(fmax=0.015, steps=220)
        fmax_final = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        U0 = float(atoms.get_potential_energy())
        N = len(atoms)
        V0 = float(atoms.get_volume())
        masses = atoms.get_masses()

        # 1. Exact 3N x 3N Jacobian
        J = compute_hessian(atoms, calc, delta=0.005)
        J_sym = 0.5 * (J + J.T)
        eta_curl = float(np.linalg.norm(0.5*(J - J.T)) / (np.linalg.norm(J) + 1e-12))

        # 2. Bare stiffness H_ij & Dynamical D_ij
        mH = spectral_metrics(J_sym, N)
        inv_sm = 1.0 / np.sqrt(np.repeat(masses, 3))
        D = J_sym * np.outer(inv_sm, inv_sm)
        D = 0.5 * (D + D.T)
        mD = spectral_metrics(D, N)

        # 3. Static Soft-Mode Gruneisen parameter gamma_G_low via directional +-0.5% volume strain!
        # Exact rayleigh quotient change d(lambda_k)/d(ln V) along the 15 lowest bare stiffness modes (fast: only 15 modes!)
        eps_v = 0.005  # dlnV = 3 * eps_v = 0.015
        cell0 = atoms.get_cell().array.copy()
        a_vp = atoms.copy(); a_vp.set_cell(cell0 * math.exp(eps_v), scale_atoms=True); a_vp.calc = calc
        FIRE(a_vp, logfile=None).run(fmax=0.02, steps=60)
        a_vm = atoms.copy(); a_vm.set_cell(cell0 * math.exp(-eps_v), scale_atoms=True); a_vm.calc = calc
        FIRE(a_vm, logfile=None).run(fmax=0.02, steps=60)
        # Measure mode curvature change along low_vecs[:12] via 2nd-order finite diff along each mode!
        gammas = []
        d_amp = 0.01
        p_vp0 = a_vp.get_positions().copy()
        p_vm0 = a_vm.get_positions().copy()
        U_vp0 = float(a_vp.get_potential_energy())
        U_vm0 = float(a_vm.get_potential_energy())
        for k in range(min(12, mH["low_vecs"].shape[1])):
            vk = mH["low_vecs"][:, k].reshape(N, 3)
            # Curvature k_p at +V and k_m at -V via (U(+d) + U(-d) - 2 U0) / d^2
            a_vp.set_positions(p_vp0 + d_amp * vk); up1 = float(a_vp.get_potential_energy())
            a_vp.set_positions(p_vp0 - d_amp * vk); um1 = float(a_vp.get_potential_energy())
            kp = (up1 + um1 - 2.0 * U_vp0) / (d_amp ** 2)
            a_vm.set_positions(p_vm0 + d_amp * vk); up2 = float(a_vm.get_potential_energy())
            a_vm.set_positions(p_vm0 - d_amp * vk); um2 = float(a_vm.get_potential_energy())
            km = (up2 + um2 - 2.0 * U_vm0) / (d_amp ** 2)
            if kp > 1e-4 and km > 1e-4:
                dln_lam = math.log(kp / km)
                dln_V = 6.0 * eps_v
                gammas.append(-0.5 * dln_lam / dln_V)
        gamma_G_low = float(np.median(gammas)) if gammas else float("nan")

        # 4. Born & relaxed elastic moduli (eps=1.5e-3) + Cauchy pressure Pi_C = K/G - 5/3
        eps_s = 1.5e-3
        def eval_strain(scales, relax=False):
            a2 = atoms.copy()
            a2.set_cell(cell0 * np.array(scales)[:, None], scale_atoms=True)
            a2.calc = calc
            if relax:
                FIRE(a2, logfile=None).run(fmax=0.015, steps=80)
            return float(a2.get_potential_energy())
        conv = 160.2176634
        K_born = ((eval_strain([math.exp(eps_s)]*3, False) + eval_strain([math.exp(-eps_s)]*3, False) - 2.0*U0) / (9.0*V0*eps_s**2)) * conv
        K_rel  = ((eval_strain([math.exp(eps_s)]*3, True)  + eval_strain([math.exp(-eps_s)]*3, True)  - 2.0*U0) / (9.0*V0*eps_s**2)) * conv
        Gb_l, Gr_l = [], []
        for (ax1, ax2) in [(0,1),(1,2),(2,0)]:
            sp = [1.0,1.0,1.0]; sp[ax1]=math.exp(eps_s); sp[ax2]=math.exp(-eps_s)
            sm = [1.0,1.0,1.0]; sm[ax1]=math.exp(-eps_s); sm[ax2]=math.exp(eps_s)
            Gb_l.append(((eval_strain(sp, False) + eval_strain(sm, False) - 2.0*U0) / (4.0*V0*eps_s**2)) * conv)
            Gr_l.append(((eval_strain(sp, True)  + eval_strain(sm, True)  - 2.0*U0) / (4.0*V0*eps_s**2)) * conv)
        G_born = float(np.mean(Gb_l))
        G_rel = float(np.mean(Gr_l))
        f_na = float((G_born - G_rel) / (abs(G_born) + 1e-9))
        KG_rel = float(K_rel / max(G_rel, 0.5))
        Pi_C = float(KG_rel - 5.0 / 3.0)

        # 5. Topological bond frustration + Peierls bond-length asymmetry delta_Peierls
        nums = atoms.get_atomic_numbers()
        rc_pair = 1.30 * (covalent_radii[nums][:, None] + covalent_radii[nums][None, :])
        box = np.diag(cell0)
        pos0 = atoms.get_positions()
        diff = pos0[None, :, :] - pos0[:, None, :]
        diff -= box[None, None, :] * np.round(diff / box[None, None, :])
        dists = np.linalg.norm(diff, axis=-1)
        bmask = (dists > 0.5) & (dists <= rc_pair)
        z_arr = bmask.sum(axis=1)
        Z_bond = float(np.mean(z_arr))
        _, cnts = np.unique(z_arr, return_counts=True)
        pz = cnts / float(N)
        S_coord = float(-np.sum(pz * np.log(pz + 1e-15)))
        angles = []
        peierls_vals = []
        for i in range(N):
            nbrs = np.where(bmask[i])[0]
            if len(nbrs) >= 2:
                vecs = diff[i, nbrs] / dists[i, nbrs, None]
                cm = np.clip(vecs @ vecs.T, -1.0, 1.0)
                iu = np.triu_indices(len(nbrs), 1)
                angles.extend(np.degrees(np.arccos(cm[iu])))
                # Peierls asymmetry: sorted bond lengths within wider 1.50x covalent shell (short vs long)
            wide_nbrs = np.where((dists[i] > 0.5) & (dists[i] <= 1.50 * (covalent_radii[nums[i]] + covalent_radii[nums])))[0]
            if len(wide_nbrs) >= 4:
                ds = np.sort(dists[i, wide_nbrs])
                half = len(ds) // 2
                r_short = float(np.mean(ds[:half]))
                r_long  = float(np.mean(ds[half:2*half]))
                peierls_vals.append((r_long - r_short) / (r_long + r_short + 1e-9))
        sigma_theta = float(np.std(angles)) if angles else 0.0
        delta_peierls = float(np.mean(peierls_vals)) if peierls_vals else 0.0

        snap_rows.append(dict(
            fmax=round(fmax_final, 5), elapsed_s=round(time.time()-t0, 1),
            eta_curl=round(eta_curl, 6), n_neg_H=mH["n_neg"],
            sk10_sk50=round(mH["s10_s50"], 5), var_ln_H=round(mH["var_ln"], 5),
            lambda_dw_H=round(mH["lam_dw"], 4), lambda_dw_H05=round(mH["lam_dw_05"], 4),
            mean_kappa=round(mH["mean_lam"], 4), pr_H=round(mH["pr_low5"], 4),
            w10_w50=round(mD["s10_s50"], 5), var_ln_D=round(mD["var_ln"], 5),
            lambda_dw_D=round(mD["lam_dw"], 4), lambda_dw_D05=round(mD["lam_dw_05"], 4),
            pr_D=round(mD["pr_low5"], 4),
            gamma_G_low=round(gamma_G_low, 4) if not math.isnan(gamma_G_low) else None,
            K_rel=round(K_rel, 3), G_rel=round(G_rel, 3), G_born=round(G_born, 3),
            f_na=round(f_na, 4), KG_rel=round(KG_rel, 4), Pi_C=round(Pi_C, 4),
            Z_bond=round(Z_bond, 4), S_coord=round(S_coord, 4),
            sigma_theta=round(sigma_theta, 3), delta_peierls=round(delta_peierls, 5),
            angSD_over_LamH=round(sigma_theta / max(mH["lam_dw"], 1e-6), 4),
            angSD_over_VarLnH=round(sigma_theta / max(mH["var_ln"], 1e-6), 4),
        ))
    avg = {"id": mat["id"], "cls": mat["cls"], "m_exp": mat["m_exp"], "KG_exp": mat["KG_exp"], "n_snaps": len(snap_rows)}
    for k in snap_rows[0]:
        vals = [d[k] for d in snap_rows if d[k] is not None]
        avg[k] = round(float(np.mean(vals)), 5) if vals else None
    print(f"[MatterSim] {mat['id']:12s} (m={mat['m_exp']:4.0f}) | curl={avg['eta_curl']:.5f} | varLnH={avg['var_ln_H']:.3f} | sk10/50={avg['sk10_sk50']:.3f} | sigTh={avg['sigma_theta']:.1f} | dPeierls={avg['delta_peierls']:.3f} | gamG={avg['gamma_G_low']} | PiC={avg['Pi_C']:+.2f} | ang/varLnH={avg['angSD_over_VarLnH']:.2f}", flush=True)
    return avg

def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev=='cuda' else 'CPU'})", flush=True)
    calc = MatterSimCalculator(load_path="MatterSim-v1.0.0-1M.pth", device=dev)
    rows = []
    for mat in CORE_13:
        try:
            rows.append(analyze_material(mat, calc, n_snaps=2))
        except Exception as e:
            print(f"[ERROR] {mat['id']}: {e}", flush=True)
            traceback.print_exc()

    m_arr = np.array([r["m_exp"] for r in rows])
    corrs = {}
    for k in ["sk10_sk50", "w10_w50", "var_ln_H", "var_ln_D", "lambda_dw_H", "lambda_dw_H05", "lambda_dw_D05",
              "sigma_theta", "delta_peierls", "gamma_G_low", "KG_rel", "Pi_C", "f_na", "angSD_over_LamH", "angSD_over_VarLnH", "Z_bond"]:
        valid = [(r[k], r["m_exp"]) for r in rows if r.get(k) is not None]
        if len(valid) < 5:
            continue
        xv = np.array([p[0] for p in valid]); mv = np.array([p[1] for p in valid])
        sp = stats.spearmanr(xv, mv); pe = stats.pearsonr(xv, mv)
        corrs[k] = {"rho": round(float(sp.statistic), 4), "p_rho": float(f"{sp.pvalue:.3e}"), "r": round(float(pe.statistic), 4)}

    out = {"model": "MatterSim-v1.0.0-1M", "elapsed_s": round(time.time()-t0, 1), "n_materials": len(rows), "fragility_correlations": corrs, "results": rows}
    print("\n=== JSON_SUMMARY_START ===")
    print(json.dumps(out, indent=2))
    print("=== JSON_SUMMARY_END ===")

if __name__ == "__main__":
    main()
