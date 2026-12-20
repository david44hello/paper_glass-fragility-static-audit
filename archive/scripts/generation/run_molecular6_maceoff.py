#!/usr/bin/env python3
"""run_molecular6_maceoff.py — GLASS Tier-2 Molecular Glass-Former Extension (6 organic liquids via MACE-OFF23).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MOLECULES = [
    {"id": "Glycerol", "smiles": "OCC(O)CO", "m_exp": 53.0, "Tg_K": 190.0, "Tm_K": 291.0, "rho": 1.26, "n_mol": 18, "mw": 92.09},
    {"id": "Salol", "smiles": "O=C(Oc1ccccc1)c2ccccc2O", "m_exp": 76.0, "Tg_K": 220.0, "Tm_K": 315.0, "rho": 1.25, "n_mol": 12, "mw": 214.22},
    {"id": "OTP", "smiles": "c1ccc(cc1)c2ccccc2c3ccccc3", "m_exp": 81.0, "Tg_K": 246.0, "Tm_K": 329.0, "rho": 1.11, "n_mol": 10, "mw": 230.30},
    {"id": "mToluidine", "smiles": "Cc1cccc(N)c1", "m_exp": 98.0, "Tg_K": 187.0, "Tm_K": 243.0, "rho": 0.99, "n_mol": 16, "mw": 107.15},
    {"id": "PropyleneCarb", "smiles": "CC1COC(=O)O1", "m_exp": 104.0, "Tg_K": 159.0, "Tm_K": 224.0, "rho": 1.20, "n_mol": 18, "mw": 102.09},
    {"id": "DSorbitol", "smiles": "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", "m_exp": 107.0, "Tg_K": 268.0, "Tm_K": 368.0, "rho": 1.49, "n_mol": 12, "mw": 182.17},
]

AVOGADRO = 6.02214076e23


def build_rigid_tr_basis(coords: np.ndarray, masses: np.ndarray, mol_ids: np.ndarray) -> np.ndarray:
    """Build exact orthonormal (3N, 6*N_mol) mass-weighted rigid-body translation+rotation basis."""
    n_atoms = len(masses)
    unique_mols = np.unique(mol_ids)
    cols = []
    for mid in unique_mols:
        idx = np.where(mol_ids == mid)[0]
        m_sub = masses[idx]
        r_sub = coords[idx]
        com = np.sum(m_sub[:, None] * r_sub, axis=0) / np.sum(m_sub)
        rel = r_sub - com[None, :]
        sqrt_m = np.sqrt(m_sub)
        sub_vecs = []
        for ax in range(3):
            v = np.zeros((n_atoms, 3), dtype=np.float64)
            v[idx, ax] = sqrt_m
            sub_vecs.append(v.reshape(-1))
        for ax in range(3):
            axis = np.zeros(3)
            axis[ax] = 1.0
            rot = np.cross(axis[None, :], rel)
            v = np.zeros((n_atoms, 3), dtype=np.float64)
            v[idx, :] = rot * sqrt_m[:, None]
            sub_vecs.append(v.reshape(-1))
        mat = np.column_stack(sub_vecs)
        q_mol, r_mol = np.linalg.qr(mat)
        for c_idx in range(q_mol.shape[1]):
            if abs(r_mol[c_idx, c_idx]) > 1e-8:
                cols.append(q_mol[:, c_idx])
    return np.column_stack(cols)


def projected_hessian_directional(atoms: Any, q_basis: np.ndarray, masses: np.ndarray | None = None, delta: float = 0.015) -> np.ndarray:
    """Compute exact Q^T H Q (or Q^T D Q if masses provided) using only 2 * ncols force evaluations."""
    pos0 = atoms.get_positions().copy()
    n_at = len(atoms)
    ncols = q_basis.shape[1]
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3) if masses is not None else None
    hq = np.zeros((3 * n_at, ncols), dtype=np.float64)
    for col in range(ncols):
        vec = q_basis[:, col]
        disp = (vec * inv_sqrt_m if inv_sqrt_m is not None else vec).reshape(n_at, 3)
        step = delta / max(float(np.linalg.norm(disp)), 1e-12)
        atoms.set_positions(pos0 + step * disp)
        f_plus = atoms.get_forces().reshape(-1)
        atoms.set_positions(pos0 - step * disp)
        f_minus = atoms.get_forces().reshape(-1)
        h_v = -(f_plus - f_minus) / (2.0 * step)
        if inv_sqrt_m is not None:
            h_v = h_v * inv_sqrt_m
        hq[:, col] = h_v
    atoms.set_positions(pos0)
    proj = q_basis.T @ hq
    return 0.5 * (proj + proj.T)


def spectral_summary(eigs: np.ndarray, floor_frac: float = 1e-4) -> dict[str, float]:
    """Compute dimensionless scale-invariant spectral dispersion & compression metrics."""
    pos = np.sort(eigs[eigs > 0.0])
    if len(pos) < 8:
        return {"n_pos": int(len(pos)), "Lambda_DW": float("nan"), "Lambda_DW_trim5": float("nan"), "var_log_eig": float("nan"), "R_w10_50": float("nan")}
    med = float(np.median(pos))
    pos = pos[pos > floor_frac * med]
    if len(pos) < 8:
        return {"n_pos": int(len(pos)), "Lambda_DW": float("nan"), "Lambda_DW_trim5": float("nan"), "var_log_eig": float("nan"), "R_w10_50": float("nan")}
    lam_dw = float(np.mean(1.0 / pos) * np.mean(pos))
    lo = max(1, int(0.05 * len(pos)))
    hi = max(lo + 2, int(0.95 * len(pos)))
    pos_trim = pos[lo:hi]
    lam_dw_trim5 = float(np.mean(1.0 / pos_trim) * np.mean(pos_trim))
    w = np.sqrt(pos)
    w10, w25, w50, w75 = np.percentile(w, [10, 25, 50, 75])
    return {
        "n_pos": int(len(pos)),
        "n_neg": int(np.sum(eigs < -1e-4)),
        "Lambda_DW": round(lam_dw, 5),
        "Lambda_DW_trim5": round(lam_dw_trim5, 5),
        "var_log_eig": round(float(np.var(np.log(pos))), 5),
        "var_log_eig_trim5": round(float(np.var(np.log(pos_trim))), 5),
        "R_w10_50": round(float(w10 / w50), 5),
        "R_w25_75": round(float(w25 / w75), 5),
        "eig_mean": round(float(np.mean(pos)), 6),
        "eig_median": round(float(med), 6),
    }


def compute_com_topology(coms: np.ndarray, box_l: float) -> dict[str, float]:
    """Compute intermolecular COM coordination & bond-angle frustration."""
    n_m = len(coms)
    dmat = np.zeros((n_m, n_m), dtype=np.float64)
    vecs = np.zeros((n_m, n_m, 3), dtype=np.float64)
    for i in range(n_m):
        dv = coms - coms[i]
        dv -= box_l * np.round(dv / box_l)
        vecs[i] = dv
        dmat[i] = np.linalg.norm(dv, axis=1)
    nn1 = [np.sort(dmat[i])[1] for i in range(n_m)]
    r_cut = 1.35 * float(np.median(nn1))
    z_list, angs = [], []
    for i in range(n_m):
        nbrs = [j for j in range(n_m) if j != i and dmat[i, j] <= r_cut]
        if len(nbrs) < 4:
            nbrs = np.argsort(dmat[i])[1:7].tolist()
        z_list.append(len(nbrs))
        u = vecs[i, nbrs] / dmat[i, nbrs][:, None]
        dots = np.clip(u @ u.T, -1.0, 1.0)
        iu = np.triu_indices(len(nbrs), k=1)
        angs.extend(np.degrees(np.arccos(dots[iu])).tolist())
    return {
        "com_Z_mean": round(float(np.mean(z_list)), 4),
        "com_angle_std_deg": round(float(np.std(angs)), 4),
        "com_r_cut_A": round(r_cut, 4),
    }


def pack_nonoverlapping_box(pos_1: np.ndarray, n_mol: int, box_l: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """Place n_mol randomly rotated molecules on a guaranteed zero-overlap expanded lattice."""
    r_max = float(np.max(np.linalg.norm(pos_1, axis=1)))
    mol_diam = 2.0 * r_max + 2.4
    n_grid = int(math.ceil(n_mol ** (1.0 / 3.0)))
    l_init = max(box_l * 1.45, n_grid * mol_diam)
    grid_pts = [[(ix + 0.5) / n_grid, (iy + 0.5) / n_grid, (iz + 0.5) / n_grid]
                for ix in range(n_grid) for iy in range(n_grid) for iz in range(n_grid)]
    rng.shuffle(grid_pts)
    all_pos, mol_ids = [], []
    for m_i in range(n_mol):
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_rot) < 0:
            q_rot[:, 0] *= -1
        ctr = np.array(grid_pts[m_i]) * l_init
        all_pos.append(pos_1 @ q_rot.T + ctr)
        mol_ids.extend([m_i] * len(pos_1))
    return np.vstack(all_pos), np.array(mol_ids, dtype=np.int32), l_init


def scale_molecular_coms(atoms: Any, mol_ids_arr: np.ndarray, old_l: float, new_l: float) -> None:
    """Affine-scale molecular COMs cleanly without distorting intramolecular covalent bond lengths."""
    pos = atoms.get_positions().copy()
    masses = atoms.get_masses()
    ratio = new_l / old_l
    for m_i in np.unique(mol_ids_arr):
        idx = np.where(mol_ids_arr == m_i)[0]
        ref = pos[idx[0]]
        dv = pos[idx] - ref[None, :]
        dv -= old_l * np.round(dv / old_l)
        unw = ref[None, :] + dv
        com = np.sum(masses[idx, None] * unw, axis=0) / np.sum(masses[idx])
        com_wrapped = com - old_l * np.floor(com / old_l)
        pos[idx] = (unw - com[None, :]) + (com_wrapped * ratio)[None, :]
    atoms.set_cell([new_l] * 3, scale_atoms=False)
    atoms.set_positions(pos)


def run_molecular_pipeline(n_quenches: int, out_json: Path) -> None:
    t0 = time.time()
    print("=== GLASS Tier-2 Molecular Glass-Formers v0.30 (MACE-OFF23, Zero-Overlap Packing + 13x Directional Hessian) ===", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch", "rdkit"])
    import torch
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.optimize import FIRE
    from mace.calculators import mace_off
    from rdkit import Chem
    from rdkit.Chem import AllChem

    print(f"Imports OK in {time.time()-t0:.1f}s | cuda={torch.cuda.is_available()}", flush=True)
    calc = mace_off(model="small", device="cuda", default_dtype="float32")

    results = []
    for cfg in MOLECULES:
        tm0 = time.time()
        mol = Chem.AddHs(Chem.MolFromSmiles(cfg["smiles"]))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        syms_1 = [a.GetSymbol() for a in mol.GetAtoms()]
        pos_1 = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                          for i in range(mol.GetNumAtoms())], dtype=np.float64)
        pos_1 -= np.mean(pos_1, axis=0)

        n_mol = cfg["n_mol"]
        vol_a3 = (n_mol * cfg["mw"] / AVOGADRO) / cfg["rho"] * 1e24
        box_l = vol_a3 ** (1.0 / 3.0)
        q_runs = []

        for q_idx in range(n_quenches):
            tq0 = time.time()
            rng = np.random.default_rng(1000 + q_idx * 97)
            init_pos, mol_ids_arr, l_init = pack_nonoverlapping_box(pos_1, n_mol, box_l, rng)
            atoms = Atoms(symbols=syms_1 * n_mol, positions=init_pos, cell=[l_init] * 3, pbc=True)
            atoms.calc = calc

            t_melt = max(550.0, 2.0 * cfg["Tm_K"])
            print(f"  [{cfg['id']} q={q_idx}] Zero-overlap L_init={l_init:.2f}A -> target L={box_l:.2f}A ({len(atoms)} atoms, T={t_melt:.0f}K)", flush=True)
            # 8-stage smooth COM compression with brief FIRE de-clash + 0.5 fs H-safe Langevin
            l_prev = l_init
            n_stages = 8
            for s_idx in range(n_stages):
                frac_s = (s_idx + 1) / n_stages
                l_cur = l_init + frac_s * (box_l - l_init)
                scale_molecular_coms(atoms, mol_ids_arr, l_prev, l_cur)
                l_prev = l_cur
                FIRE(atoms, logfile=None).run(fmax=0.8, steps=25)
                MaxwellBoltzmannDistribution(atoms, temperature_K=t_melt, rng=rng)
                dyn = Langevin(atoms, timestep=0.5 * units.fs, temperature_K=t_melt, friction=0.05 / units.fs, rng=rng)
                dyn.run(100)
            print(f"  [{cfg['id']} q={q_idx}] Compressed ({time.time()-tq0:.1f}s); melt+cool+quench...", flush=True)
            dyn = Langevin(atoms, timestep=0.5 * units.fs, temperature_K=t_melt, friction=0.02 / units.fs, rng=rng)
            dyn.run(800)
            dyn = Langevin(atoms, timestep=0.5 * units.fs, temperature_K=1.15 * cfg["Tg_K"], friction=0.02 / units.fs, rng=rng)
            dyn.run(800)
            FIRE(atoms, logfile=None).run(fmax=0.03, steps=350)
            print(f"  [{cfg['id']} q={q_idx}] Quenched ({time.time()-tq0:.1f}s); computing 6*N_mol Hessian + Gruneisen...", flush=True)

            pos0 = atoms.get_positions().copy()
            masses = atoms.get_masses()
            unwrapped = pos0.copy()
            coms = []
            for m_i in range(n_mol):
                idx = np.where(mol_ids_arr == m_i)[0]
                ref = pos0[idx[0]]
                dv = pos0[idx] - ref[None, :]
                dv -= box_l * np.round(dv / box_l)
                unwrapped[idx] = ref[None, :] + dv
                coms.append(np.sum(masses[idx, None] * unwrapped[idx], axis=0) / np.sum(masses[idx]))
            coms_arr = np.array(coms)

            q_bare = build_rigid_tr_basis(unwrapped, np.ones_like(masses), mol_ids_arr)
            q_dyn = build_rigid_tr_basis(unwrapped, masses, mol_ids_arr)

            h_inter = projected_hessian_directional(atoms, q_bare, masses=None)
            d_inter = projected_hessian_directional(atoms, q_dyn, masses=masses)
            eigs_inter_h = np.linalg.eigvalsh(h_inter)
            eigs_inter_d = np.linalg.eigvalsh(d_inter)

            eps_v = 0.005
            eps_l = eps_v / 3.0
            eigs_vol = {}
            for tag, sgn in (("plus", +1.0), ("minus", -1.0)):
                scale = 1.0 + sgn * eps_l
                atoms.set_cell([box_l] * 3, scale_atoms=False)
                atoms.set_positions(pos0.copy())
                scale_molecular_coms(atoms, mol_ids_arr, box_l, box_l * scale)
                h_s = projected_hessian_directional(atoms, q_bare, masses=None)
                eigs_vol[tag] = np.linalg.eigvalsh(h_s)
            atoms.set_cell([box_l] * 3, scale_atoms=False)
            atoms.set_positions(pos0)

            pos_h = np.sort(eigs_inter_h[eigs_inter_h > 1e-4 * np.median(eigs_inter_h[eigs_inter_h > 0])])
            ep_p = np.sort(eigs_vol["plus"][eigs_vol["plus"] > 0])
            ep_m = np.sort(eigs_vol["minus"][eigs_vol["minus"] > 0])
            n_cmp = min(len(pos_h), len(ep_p), len(ep_m))
            lo_i = max(3, int(0.05 * n_cmp))
            hi_i = max(lo_i + 5, int(0.50 * n_cmp))
            gamma_g_low = float(-0.5 * np.median((np.log(ep_p[lo_i:hi_i]) - np.log(ep_m[lo_i:hi_i])) / (2.0 * eps_v)))

            topo = compute_com_topology(coms_arr, box_l)
            q_runs.append({
                "quench": q_idx,
                "inter_H": spectral_summary(eigs_inter_h),
                "inter_D": spectral_summary(eigs_inter_d),
                "gamma_G_low": round(gamma_g_low, 4),
                "com_topo": topo,
                "elapsed_s": round(time.time() - tq0, 1),
            })
            print(
                f"  [{cfg['id']} q={q_idx}] DONE ({q_runs[-1]['elapsed_s']}s) | inter_H trim5={q_runs[-1]['inter_H']['Lambda_DW_trim5']:.2f} "
                f"varLog={q_runs[-1]['inter_H']['var_log_eig_trim5']:.3f} R10/50={q_runs[-1]['inter_H']['R_w10_50']:.3f} | "
                f"gamma_G_low={gamma_g_low:.2f} | com_angSD={topo['com_angle_std_deg']:.1f}",
                flush=True,
            )

        mol_rec = {
            **cfg,
            "box_L_A": round(box_l, 4),
            "n_atoms": n_mol * len(syms_1),
            "elapsed_s": round(time.time() - tm0, 1),
            "quenches": q_runs,
        }
        results.append(mol_rec)
        print(f"===MOL_REC==={json.dumps(mol_rec)}", flush=True)

    payload_str = json.dumps({"results": results})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("===MOLECULAR6_JSON_START===", flush=True)
    print(payload_str, flush=True)
    print("===MOLECULAR6_JSON_END===", flush=True)
    print(f"=== MOLECULAR6 DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


def run_tests() -> None:
    # Test zero-overlap packing for a 10A long molecule
    pos_long = np.array([[-5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float64)
    pos_box, mids, l_init = pack_nonoverlapping_box(pos_long, 12, 15.0, np.random.default_rng(1))
    assert l_init >= 3 * 12.4 - 1e-6, f"Too tight: {l_init}"
    # Check minimum intermolecular atom distance > 2.3A
    min_d = 999.0
    for i in range(len(pos_box)):
        for j in range(i + 1, len(pos_box)):
            if mids[i] != mids[j]:
                dv = pos_box[j] - pos_box[i]
                dv -= l_init * np.round(dv / l_init)
                min_d = min(min_d, float(np.linalg.norm(dv)))
    assert min_d > 2.3, f"Overlap detected: {min_d}"
    print(f"UNIT TEST PASSED (zero-overlap packing L_init={l_init:.2f}A, min_inter_dist={min_d:.2f}A)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quenches", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("/content/molecular6_maceoff_results.json"))
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        run_tests()
    else:
        run_tests()
        run_molecular_pipeline(args.quenches, args.out)


if __name__ == "__main__":
    main()
