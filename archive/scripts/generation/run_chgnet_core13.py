#!/usr/bin/env python3
"""
run_single_umlip_core13_fast.py — Fast (~5 min) Standalone Core-13 uMLIP Invariance Runner
Runs ONE independent uMLIP (--model chgnet | sevennet | mattersim) across all 13 spanning core
glass formers (N ~ 90 atoms, independent melt-quench IS under that exact uMLIP) computing:
  - Exact Jacobian curl eta_curl = ||J - J^T||_F / ||J||_F
  - Bare stiffness H_ij & Dynamical D_ij (R_H, w10_w50, var_ln_H, var_ln_D, LamH05, LamD05, mean_kappa)
  - Exact per-vertex local angular frustration sigma_theta_local (1.28x Cordero covalent radii)
  - Exact Z_bond, exact 3D periodic Voronoi cv_vor_vol, and full Psi_univ = R_H * sigma_theta_local / Z_bond!
"""
import os, sys, json, time, math, hashlib, argparse, subprocess, traceback
import numpy as np

CORE_13 = [
    {"id": "SiO2",        "cls": "covalent_oxide", "m_exp": 20.0, "Tm_K": 1996.0, "Tg_K": 1480.0, "rho": 2.20, "counts": {"Si": 30, "O": 60}},
    {"id": "GeO2",        "cls": "covalent_oxide", "m_exp": 20.0, "Tm_K": 1389.0, "Tg_K":  810.0, "rho": 3.65, "counts": {"Ge": 30, "O": 60}},
    {"id": "BeF2",        "cls": "ionic_halide",   "m_exp": 24.0, "Tm_K":  828.0, "Tg_K":  598.0, "rho": 1.99, "counts": {"Be": 30, "F": 60}},
    {"id": "ZnCl2",       "cls": "ionic_halide",   "m_exp": 30.0, "Tm_K":  591.0, "Tg_K":  375.0, "rho": 2.72, "counts": {"Zn": 30, "Cl": 60}},
    {"id": "GeSe2",       "cls": "chalcogenide",   "m_exp": 31.0, "Tm_K": 1013.0, "Tg_K":  670.0, "rho": 4.16, "counts": {"Ge": 30, "Se": 60}},
    {"id": "B2O3",        "cls": "covalent_oxide", "m_exp": 32.0, "Tm_K":  723.0, "Tg_K":  554.0, "rho": 1.83, "counts": {"B":  36, "O": 54}},
    {"id": "As2Se3",      "cls": "chalcogenide",   "m_exp": 40.0, "Tm_K":  650.0, "Tg_K":  455.0, "rho": 4.62, "counts": {"As": 36, "Se": 54}},
    {"id": "Pd40Ni40P20", "cls": "metallic",       "m_exp": 41.0, "Tm_K":  970.0, "Tg_K":  580.0, "rho": 9.40, "counts": {"Pd": 36, "Ni": 36, "P": 18}},
    {"id": "Na2Si2O5",    "cls": "modified_oxide", "m_exp": 45.0, "Tm_K": 1147.0, "Tg_K":  735.0, "rho": 2.49, "counts": {"Na": 20, "Si": 20, "O": 50}},
    {"id": "Cu50Zr50",    "cls": "metallic",       "m_exp": 62.0, "Tm_K": 1226.0, "Tg_K":  670.0, "rho": 7.33, "counts": {"Cu": 45, "Zr": 45}},
    {"id": "Ni80P20",     "cls": "metallic",       "m_exp": 68.0, "Tm_K": 1153.0, "Tg_K":  618.0, "rho": 8.02, "counts": {"Ni": 72, "P": 18}},
    {"id": "CaAl2O4",     "cls": "modified_oxide", "m_exp": 73.0, "Tm_K": 1878.0, "Tg_K": 1178.0, "rho": 2.91, "counts": {"Ca": 14, "Al": 28, "O": 56}},
    {"id": "Ge2Sb2Te5",   "cls": "phase_change",   "m_exp": 90.0, "Tm_K":  889.0, "Tg_K":  423.0, "rho": 6.10, "counts": {"Ge": 20, "Sb": 20, "Te": 50}},
]

# Exact Cordero 2008 covalent radii (matching inorg47_mace 1:1)
COV_RADII = {
    "H":0.31,"Li":1.28,"Be":0.96,"B":0.84,"C":0.76,"N":0.71,"O":0.66,"F":0.57,
    "Na":1.66,"Mg":1.41,"Al":1.21,"Si":1.11,"P":1.07,"S":1.05,"Cl":1.02,"K":2.03,
    "Ca":1.76,"Ti":1.60,"Fe":1.32,"Ni":1.24,"Cu":1.32,"Zn":1.22,"Ge":1.20,"As":1.19,
    "Se":1.20,"Y":1.90,"Zr":1.75,"Pd":1.39,"Sb":1.39,"Te":1.38,"La":2.07,"Pt":1.36,"Au":1.36,"Pb":1.46
}

def setup(model_name):
    pkg = {"chgnet": "chgnet", "sevennet": "sevenn", "mattersim": "mattersim"}[model_name]
    print(f"[setup] Installing ase, scipy, {pkg}...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "scipy", pkg])

def load_calc(model_name, dev):
    if model_name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model import CHGNet
        return CHGNetCalculator(model=CHGNet.load(), use_device=dev)
    elif model_name == "sevennet":
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator("7net-0", device=dev)
    elif model_name == "mattersim":
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path="MatterSim-v1.0.0-1M.pth", device=dev)
    raise ValueError(model_name)

def build_box(mat, seed):
    from ase import Atoms
    from ase.data import atomic_masses, atomic_numbers
    rng = np.random.default_rng(seed)
    syms, tot_mass = [], 0.0
    for el, cnt in mat["counts"].items():
        syms.extend([el] * cnt)
        tot_mass += cnt * atomic_masses[atomic_numbers[el]]
    N = len(syms)
    L = (tot_mass * 1.6605390666 / mat["rho"]) ** (1.0 / 3.0)
    ns = int(math.ceil(N ** (1.0 / 3.0)))
    sp = L / ns
    coords = [[(ix+0.5)*sp, (iy+0.5)*sp, (iz+0.5)*sp] for ix in range(ns) for iy in range(ns) for iz in range(ns)][:N]
    coords = np.array(coords) + rng.uniform(-0.15*sp, 0.15*sp, size=(N, 3))
    perm = rng.permutation(N)
    atoms = Atoms(symbols=[syms[i] for i in perm], positions=coords, cell=[L, L, L], pbc=True)
    atoms.wrap()
    return atoms

def periodic_voronoi_cv(pos, L):
    from scipy.spatial import Voronoi, ConvexHull
    N = len(pos)
    pos_w = np.mod(pos, L)
    shifts = [[ix*L, iy*L, iz*L] for ix in (-1,0,1) for iy in (-1,0,1) for iz in (-1,0,1) if not (ix==0 and iy==0 and iz==0)]
    pts = np.vstack([pos_w] + [pos_w + np.array(s)[None, :] for s in shifts])
    vor = Voronoi(pts)
    vols = [ConvexHull(vor.vertices[vor.regions[vor.point_region[i]]]).volume
            for i in range(N) if -1 not in vor.regions[vor.point_region[i]] and len(vor.regions[vor.point_region[i]]) >= 4]
    return float(np.std(vols) / (np.mean(vols) + 1e-12))

def analyze_mat(mat, calc, model_name):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.optimize import FIRE

    t0 = time.time()
    seed = 9000 + int(hashlib.md5(mat["id"].encode()).hexdigest()[:6], 16) % 10000
    atoms = build_box(mat, seed)
    atoms.calc = calc
    FIRE(atoms, logfile=None).run(fmax=0.5, steps=35)
    T_melt = min(max(2.2 * mat["Tm_K"], 1800.0), 3400.0)
    T_mid  = max(1.2 * mat["Tg_K"], 600.0)
    rng = np.random.default_rng(seed + 1)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T_melt, rng=rng)
    Langevin(atoms, 2.0*units.fs, temperature_K=T_melt, friction=0.02/units.fs, rng=rng).run(600)
    Langevin(atoms, 2.0*units.fs, temperature_K=T_mid,  friction=0.05/units.fs, rng=rng).run(350)
    atoms.wrap()
    FIRE(atoms, logfile=None).run(fmax=0.015, steps=200)
    fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))

    N = len(atoms)
    L = float(atoms.get_cell()[0, 0])
    masses = atoms.get_masses()
    dim = 3 * N
    J = np.zeros((dim, dim), dtype=np.float64)
    pos0 = atoms.get_positions().copy()
    delta = 0.005
    for i in range(N):
        for c in range(3):
            a = 3 * i + c
            pp = pos0.copy(); pp[i, c] += delta; atoms.set_positions(pp); fp = atoms.get_forces().ravel()
            pm = pos0.copy(); pm[i, c] -= delta; atoms.set_positions(pm); fm = atoms.get_forces().ravel()
            J[a, :] = -(fp - fm) / (2.0 * delta)
    atoms.set_positions(pos0)

    J_sym = 0.5 * (J + J.T)
    eta_curl = float(np.linalg.norm(0.5*(J - J.T)) / (np.linalg.norm(J) + 1e-12))

    def spec(M):
        ev = np.linalg.eigvalsh(M)
        med = float(np.median(ev[ev > 0]))
        lam = np.sort(ev[ev > 1e-4 * med])
        n_neg = int(np.sum(ev < -1e-3 * med))
        w = np.sqrt(lam)
        w10, w50 = np.percentile(w, [10, 50])
        i05 = max(1, int(0.05 * len(lam)))
        lt = lam[i05:-i05] if len(lam) > 2*i05+5 else lam[i05:]
        return dict(
            n_neg=n_neg, R=float(w10/w50), var_ln=float(np.var(np.log(lam))),
            lam05=float(np.mean(1.0/lt)*np.mean(lt)), mean_k=float(np.mean(lam))
        )

    sH = spec(J_sym)
    inv_sm = 1.0 / np.sqrt(np.repeat(masses, 3))
    D = J_sym * np.outer(inv_sm, inv_sm)
    sD = spec(0.5*(D + D.T))

    # Exact per-vertex local sigma_theta (1.28x Cordero covalent radii) + Z_bond + Voronoi cv_vor_vol
    syms = atoms.get_chemical_symbols()
    rc = np.array([COV_RADII[s] for s in syms], dtype=np.float64)
    diff = pos0[:, None, :] - pos0[None, :, :]
    diff -= L * np.round(diff / L)
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist > 0.5) & (dist < 1.28 * (rc[:, None] + rc[None, :]))
    Z_bond = float(np.mean(adj.sum(axis=1)))
    ang_stds = []
    for i in range(N):
        nbrs = np.where(adj[i])[0]
        if len(nbrs) >= 2:
            v = diff[nbrs, i]
            u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
            cm = np.clip(u @ u.T, -1.0, 1.0)
            iu = np.triu_indices(len(nbrs), 1)
            ang_stds.append(float(np.std(np.degrees(np.arccos(cm[iu])))))
    sig_local = float(np.mean(ang_stds)) if ang_stds else 0.0
    cv_vor = periodic_voronoi_cv(pos0, L)
    psi_univ = float(sH["R"] * sig_local / max(Z_bond, 0.5))

    elapsed = time.time() - t0
    print(f"[{model_name:8s}] {mat['id']:12s} ({elapsed:5.1f}s) | curl={eta_curl:.5f} | R_H={sH['R']:.3f} | varLnH={sH['var_ln']:.3f} | LamH05={sH['lam05']:.2f} | sigLoc={sig_local:5.2f} | Z={Z_bond:5.2f} | cvVor={cv_vor:.3f} | Psi={psi_univ:.3f} | <k>={sH['mean_k']:.2f}", flush=True)
    return dict(
        id=mat["id"], cls=mat["cls"], m_exp=mat["m_exp"], elapsed_s=round(elapsed, 1),
        fmax=round(fmax, 5), eta_curl=round(eta_curl, 6), n_neg_H=sH["n_neg"],
        R_H=round(sH["R"], 5), var_ln_H=round(sH["var_ln"], 5), LamH05=round(sH["lam05"], 4), mean_kappa=round(sH["mean_k"], 4),
        R_D=round(sD["R"], 5), var_ln_D=round(sD["var_ln"], 5), LamD05=round(sD["lam05"], 4),
        sigma_theta_local=round(sig_local, 3), Z_bond=round(Z_bond, 4), cv_vor_vol=round(cv_vor, 5),
        psi_univ=round(psi_univ, 5),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["chgnet", "sevennet", "mattersim"])
    args = ap.parse_args()
    setup(args.model)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev=='cuda' else 'CPU'}) | model={args.model}", flush=True)
    calc = load_calc(args.model, dev)
    t0 = time.time()
    rows = []
    for mat in CORE_13:
        try:
            rows.append(analyze_mat(mat, calc, args.model))
        except Exception as e:
            print(f"[ERROR] {mat['id']}: {e}", flush=True)
            traceback.print_exc()
    out = dict(model=args.model, elapsed_s=round(time.time()-t0, 1), n_materials=len(rows), results=rows)
    print("\n=== JSON_SUMMARY_START ===")
    print(json.dumps(out, indent=2))
    print("=== JSON_SUMMARY_END ===")

if __name__ == "__main__":
    main()
