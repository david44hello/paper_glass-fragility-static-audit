#!/usr/bin/env python3
"""
Phase-1B Surgical Controlled Experiment: Non-Conservative Direct-Force vs Conservative Orb-v3
Tests exact Jacobian symmetry breaking (eta_curl = ||J - J^T||_F / ||J||_F), spurious complex
eigenvalues Im(lambda_k) != 0, and vibrational spectral-compression distortion on 8 spanning
real glass formers using Orb-v3 Direct-Force vs Orb-v3 Conservative (same architecture!).
"""
import os, sys, json, time, math, hashlib, subprocess, traceback
import numpy as np

CORE_8 = [
    {"id": "SiO2",       "cls": "covalent_oxide", "m_exp": 20.0, "Tm_K": 1996.0, "Tg_K": 1480.0, "rho": 2.20, "counts": {"Si": 30, "O": 60}},
    {"id": "GeO2",       "cls": "covalent_oxide", "m_exp": 20.0, "Tm_K": 1389.0, "Tg_K":  810.0, "rho": 3.65, "counts": {"Ge": 30, "O": 60}},
    {"id": "BeF2",       "cls": "ionic_halide",   "m_exp": 24.0, "Tm_K":  828.0, "Tg_K":  598.0, "rho": 1.99, "counts": {"Be": 30, "F": 60}},
    {"id": "GeSe2",      "cls": "chalcogenide",   "m_exp": 31.0, "Tm_K": 1013.0, "Tg_K":  670.0, "rho": 4.16, "counts": {"Ge": 30, "Se": 60}},
    {"id": "Na2Si2O5",   "cls": "modified_oxide", "m_exp": 45.0, "Tm_K": 1147.0, "Tg_K":  735.0, "rho": 2.49, "counts": {"Na": 20, "Si": 20, "O": 50}},
    {"id": "Cu50Zr50",   "cls": "metallic",       "m_exp": 62.0, "Tm_K": 1226.0, "Tg_K":  670.0, "rho": 7.33, "counts": {"Cu": 45, "Zr": 45}},
    {"id": "CaAl2O4",    "cls": "modified_oxide", "m_exp": 73.0, "Tm_K": 1878.0, "Tg_K": 1178.0, "rho": 2.91, "counts": {"Ca": 14, "Al": 28, "O": 56}},
    {"id": "Ge2Sb2Te5",  "cls": "phase_change",   "m_exp": 90.0, "Tm_K":  889.0, "Tg_K":  423.0, "rho": 6.10, "counts": {"Ge": 20, "Sb": 20, "Te": 50}},
]

def setup():
    print("[setup] Installing orb-models dependencies (Py3.13 clean)...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "ase", "scipy", "cached-path", "tqdm", "dm-tree", "nvalchemi-toolkit-ops[torch]"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "orb-models"])

setup()

import torch
from scipy import stats
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE
from orb_models.forcefield import pretrained
try:
    from orb_models.forcefield.inference.calculator import ORBCalculator
except ImportError:
    from orb_models.forcefield.calculator import ORBCalculator

print("Available orb pretrained functions:", [x for x in dir(pretrained) if x.startswith("orb")], flush=True)

def load_orb_pair(dev):
    direct_fn = None
    cons_fn = None
    for cand in ["orb_v3_direct_inf_omat", "orb_v3_direct_20_omat", "orb_v2", "orb_d3_v2"]:
        if hasattr(pretrained, cand):
            direct_fn = cand
            break
    for cand in ["orb_v3_conservative_inf_omat", "orb_v3_conservative_20_omat", "orb_v3_conservative_inf_mpa"]:
        if hasattr(pretrained, cand):
            cons_fn = cand
            break
    print(f"[orb] Selected direct={direct_fn}, conservative={cons_fn}", flush=True)
    calcs = {}
    def make_calc(fn_name):
        try:
            res = getattr(pretrained, fn_name)(device=dev, precision="float32-high")
        except TypeError:
            res = getattr(pretrained, fn_name)(device=dev)
        if isinstance(res, tuple) and len(res) == 2:
            model, adapter = res
            return ORBCalculator(model, atoms_adapter=adapter, device=dev)
        return ORBCalculator(res, device=dev)

    if cons_fn:
        calcs["orb_conservative"] = (cons_fn, make_calc(cons_fn))
    if direct_fn:
        calcs["orb_direct"] = (direct_fn, make_calc(direct_fn))
    return calcs

def build_box(mat, seed):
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

def jacobian_audit(atoms_in, calc, label):
    atoms = atoms_in.copy()
    atoms.calc = calc
    FIRE(atoms, logfile=None).run(fmax=0.02, steps=180)
    fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    N = len(atoms)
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
    J_anti = 0.5 * (J - J.T)
    eta_curl = float(np.linalg.norm(J_anti) / (np.linalg.norm(J) + 1e-12))

    # Full non-symmetric eigenvalues of J to detect spurious complex vibrational modes!
    raw_eigs = np.linalg.eigvals(J)
    imag_part = np.abs(np.imag(raw_eigs))
    med_real = float(np.median(np.real(raw_eigs)[np.real(raw_eigs) > 0]))
    frac_complex = float(np.mean(imag_part > 1e-3 * med_real))
    max_imag_ratio = float(np.max(imag_part) / (med_real + 1e-12))

    # Symmetrized bare stiffness H_ij spectral invariants
    evals = np.linalg.eigvalsh(J_sym)
    med_H = float(np.median(evals[evals > 0]))
    lam = evals[evals > 1e-4 * med_H]
    n_neg = int(np.sum(evals < -1e-3 * med_H))
    sk = np.sqrt(lam)
    sk10, sk50 = np.percentile(sk, [10, 50])
    var_ln_H = float(np.var(np.log(lam)))
    i05 = max(1, int(0.05 * len(lam)))
    lam_dw_H05 = float(np.mean(1.0 / lam[i05:]) * np.mean(lam[i05:]))
    return dict(
        fmax=round(fmax, 5), eta_curl=round(eta_curl, 6),
        frac_complex_eigs=round(frac_complex, 4), max_imag_over_med=round(max_imag_ratio, 5),
        n_neg_H=n_neg, sk10_sk50=round(float(sk10/sk50), 5),
        var_ln_H=round(var_ln_H, 5), lambda_dw_H05=round(lam_dw_H05, 4), mean_kappa=round(float(np.mean(lam)), 4)
    )

def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    calcs = load_orb_pair(dev)
    base_calc = calcs.get("orb_conservative", list(calcs.values())[0])[1]

    out_rows = []
    for mat in CORE_8:
        tm = time.time()
        seed = 8000 + int(hashlib.md5(mat["id"].encode()).hexdigest()[:6], 16) % 10000
        atoms = build_box(mat, seed)
        atoms.calc = base_calc
        FIRE(atoms, logfile=None).run(fmax=0.5, steps=35)
        T_melt = min(max(2.2 * mat["Tm_K"], 1800.0), 3400.0)
        T_mid = max(1.2 * mat["Tg_K"], 600.0)
        rng = np.random.default_rng(seed + 1)
        MaxwellBoltzmannDistribution(atoms, temperature_K=T_melt, rng=rng)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_melt, friction=0.02/units.fs, rng=rng).run(600)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_mid,  friction=0.05/units.fs, rng=rng).run(350)
        atoms.wrap()

        row = {"id": mat["id"], "cls": mat["cls"], "m_exp": mat["m_exp"]}
        for k, (fname, calc) in calcs.items():
            try:
                row[k] = jacobian_audit(atoms, calc, f"{mat['id']}:{k}")
            except Exception as e:
                print(f"[ERR] {mat['id']} {k}: {e}", flush=True)
                row[k] = {"error": str(e)}
        out_rows.append(row)
        c_res = row.get("orb_conservative", {})
        d_res = row.get("orb_direct", {})
        print(f"[ORB] {mat['id']:10s} ({time.time()-tm:.1f}s) | CONS: curl={c_res.get('eta_curl')} cplx={c_res.get('frac_complex_eigs')} varLnH={c_res.get('var_ln_H')} sk10/50={c_res.get('sk10_sk50')} | DIRECT: curl={d_res.get('eta_curl')} cplx={d_res.get('frac_complex_eigs')} varLnH={d_res.get('var_ln_H')} sk10/50={d_res.get('sk10_sk50')}", flush=True)

    summary = {"elapsed_s": round(time.time()-t0, 1), "models": {k: v[0] for k, v in calcs.items()}, "results": out_rows}
    print("\n=== JSON_SUMMARY_START ===")
    print(json.dumps(summary, indent=2))
    print("=== JSON_SUMMARY_END ===")

if __name__ == "__main__":
    main()
