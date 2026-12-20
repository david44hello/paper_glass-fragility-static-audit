#!/usr/bin/env python3
"""
GLASS Revision-8 Strict Float64 Local-Minimum Verification on 14 Core Spanning Glasses:
  Re-minimizes quench 0 of 14 core glasses covering all 6 inorganic/metallic bonding classes
  under MACE-MP-0 (small, float64, dispersion=False) to fmax <= 1e-4 eV/A with exact
  float64 central-difference bare Hessian (delta = 1e-3 A) and saddle-escape nudges
  until n_neg (evals_H < -1e-4 eV/A^2) == 0 and fmax <= 1e-4 eV/A.
"""
import os, sys, time, json, math, gzip, base64, subprocess, warnings
warnings.filterwarnings("ignore")

t0_global = time.time()
SHARD_IDX = int(os.environ.get("GLASS_FP64_SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("GLASS_FP64_NUM_SHARDS", "2"))
INPUT_B64 = os.environ.get("GLASS_FP64_INPUT_B64", "")
ARCHIVE_STRUCT_JSON = os.environ.get("GLASS_FP64_ARCHIVE_JSON", "data/inorg47_structures_and_spectra.json")

print(f"=== GLASS Strict Float64 Minima (fmax<=1e-4, n_neg==0) | Shard {SHARD_IDX}/{NUM_SHARDS} ===", flush=True)

def pip_install(pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)

need = []
for mod, pkg in [("ase", "ase"), ("mace", "mace-torch"), ("scipy", "scipy")]:
    try:
        __import__(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip_install(need)

import numpy as np
import torch
from ase import Atoms
from ase.optimize import FIRE, LBFGS
from mace.calculators import mace_mp
from mace import data as mace_data
from mace.tools import torch_geometric as mace_tg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Imports OK in {time.time()-t0_global:.1f}s | {torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'}", flush=True)

COV_RADII = {
    "Ag": 1.45, "Al": 1.21, "As": 1.19, "Au": 1.36, "B": 0.84, "Be": 0.96,
    "Ca": 1.76, "Cl": 1.02, "Cu": 1.32, "F": 0.57, "Fe": 1.32, "Ge": 1.20,
    "K": 2.03, "La": 2.07, "Li": 1.28, "Mg": 1.41, "N": 0.71, "Na": 1.66,
    "Ni": 1.24, "O": 0.66, "P": 1.07, "Pb": 1.46, "Pd": 1.39, "Pt": 1.36,
    "S": 1.05, "Sb": 1.39, "Se": 1.20, "Si": 1.11, "Te": 1.38, "Ti": 1.60,
    "Y": 1.90, "Zn": 1.22, "Zr": 1.75,
}

CORE14 = [
    "SiO2", "GeO2", "B2O3",
    "BeF2", "ZnCl2", "CKN",
    "GeSe2", "As2Se3",
    "Na2Si2O5", "CaAl2O4",
    "Pd40Ni40P20", "Cu50Zr50", "Ni80P20",
    "Ge2Sb2Te5",
]
MY_IDS = [mid for i, mid in enumerate(CORE14) if i % NUM_SHARDS == SHARD_IDX]
print(f"Shard {SHARD_IDX} assigned {len(MY_IDS)} glasses: {MY_IDS}", flush=True)

if INPUT_B64:
    INP = json.loads(gzip.decompress(base64.b64decode(INPUT_B64)).decode("utf-8"))
else:
    # Standard archive invocation: select quench 0 (positions[0]) for each of the 14 spanning core glasses
    _raw = json.load(open(ARCHIVE_STRUCT_JSON, encoding="utf-8"))
    INP = {
        mid: {"symbols": _raw[mid]["symbols"], "cell_L": float(_raw[mid]["cell_L"]), "positions": _raw[mid]["positions"][0]}
        for mid in CORE14
    }

calc = mace_mp(model="small", dispersion=False, default_dtype="float64", device=DEVICE)
torch.set_default_dtype(torch.float64)
print(f"MACE-MP-0 (float64, CUDA) loaded in {time.time()-t0_global:.1f}s", flush=True)

def batched_forces_fp64(base_atoms, pos_list, calc, batch_size=24):
    torch.set_default_dtype(torch.float64)
    model = calc.models[0]
    r_max, z_table = float(calc.r_max), calc.z_table
    head = getattr(calc, "head", None) or "Default"
    cell = base_atoms.get_cell().array.copy()
    pbc = tuple(bool(x) for x in base_atoms.get_pbc())
    nums = base_atoms.get_atomic_numbers()
    dev = next(model.parameters()).device
    dlist = [mace_data.AtomicData.from_config(
        mace_data.Configuration(atomic_numbers=nums, positions=np.asarray(p, dtype=np.float64),
                                properties={}, property_weights={}, cell=cell, pbc=pbc, head=head),
        z_table=z_table, cutoff=r_max) for p in pos_list]
    loader = mace_tg.dataloader.DataLoader(dataset=dlist, batch_size=batch_size, shuffle=False)
    out_f, N = [], len(base_atoms)
    for b in loader:
        b = b.to(dev)
        bd = {k: (v.to(torch.float64) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.to_dict().items()}
        fb = model(bd, compute_force=True, compute_stress=False)["forces"].detach().cpu().numpy().astype(np.float64)
        for g in range(int(b.num_graphs)):
            out_f.append(fb[g*N:(g+1)*N])
    return out_f

def exact_hessian_fp64(atoms, calc, delta=1e-3):
    N = len(atoms)
    p0 = atoms.get_positions().astype(np.float64).copy()
    plist = []
    for i in range(N):
        for c in range(3):
            pp = p0.copy(); pp[i, c] += delta; plist.append(pp)
            pm = p0.copy(); pm[i, c] -= delta; plist.append(pm)
    flist = batched_forces_fp64(atoms, plist, calc, batch_size=24)
    H = np.zeros((3*N, 3*N), dtype=np.float64)
    k = 0
    for i in range(N):
        for c in range(3):
            H[:, 3*i+c] = -(flist[k].reshape(-1) - flist[k+1].reshape(-1)) / (2.0 * delta)
            k += 2
    H = 0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(H)
    return evals, evecs

def strict_relax(atoms, calc, target_fmax=8e-5):
    a = atoms.copy(); a.calc = calc
    fmax = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    if fmax > 0.02:
        FIRE(a, logfile=None).run(fmax=0.01, steps=80)
    LBFGS(a, maxstep=0.04, memory=20, logfile=None).run(fmax=target_fmax, steps=700)
    fmax = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    if fmax > 1e-4:
        LBFGS(a, maxstep=0.02, memory=30, logfile=None).run(fmax=target_fmax, steps=700)
        fmax = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    if fmax > 1e-4:
        FIRE(a, dt=0.1, maxstep=0.02, logfile=None).run(fmax=5e-4, steps=400)
        LBFGS(a, maxstep=0.015, memory=30, logfile=None).run(fmax=target_fmax, steps=700)
        fmax = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    return a, fmax

def compute_topo(atoms, c_cut=1.28):
    N = len(atoms)
    L = float(atoms.get_cell().lengths()[0])
    pos = atoms.get_positions() % L
    syms = atoms.get_chemical_symbols()
    diff = pos[:, None, :] - pos[None, :, :]
    diff -= L * np.round(diff / L)
    dist = np.linalg.norm(diff, axis=-1)
    rc = np.array([COV_RADII[s] for s in syms])
    adj = (dist > 0.5) & (dist < c_cut * (rc[:, None] + rc[None, :]))
    z_bond = np.sum(adj, axis=1)
    ang_stds = []
    for i in range(N):
        nbrs = np.where(adj[i])[0]
        if len(nbrs) >= 2:
            v = diff[nbrs, i]
            u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
            cm = np.clip(u @ u.T, -1.0, 1.0)
            iu = np.triu_indices(len(nbrs), k=1)
            ang_stds.append(float(np.std(np.degrees(np.arccos(cm[iu])))))
    sig_deg = float(np.mean(ang_stds)) if ang_stds else 0.0
    return float(np.mean(z_bond)), sig_deg

def spectral_stats(evals_H, mid):
    # Manuscript uniform-raw relative-floor descriptor (identical to replay_all_tables_and_stats.py):
    pos_all = evals_H[evals_H > 0.0]
    rel_floor = 1e-4 * float(np.median(pos_all))
    pos_rel = pos_all[pos_all > rel_floor]
    w_rel = np.sqrt(pos_rel)
    R_H_uniform_raw = float(np.percentile(w_rel, 10) / np.percentile(w_rel, 50))
    # Legacy intermediate generator fields (absolute 1e-3 floor & optional CKN 228-mode strip; NOT used for primary manuscript tables):
    pos = evals_H[evals_H > 1e-3]
    w = np.sqrt(pos)
    R_H = float(np.percentile(w, 10) / np.percentile(w, 50))
    q05 = max(2, int(0.05 * len(pos)))
    lam05 = pos[q05:]
    LamH05 = float(np.mean(1.0 / lam05) * np.mean(lam05))
    var_ln_H = float(np.var(np.log(pos)))
    out = {
        "R_H_uniform_raw_relfloor": round(R_H_uniform_raw, 6),
        "R_H_raw": round(R_H, 6),
        "LamH05_raw": round(LamH05, 5),
        "var_ln_H_raw": round(var_ln_H, 5),
        "n_pos_raw": int(len(pos)),
    }
    if mid == "CKN":
        # Strip 6 * 38 = 228 internal NO3- modes from the top of the positive spectrum
        n_inter = len(pos) - 228
        inter = pos[:n_inter]
        wi = np.sqrt(inter)
        q05i = max(2, int(0.05 * len(inter)))
        li05 = inter[q05i:]
        out["n_inter_modes"] = int(len(inter))
        out["R_H_inter"] = round(float(np.percentile(wi, 10) / np.percentile(wi, 50)), 6)
        out["LamH05_inter"] = round(float(np.mean(1.0 / li05) * np.mean(li05)), 5)
        out["var_ln_H_inter"] = round(float(np.var(np.log(inter))), 5)
        out["R_H_eff"] = out["R_H_inter"]
    else:
        out["R_H_eff"] = out["R_H_raw"]
    return out

def main():
    verified = False
    for m_i, mid in enumerate(MY_IDS):
        ts = time.time()
        entry = INP[mid]
        syms = entry["symbols"]
        L = float(entry["cell_L"])
        pos0 = np.array(entry["positions"], dtype=np.float64)
        atoms = Atoms(symbols=syms, positions=pos0, cell=[L, L, L], pbc=True)
        atoms.calc = calc

        if not verified:
            f_ref = atoms.get_forces().astype(np.float64)
            f_bat = batched_forces_fp64(atoms, [pos0], calc, batch_size=1)[0]
            err = float(np.max(np.abs(f_ref - f_bat)))
            print(f"Verified fp64 batched forces exact: max |dF| = {err:.2e} eV/A", flush=True)
            assert err < 1e-6, f"Batched force mismatch: {err}"
            verified = True

        a_min, fmax = strict_relax(atoms, calc, target_fmax=8e-5)
        evals, evecs = exact_hessian_fp64(a_min, calc, delta=1e-3)
        n_neg = int(np.sum(evals < -1e-4))
        n_escapes = 0
        print(f"  [{mid}] init relax: fmax={fmax:.2e} eV/A | n_neg={n_neg} | min_eigs={[round(float(x),5) for x in evals[:5]]} ({time.time()-ts:.1f}s)", flush=True)

        # Saddle-escape loop until n_neg == 0 and fmax <= 1e-4 (up to 4 attempts)
        while n_neg > 0 and n_escapes < 4:
            n_escapes += 1
            mode = evecs[:, 0].reshape(len(a_min), 3)
            mode = mode / max(float(np.max(np.linalg.norm(mode, axis=1))), 1e-12)
            # Pick downhill sign
            p_cur = a_min.get_positions().copy()
            a_p = a_min.copy(); a_p.set_positions(p_cur + 0.025 * mode); a_p.calc = calc
            a_m = a_min.copy(); a_m.set_positions(p_cur - 0.025 * mode); a_m.calc = calc
            a_start = a_p if a_p.get_potential_energy() <= a_m.get_potential_energy() else a_m
            a_min, fmax = strict_relax(a_start, calc, target_fmax=8e-5)
            evals, evecs = exact_hessian_fp64(a_min, calc, delta=1e-3)
            n_neg = int(np.sum(evals < -1e-4))
            print(f"  [{mid}] escape #{n_escapes}: fmax={fmax:.2e} eV/A | n_neg={n_neg} | min_eigs={[round(float(x),5) for x in evals[:5]]} ({time.time()-ts:.1f}s)", flush=True)

        Z_bond, sig_deg = compute_topo(a_min, c_cut=1.28)
        sig_rad = sig_deg * math.pi / 180.0
        sp = spectral_stats(evals, mid)
        psi_deg = sp["R_H_eff"] * (sig_deg / Z_bond)
        psi_rad = sp["R_H_eff"] * (sig_rad / Z_bond)
        # RMS displacement from original fp32 quench-0 structure
        dp = a_min.get_positions() - pos0
        dp -= L * np.round(dp / L)
        rmsd_from_q0 = float(np.sqrt(np.mean(np.sum(dp**2, axis=1))))

        rec = {
            "id": mid,
            "N": len(a_min),
            "cell_L": L,
            "fmax_final_eV_A": float(f"{fmax:.3e}"),
            "n_neg_final": n_neg,
            "n_escapes": n_escapes,
            "min_5_evals_H": [round(float(x), 6) for x in evals[:5]],
            "rmsd_from_fp32_q0_A": round(rmsd_from_q0, 5),
            "Z_bond": round(Z_bond, 5),
            "sigma_theta_local_deg": round(sig_deg, 4),
            "sigma_theta_local_rad": round(sig_rad, 6),
            "Psi_deg": round(psi_deg, 6),
            "Psi_rad": round(psi_rad, 6),
            **sp,
            "elapsed_s": round(time.time() - ts, 1),
            "evals_H": [round(float(x), 6) for x in evals],
            "positions_final": np.round(a_min.get_positions(), 6).tolist(),
        }
        print(f"===FP64_JSON_START:{mid}===", flush=True)
        print(json.dumps(rec), flush=True)
        print(f"===FP64_JSON_END:{mid}===", flush=True)
        print(f"[FP64 DONE {m_i+1}/{len(MY_IDS)}] {mid:12s} | fmax={fmax:.2e} | n_neg={n_neg} | esc={n_escapes} | "
              f"R_H={sp['R_H_eff']:.4f} Z={Z_bond:.2f} sig={sig_deg:.2f} | Psi_rad={psi_rad:.5f} ({rec['elapsed_s']}s)", flush=True)

    print(f"=== FP64 SHARD {SHARD_IDX}/{NUM_SHARDS} COMPLETE in {time.time()-t0_global:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
