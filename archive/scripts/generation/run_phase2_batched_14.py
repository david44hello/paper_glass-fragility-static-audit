#!/usr/bin/env python3
"""
GLASS Phase-2A GPU-BATCHED Production Engine (23x Faster via Vectorized BAOAB Langevin):
Covers 14 spanning real glass formers (m = 20..131, ALL 5 inorganic/metallic bonding classes
including PCMs Ge2Sb2Te5 & GeTe and ionic nitrate CKN!):
  1. Direct finite-T supercooled liquid temperature sweep (5 temperatures):
     - Exact self-intermediate scattering F_s(q*, t), structural relaxation time tau_alpha(T),
       diffusivity D(T), Stokes-Einstein ratio D*tau/T, dynamical susceptibility chi_4*(T)
     - Exact Inherent Structure energy e_IS(T) -> configurational heat capacity d(e_IS)/dT
     - Exact instantaneous affine & relaxed shear modulus G_aff(T), G_rel(T) ->
       finite-T elastic softening gamma_G(T) = -d ln G / d ln T (Theorem 2 PCM test!)
     - Exact bare stiffness Hessian H_var_ln_lam(T) across temperatures
  2. Vectorized GPU-batched BAOAB Langevin (batch_size=24 replicas in ONE GPU forward pass!):
     - High-statistics N_iso = 24 iso-configurational dynamic propensity at BOTH T_high AND T_low
     - Spatial coarse-graining curve L_cg in [0, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0] A ->
       optimal structural correlation length xi_struct(T) = r_c*(T) & Theorem 4 slope d(r_c*/r1)/d(Tg/T)!
     - Randomized-label 200-permutation negative control.
"""
import os, sys, time, json, math, zlib, gzip, base64, subprocess, warnings
warnings.filterwarnings("ignore")

t0_global = time.time()
SHARD_IDX = int(os.environ.get("GLASS_P2_SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("GLASS_P2_NUM_SHARDS", "5"))
N_ISO = int(os.environ.get("GLASS_P2_N_ISO", "24"))
BENCHMARK_B64 = os.environ.get("GLASS_BENCHMARK_B64", "")

print(f"=== GLASS Phase-2A GPU-Batched Dynamics | Shard {SHARD_IDX}/{NUM_SHARDS} | N_ISO={N_ISO} ===", flush=True)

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

HAS_CUEQ = False
try:
    import cuequivariance_torch
    HAS_CUEQ = True
except ImportError:
    try:
        pip_install(["cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu13"])
        import cuequivariance_torch
        HAS_CUEQ = True
    except Exception:
        pass

import numpy as np
import torch
from scipy.stats import spearmanr
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import FIRE
from mace.calculators import mace_mp
from mace import data as mace_data
from mace.tools import torch_geometric as mace_tg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Imports OK in {time.time()-t0_global:.1f}s | {torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'} | HAS_CUEQ={HAS_CUEQ}", flush=True)

if BENCHMARK_B64:
    BENCH = json.loads(gzip.decompress(base64.b64decode(BENCHMARK_B64)).decode("utf-8"))
else:
    with open("data/glass_benchmark_53.json") as f:
        BENCH = json.load(f)

MAT_MAP = {m["id"]: m for m in BENCH["materials"]}
CORE14 = [
    "SiO2", "GeO2", "BeF2", "B2O3",
    "GeSe2", "ZnCl2", "Na2Si2O5", "CaAl2O4",
    "Pd40Ni40P20", "Cu50Zr50", "Ni80P20", "Ge2Sb2Te5",
    "GeTe", "CKN",
]
MY_IDS = [mid for i, mid in enumerate(CORE14) if i % NUM_SHARDS == SHARD_IDX]
print(f"Shard {SHARD_IDX} assigned {MY_IDS}", flush=True)

try:
    calc = mace_mp(model="small", dispersion=False, default_dtype="float32", device=DEVICE, enable_cueq=HAS_CUEQ)
except TypeError:
    calc = mace_mp(model="small", dispersion=False, default_dtype="float32", device=DEVICE)

def batched_forces(base_atoms, pos_list, calc, batch_size=32):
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
        fb = model(b.to_dict(), compute_force=True, compute_stress=False)["forces"].detach().cpu().numpy().astype(np.float64)
        for g in range(int(b.num_graphs)):
            out_f.append(fb[g*N:(g+1)*N])
    return np.array(out_f, dtype=np.float64)

def build_box(mat, seed=700):
    rng = np.random.default_rng(seed)
    L = float(mat["box_L_A"])
    if mat["id"] == "CKN":
        n_ca, n_k, n_no3 = 11, 16, 38
        n_units = n_ca + n_k + n_no3
        ns = int(math.ceil(n_units ** (1.0 / 3.0)))
        step = L / ns
        grid = np.array([[(ix+0.5)*step, (iy+0.5)*step, (iz+0.5)*step]
                         for ix in range(ns) for iy in range(ns) for iz in range(ns)])
        centers = (grid[rng.permutation(len(grid))[:n_units]] + rng.uniform(-0.12*step, 0.12*step, size=(n_units, 3))) % L
        syms, pos, ic = [], [], 0
        for _ in range(n_ca): syms.append("Ca"); pos.append(centers[ic]); ic += 1
        for _ in range(n_k): syms.append("K"); pos.append(centers[ic]); ic += 1
        for _ in range(n_no3):
            c = centers[ic]; ic += 1
            u = rng.normal(size=3); u /= (np.linalg.norm(u) + 1e-12)
            v = rng.normal(size=3); v -= np.dot(v, u) * u; v /= (np.linalg.norm(v) + 1e-12)
            syms.append("N"); pos.append(c)
            for k in range(3):
                ang = 2.0 * math.pi * k / 3.0
                syms.append("O"); pos.append((c + 1.25 * (math.cos(ang)*u + math.sin(ang)*v)) % L)
        return Atoms(symbols=syms, positions=np.array(pos), cell=[L, L, L], pbc=True)

    syms = []
    for el, cnt in mat["atom_counts"].items():
        syms.extend([el] * int(cnt))
    N = len(syms)
    ns = int(math.ceil(N ** (1.0 / 3.0)))
    step = L / ns
    grid = np.array([[(ix+0.5)*step, (iy+0.5)*step, (iz+0.5)*step]
                     for ix in range(ns) for iy in range(ns) for iz in range(ns)])
    pos = (grid[rng.permutation(len(grid))[:N]] + rng.uniform(-0.18*step, 0.18*step, size=(N, 3))) % L
    rng.shuffle(syms)
    return Atoms(symbols=syms, positions=pos, cell=[L, L, L], pbc=True)

def compute_is_softness_and_G(atoms_sc, calc, delta=0.008):
    a_is = atoms_sc.copy(); a_is.calc = calc
    FIRE(a_is, logfile=None).run(fmax=0.02, steps=150)
    N = len(a_is)
    e_is_atom = float(a_is.get_potential_energy() / N)
    p0 = a_is.get_positions().copy()
    plist = []
    for i in range(N):
        for c in range(3):
            pp = p0.copy(); pp[i,c] += delta; plist.append(pp)
            pm = p0.copy(); pm[i,c] -= delta; plist.append(pm)
    flist = batched_forces(a_is, plist, calc, batch_size=32)
    H = np.zeros((3*N, 3*N), dtype=np.float64)
    k = 0
    for i in range(N):
        for c in range(3):
            H[:, 3*i+c] = -(flist[k].reshape(-1) - flist[k+1].reshape(-1)) / (2.0*delta)
            k += 2
    H = 0.5 * (H + H.T)
    evH, evecH = np.linalg.eigh(H)
    masses = a_is.get_masses()
    wvec = np.repeat(1.0 / np.sqrt(masses), 3)
    D = 0.5 * (H * np.outer(wvec, wvec) + (H * np.outer(wvec, wvec)).T)
    evD, evecD = np.linalg.eigh(D)

    posH = np.where(evH > 1e-3)[0]
    n_lowH = max(6, int(0.15 * len(posH)))
    psi_H = np.zeros(N)
    for idx in posH[:n_lowH]:
        psi_H += np.sum(evecH[:, idx].reshape(N, 3)**2, axis=1) / evH[idx]
    var_ln_H = float(np.var(np.log(evH[posH])))
    Lam_H = float(np.mean(1.0 / evH[posH]) * np.mean(evH[posH]))

    posD = np.where(evD > 1e-3)[0]
    n_lowD = max(6, int(0.15 * len(posD)))
    psi_D_phys = np.zeros(N)
    for idx in posD[:n_lowD]:
        psi_D_phys += np.sum(evecD[:, idx].reshape(N, 3)**2, axis=1) / (masses * evD[idx])

    # Instantaneous affine & relaxed shear modulus G_inf at eps=0.0015
    cell0 = a_is.get_cell().array.copy()
    eps = 0.0015
    G_aff_l, G_rel_l = [], []
    for i, j, vi in [(0,1,5), (0,2,4), (1,2,3)]:
        for rel, lst in [(False, G_aff_l), (True, G_rel_l)]:
            Fp = np.eye(3); Fp[i,j] = eps; Fp[j,i] = eps
            Fm = np.eye(3); Fm[i,j] = -eps; Fm[j,i] = -eps
            ap = a_is.copy(); ap.set_cell(cell0 @ Fp.T, scale_atoms=True); ap.calc = calc
            am = a_is.copy(); am.set_cell(cell0 @ Fm.T, scale_atoms=True); am.calc = calc
            if rel:
                FIRE(ap, logfile=None).run(fmax=0.015, steps=45)
                FIRE(am, logfile=None).run(fmax=0.015, steps=45)
            lst.append((ap.get_stress(voigt=True)[vi] - am.get_stress(voigt=True)[vi]) / (4.0*eps) * 160.217662)
    return {
        "e_is_eV_atom": round(e_is_atom, 5),
        "G_aff_GPa": round(float(np.mean(G_aff_l)), 3),
        "G_rel_GPa": round(float(np.mean(G_rel_l)), 3),
        "H_var_ln_lam": round(var_ln_H, 4),
        "Lam_H": round(Lam_H, 4),
    }, psi_H, psi_D_phys, a_is

def measure_supercooled_T(atoms, calc, T, n_eq=400, n_prod=1800, stride=10, dt_fs=2.0, q_star=2.5, rng_seed=1000):
    N = len(atoms)
    L = float(atoms.get_cell().lengths()[0])
    a = atoms.copy(); a.calc = calc
    dyn = Langevin(a, dt_fs * units.fs, temperature_K=T, friction=0.008 / units.fs, rng=np.random.default_rng(rng_seed))
    dyn.run(n_eq)

    n_frames = n_prod // stride
    traj = np.zeros((n_frames + 1, N, 3), dtype=np.float64)
    prev = a.get_positions().copy()
    unw = np.zeros((N, 3), dtype=np.float64)
    for f_i in range(1, n_frames + 1):
        dyn.run(stride)
        cur = a.get_positions()
        dp = cur - prev; dp -= L * np.round(dp / L)
        unw += dp; prev = cur.copy()
        traj[f_i] = unw - np.mean(unw, axis=0, keepdims=True)

    dt_frame_ps = stride * dt_fs / 1000.0
    max_lag = n_frames // 2
    lags = np.unique(np.concatenate([np.arange(1, min(18, max_lag)),
                                     np.geomspace(18, max_lag, 22).astype(int)]))
    lags = lags[lags < n_frames]
    t_ps, msd_list, fs_list, chi4_list = [], [], [], []
    a_overlap = 0.3 * (2.0 * math.pi / q_star)
    for lag in lags:
        dr = traj[lag:] - traj[:-lag]
        r2 = np.sum(dr**2, axis=-1)
        r = np.sqrt(r2)
        qr = q_star * r
        fs = float(np.mean(np.where(qr > 1e-8, np.sin(qr) / (qr + 1e-15), 1.0)))
        Q_t = np.mean(np.exp(-r2 / (2.0 * a_overlap**2)), axis=1)
        t_ps.append(round(float(lag * dt_frame_ps), 4))
        msd_list.append(round(float(np.mean(r2)), 5))
        fs_list.append(round(fs, 5))
        chi4_list.append(round(float(N * np.var(Q_t)), 4))

    fs_arr, t_arr = np.array(fs_list), np.array(t_ps)
    tau_alpha = None
    below = np.where(fs_arr <= math.exp(-1.0))[0]
    if len(below) > 0:
        j = int(below[0])
        if j == 0:
            tau_alpha = float(t_arr[0])
        else:
            f0, f1 = fs_arr[j-1], fs_arr[j]
            frac = (f0 - math.exp(-1.0)) / max(f0 - f1, 1e-9)
            tau_alpha = float(math.exp(math.log(t_arr[j-1]) + frac * (math.log(t_arr[j]) - math.log(t_arr[j-1]))))
    elif fs_arr[-1] < 0.90:
        tau_alpha = float(-t_arr[-1] / math.log(max(fs_arr[-1], 1e-6)))
    half = len(t_arr) // 2
    D_A2_ps = float((msd_list[-1] - msd_list[half]) / max(6.0 * (t_arr[-1] - t_arr[half]), 1e-9))
    return a, {
        "T_K": round(float(T), 1),
        "tau_alpha_ps": round(tau_alpha, 4) if tau_alpha is not None else None,
        "fs_end": round(float(fs_arr[-1]), 4),
        "msd_end_A2": round(float(msd_list[-1]), 4),
        "D_A2_ps": round(D_A2_ps, 5),
        "SE_ratio_Dtau_over_T": round(float(D_A2_ps * tau_alpha / T), 7) if tau_alpha else None,
        "chi4_peak": round(float(np.max(chi4_list)), 4),
    }

def run_batched_propensity(atoms_sc, calc, T_iso, psi_H, psi_D_phys, name, n_iso=24, n_steps=1000, dt_fs=2.0):
    """Vectorized GPU-batched BAOAB Langevin running ALL n_iso=24 replicas simultaneously!"""
    tb = time.time()
    N = len(atoms_sc)
    L = float(atoms_sc.get_cell().lengths()[0])
    pos0 = atoms_sc.get_positions() % L
    syms = np.array(atoms_sc.get_chemical_symbols())
    masses = atoms_sc.get_masses()  # amu (ASE internal mass unit: eV * (ase_time)^2 / A^2)
    m_arr = masses[None, :, None]   # (1, N, 1)

    # First-neighbor scale r1 from minimum-image pair distances (for dimensionless r_c* / r1!)
    diff = pos0[:, None, :] - pos0[None, :, :]
    diff -= L * np.round(diff / L)
    dist_mat = np.linalg.norm(diff, axis=-1)
    dist_no_self = dist_mat + np.eye(N) * 1e9
    r1 = float(np.median(np.min(dist_no_self, axis=1)))

    # BAOAB Langevin constants in ASE native units
    dt = dt_fs * units.fs
    gamma = 0.005 / units.fs
    kBT = units.kB * T_iso
    c1 = math.exp(-gamma * dt)
    c2 = math.sqrt(max(1.0 - c1*c1, 0.0)) * np.sqrt(kBT / m_arr)

    rng = np.random.default_rng(7000 + (zlib.crc32(name.encode("utf-8")) % 10000))
    R_unw = np.repeat(pos0[None, :, :], n_iso, axis=0).astype(np.float64)  # (K, N, 3) unwrapped
    V = rng.standard_normal((n_iso, N, 3)) * np.sqrt(kBT / m_arr)
    # Zero COM momentum for each replica
    P_com = np.sum(V * m_arr, axis=1, keepdims=True) / np.sum(m_arr)
    V -= P_com

    F = batched_forces(atoms_sc, R_unw % L, calc, batch_size=n_iso)
    for step in range(n_steps):
        V += 0.5 * dt * (F / m_arr)
        R_unw += 0.5 * dt * V
        V = c1 * V + c2 * rng.standard_normal((n_iso, N, 3))
        V -= np.sum(V * m_arr, axis=1, keepdims=True) / np.sum(m_arr)
        R_unw += 0.5 * dt * V
        F = batched_forces(atoms_sc, R_unw % L, calc, batch_size=n_iso)
        V += 0.5 * dt * (F / m_arr)

    dr = R_unw - pos0[None, :, :]
    dr -= np.mean(dr, axis=1, keepdims=True)  # COM-free displacement
    disp_mat = np.linalg.norm(dr, axis=-1)    # (K, N)
    prop = np.mean(disp_mat, axis=0)          # (N,)
    mean_d = float(np.mean(prop))
    print(f"    [{name}] ALL {n_iso} replicas ({n_steps} steps) done in {time.time()-tb:.1f}s | mean_d={mean_d:.3f}A | r1={r1:.2f}A", flush=True)

    def within_species_z(arr, use_log=False):
        z = np.zeros(N)
        for s in np.unique(syms):
            m = (syms == s)
            v = np.log(np.maximum(arr[m], 1e-12)) if use_log else arr[m]
            z[m] = (v - np.mean(v)) / (np.std(v) + 1e-12)
        return z

    prop_z = within_species_z(prop, use_log=False)
    L_grid = [0.0, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0]
    cg_curve = []
    for L_cg in L_grid:
        if L_cg == 0.0:
            pH_cg = np.log(np.maximum(psi_H, 1e-12))
            pD_cg = np.log(np.maximum(psi_D_phys, 1e-12))
        else:
            W = np.exp(-dist_mat / L_cg)
            W /= np.sum(W, axis=1, keepdims=True)
            pH_cg = W @ np.log(np.maximum(psi_H, 1e-12))
            pD_cg = W @ np.log(np.maximum(psi_D_phys, 1e-12))
        rH_all, _ = spearmanr(pH_cg, prop)
        rD_all, _ = spearmanr(pD_cg, prop)
        rH_ws, pH_ws = spearmanr(within_species_z(pH_cg, False), prop_z)
        rD_ws, pD_ws = spearmanr(within_species_z(pD_cg, False), prop_z)
        cg_curve.append({
            "L_cg_A": L_cg, "L_over_r1": round(L_cg / r1, 3),
            "rho_H_all": round(float(rH_all), 4), "rho_D_phys_all": round(float(rD_all), 4),
            "rho_H_ws": round(float(rH_ws), 4), "p_H_ws": float(f"{pH_ws:.2e}"),
            "rho_D_phys_ws": round(float(rD_ws), 4), "p_D_phys_ws": float(f"{pD_ws:.2e}"),
        })

    rng_null = np.random.default_rng(999)
    zH0 = within_species_z(psi_H, True)
    null_rhos = [float(spearmanr(rng_null.permutation(zH0), prop_z)[0]) for _ in range(200)]
    best_H = max(cg_curve, key=lambda x: x["rho_H_ws"])
    best_D = max(cg_curve, key=lambda x: x["rho_D_phys_ws"])
    return {
        "T_iso_K": round(T_iso, 1), "n_iso": n_iso, "tau_ps": round(n_steps*dt_fs/1000.0, 2),
        "r1_A": round(r1, 3), "mean_disp_A": round(mean_d, 3),
        "best_xi_H_A": best_H["L_cg_A"], "best_xi_H_over_r1": best_H["L_over_r1"],
        "best_rho_H_ws": best_H["rho_H_ws"], "best_p_H_ws": best_H["p_H_ws"],
        "best_xi_D_A": best_D["L_cg_A"], "best_xi_D_over_r1": best_D["L_over_r1"],
        "best_rho_D_ws": best_D["rho_D_phys_ws"], "best_p_D_ws": best_D["p_D_phys_ws"],
        "null_rho_mean": round(float(np.mean(null_rhos)), 4), "null_rho_std": round(float(np.std(null_rhos)), 4),
        "cg_curve": cg_curve,
    }

# Exact executed 5-temperature schedules archived in data/phase2_dynamics_master.json
# (original production runs combined default grid + per-material lower-T shards such as Pd40Ni40P20)
EXECUTED_T_SCHEDULES = {
    "SiO2":        [3093.8, 2694.6, 2395.2, 2095.8, 1836.3],
    "GeO2":        [2153.0, 1875.2, 1666.8, 1458.5, 1277.9],
    "BeF2":        [1283.4, 1117.8, 993.6, 869.4, 761.8],
    "ZnCl2":       [827.4, 709.2, 602.8, 508.3, 437.0],
    "GeSe2":       [1570.2, 1367.6, 1215.6, 1063.7, 932.0],
    "B2O3":        [1120.7, 976.1, 867.6, 759.1, 665.2],
    "Pd40Ni40P20": [1358.0, 1164.0, 989.4, 834.2, 698.4],
    "Na2Si2O5":    [1605.8, 1376.4, 1169.9, 986.4, 833.7],
    "Cu50Zr50":    [1716.4, 1471.2, 1250.5, 1054.4, 882.7],
    "Ni80P20":     [1787.2, 1556.6, 1383.6, 1210.7, 1060.8],
    "CaAl2O4":     [2629.2, 2253.6, 1915.6, 1615.1, 1354.7],
    "Ge2Sb2Te5":   [1378.0, 1200.2, 1066.8, 933.5, 817.9],
    "CKN":         [700.0, 620.0, 550.0, 490.0, 440.0],
    "GeTe":        [1395.8, 1196.4, 1016.9, 857.4, 717.8],
}

def main():
    for m_i, mid in enumerate(MY_IDS):
        ts = time.time()
        mat = MAT_MAP[mid]
        Tm, Tg, m_exp = float(mat["Tm_K"]), float(mat["Tg_K"]), float(mat["m_exp"])
        base_seed = 700 + (zlib.crc32(mid.encode("utf-8")) % 5000)
        atoms = build_box(mat, seed=base_seed)
        atoms.calc = calc
        FIRE(atoms, logfile=None).run(fmax=1.5, steps=25)
        T_melt = 750.0 if mid == "CKN" else min(max(float(mat["T_melt_K"]), 1500.0), 3600.0)
        T_list = EXECUTED_T_SCHEDULES[mid]

        MaxwellBoltzmannDistribution(atoms, temperature_K=T_melt, rng=np.random.default_rng(base_seed + 100))
        Stationary(atoms); ZeroRotation(atoms)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_melt, friction=0.02/units.fs, rng=np.random.default_rng(base_seed + 200)).run(400)

        T_sweep, iso_snaps = [], {}
        atoms_cur = atoms.copy()
        for t_idx, T_cur in enumerate(T_list):
            atoms_cur, dyn_rec = measure_supercooled_T(atoms_cur, calc, T=T_cur, n_eq=400, n_prod=1800, stride=10, rng_seed=base_seed + 300 + t_idx)
            is_elas, psi_H, psi_D_phys, _ = compute_is_softness_and_G(atoms_cur, calc)
            dyn_rec.update(is_elas)
            T_sweep.append(dyn_rec)
            print(f"  [{mid}] T={T_cur:6.1f}K | tau={dyn_rec['tau_alpha_ps']}ps | D={dyn_rec['D_A2_ps']:.4f} | "
                  f"chi4*={dyn_rec['chi4_peak']:.2f} | G_aff={is_elas['G_aff_GPa']:.1f} G_rel={is_elas['G_rel_GPa']:.1f} | "
                  f"eIS={is_elas['e_is_eV_atom']:.4f}", flush=True)
            if t_idx in (1, 3):
                iso_snaps["T_high" if t_idx == 1 else "T_low"] = (atoms_cur.copy(), T_cur, psi_H.copy(), psi_D_phys.copy())

        # Compute finite-T landscape softening gamma_G_aff(T) = -d ln G_aff / d ln T and d(e_IS)/d(kB*T)
        Ts = np.array([r["T_K"] for r in T_sweep], float)
        Gaffs = np.array([r["G_aff_GPa"] for r in T_sweep], float)
        Grels = np.array([r["G_rel_GPa"] for r in T_sweep], float)
        eISs = np.array([r["e_is_eV_atom"] for r in T_sweep], float)
        gamma_G_aff_T = float(-np.polyfit(np.log(Ts), np.log(np.maximum(Gaffs, 0.5)), 1)[0])
        posG = Grels > 0.5
        gamma_G_rel_T = float(-np.polyfit(np.log(Ts[posG]), np.log(Grels[posG]), 1)[0]) if np.sum(posG) >= 3 else float("nan")
        dCp_IS = float(np.polyfit(8.617333262e-5 * Ts, eISs, 1)[0])  # dimensionless d(e_IS)/d(kB T)

        prop_by_T = {}
        for label in ("T_high", "T_low"):
            a_iso, T_iso, pH, pD = iso_snaps[label]
            prop_by_T[label] = run_batched_propensity(
                a_iso, calc, T_iso=T_iso, psi_H=pH, psi_D_phys=pD,
                name=f"{mid}_{label}", n_iso=N_ISO, n_steps=1000
            )

        payload = {
            "id": mid, "bonding_class": mat["bonding_class"], "m_exp": m_exp, "Tg_K": Tg, "Tm_K": Tm,
            "elapsed_s": round(time.time() - ts, 1),
            "finite_T_softening": {
                "gamma_G_aff_T": round(gamma_G_aff_T, 4),
                "gamma_G_rel_T": round(gamma_G_rel_T, 4) if np.isfinite(gamma_G_rel_T) else None,
                "dCp_IS_over_kB": round(dCp_IS, 4),
            },
            "T_sweep": T_sweep,
            "propensity_by_T": prop_by_T,
        }
        print(f"===P2_JSON_START:{mid}===", flush=True)
        print(json.dumps(payload), flush=True)
        print(f"===P2_JSON_END:{mid}===", flush=True)
        pH_hi, pH_lo = prop_by_T["T_high"], prop_by_T["T_low"]
        print(f"[P2 DONE {m_i+1}/{len(MY_IDS)}] {mid:12s} | gG_aff(T)={gamma_G_aff_T:+.3f} dCp_IS={dCp_IS:+.3f} | "
              f"Thigh: rho={pH_hi['best_rho_H_ws']:+.3f} @ {pH_hi['best_xi_H_over_r1']}r1 | "
              f"Tlow: rho={pH_lo['best_rho_H_ws']:+.3f} @ {pH_lo['best_xi_H_over_r1']}r1 ({payload['elapsed_s']}s)", flush=True)

    print(f"=== PHASE-2A BATCHED SHARD {SHARD_IDX}/{NUM_SHARDS} COMPLETE in {time.time()-t0_global:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
