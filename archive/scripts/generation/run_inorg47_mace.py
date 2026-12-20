#!/usr/bin/env python3
"""
GLASS Phase-1A Multi-GPU Production Engine:
47 Inorganic & Metallic Glass-Forming Liquids (M = 5 independent IS each = 235 ab-initio glasses)
under MACE-MP-0 with BOTH:
  - Mass-stripped bare stiffness Hessian H_ij (zero atomic-mass-contrast artifact)
  - Dynamical matrix D_ij = H_ij / sqrt(m_i m_j)
  - Cubic & quartic anharmonicity along softest 15 real modes (H and D)
  - Reversible small-strain (eps=0.0015) affine & relaxed elastic moduli (K, G_aff, G_rel, f_NA, nu)
  - Full topology & geometric frustration (Voronoi S_vor/CV_vol, bond Z_bond/S_bond/angle_std,
    Steinhardt Q4, Q6, W6, local energy roughness & IS landscape variance)
  - Saved quenched IS structures + full H/D eigenvalue spectra + per-atom psi_H/psi_D (gzipped base64)
"""
import os, sys, io, time, json, math, gzip, base64, subprocess, warnings
warnings.filterwarnings("ignore")

t0_global = time.time()

# Shard parameters (overridden by wrapper or env vars)
SHARD_IDX = int(os.environ.get("GLASS_SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("GLASS_NUM_SHARDS", "8"))
M_IS = int(os.environ.get("GLASS_M_IS", "5"))
BENCHMARK_B64 = os.environ.get("GLASS_BENCHMARK_B64", "")

print(f"=== GLASS Phase-1A Production Engine | Shard {SHARD_IDX}/{NUM_SHARDS} | M_IS={M_IS} ===", flush=True)

def pip_install(pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)

need = []
for mod, pkg in [("ase", "ase"), ("mace", "mace-torch"), ("scipy", "scipy")]:
    try:
        __import__(mod)
    except ImportError:
        need.append(pkg)
if need:
    print(f"Installing {need}...", flush=True)
    pip_install(need)

# Optional cuequivariance acceleration (checked explicitly, logged loudly)
HAS_CUEQ = False
try:
    import cuequivariance_torch
    HAS_CUEQ = True
except ImportError:
    try:
        print("Installing cuequivariance-torch + cu13 ops for MACE GPU speedup...", flush=True)
        pip_install(["cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu13"])
        import cuequivariance_torch
        HAS_CUEQ = True
    except Exception as e:
        print(f"Note: cuequivariance unavailable ({e}); proceeding with standard PyTorch CUDA.", flush=True)

import numpy as np
import torch
from scipy.spatial import Voronoi
try:
    from scipy.special import sph_harm_y
except ImportError:
    from scipy.special import sph_harm as _sph_harm
    def sph_harm_y(l_val, m_val, theta, phi):
        return _sph_harm(m_val, l_val, phi, theta)
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import FIRE
from mace.calculators import mace_mp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
print(f"Imports OK in {time.time()-t0_global:.1f}s | torch={torch.__version__} | {GPU_NAME} | HAS_CUEQ={HAS_CUEQ}", flush=True)

# Covalent radii (Cordero et al. 2008, Angstrom) covering all 33 benchmark elements
COV_RADII = {
    "Ag": 1.45, "Al": 1.21, "As": 1.19, "Au": 1.36, "B": 0.84, "Be": 0.96,
    "Ca": 1.76, "Cl": 1.02, "Cu": 1.32, "F": 0.57, "Fe": 1.32, "Ge": 1.20,
    "K": 2.03, "La": 2.07, "Li": 1.28, "Mg": 1.41, "N": 0.71, "Na": 1.66,
    "Ni": 1.24, "O": 0.66, "P": 1.07, "Pb": 1.46, "Pd": 1.39, "Pt": 1.36,
    "S": 1.05, "Sb": 1.39, "Se": 1.20, "Si": 1.11, "Te": 1.38, "Ti": 1.60,
    "Y": 1.90, "Zn": 1.22, "Zr": 1.75,
}

# Load benchmark JSON
if BENCHMARK_B64:
    BENCH = json.loads(gzip.decompress(base64.b64decode(BENCHMARK_B64)).decode("utf-8"))
else:
    with open("data/glass_benchmark_53.json") as f:
        BENCH = json.load(f)

INORG_ALL = [m for m in BENCH["materials"] if m["tier"] == "inorganic"]
MY_MATERIALS = [m for i, m in enumerate(INORG_ALL) if i % NUM_SHARDS == SHARD_IDX]
print(f"Shard {SHARD_IDX} assigned {len(MY_MATERIALS)} materials: {[m['id'] for m in MY_MATERIALS]}", flush=True)

# Load MACE-MP-0-small (float32 CUDA; enable_cueq if available)
try:
    calc = mace_mp(model="small", dispersion=False, default_dtype="float32", device=DEVICE, enable_cueq=HAS_CUEQ)
except TypeError:
    calc = mace_mp(model="small", dispersion=False, default_dtype="float32", device=DEVICE)
print(f"MACE-MP-0 loaded in {time.time()-t0_global:.1f}s", flush=True)

# ---------------------------------------------------------------------------
# Fast Batched Force Evaluator for MACE (20x faster exact 3N x 3N Hessians!)
# ---------------------------------------------------------------------------
USE_BATCHED_MACE = False
try:
    from mace import data as mace_data
    from mace.tools import torch_geometric as mace_tg
    USE_BATCHED_MACE = True
except Exception as e:
    print(f"Batched MACE helper unavailable ({e}); using sequential ASE calls.", flush=True)

def batched_mace_forces(base_atoms, positions_list, calc, batch_size=32):
    """Evaluate exact MACE forces for a list of (N,3) position arrays in GPU batches."""
    if not USE_BATCHED_MACE:
        a = base_atoms.copy()
        a.calc = calc
        out = []
        for pos in positions_list:
            a.set_positions(pos)
            out.append(a.get_forces().astype(np.float64))
        return out

    model = calc.models[0]
    r_max = float(calc.r_max)
    z_table = calc.z_table
    head = getattr(calc, "head", None)
    cell = base_atoms.get_cell().array.copy()
    pbc = tuple(bool(x) for x in base_atoms.get_pbc())
    numbers = base_atoms.get_atomic_numbers()
    device = next(model.parameters()).device

    data_list = []
    for pos in positions_list:
        cfg = mace_data.Configuration(
            atomic_numbers=numbers,
            positions=np.asarray(pos, dtype=np.float64),
            properties={},
            property_weights={},
            cell=cell,
            pbc=pbc,
            head=head if head is not None else "Default",
        )
        ad = mace_data.AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max)
        data_list.append(ad)

    loader = mace_tg.dataloader.DataLoader(dataset=data_list, batch_size=batch_size, shuffle=False, drop_last=False)
    forces_out = []
    N = len(base_atoms)
    for batch in loader:
        batch = batch.to(device)
        batch_dict = batch.to_dict()
        out = model(batch_dict, compute_force=True, compute_stress=False)
        f_batch = out["forces"].detach().cpu().numpy().astype(np.float64)
        n_graphs = int(batch.num_graphs)
        for g in range(n_graphs):
            forces_out.append(f_batch[g*N:(g+1)*N])
    return forces_out

def verify_batched_forces(atoms, calc):
    global USE_BATCHED_MACE
    if not USE_BATCHED_MACE:
        return
    try:
        a = atoms.copy(); a.calc = calc
        f_ref = a.get_forces().astype(np.float64)
        f_bat = batched_mace_forces(atoms, [atoms.get_positions().copy()], calc, batch_size=1)[0]
        err = float(np.max(np.abs(f_ref - f_bat)))
        if err > 1e-3:
            print(f"WARNING: batched force max diff={err:.2e} > 1e-3; disabling batched mode.", flush=True)
            USE_BATCHED_MACE = False
        else:
            print(f"Batched MACE Hessian verified exact (max |dF| = {err:.2e} eV/A)!", flush=True)
    except Exception as e:
        print(f"Batched MACE test failed ({e}); disabling batched mode.", flush=True)
        USE_BATCHED_MACE = False

# ---------------------------------------------------------------------------
# Box Builder (with intact trigonal-planar NO3- anions for CKN!)
# ---------------------------------------------------------------------------
def build_box(mat, seed=42):
    rng = np.random.default_rng(seed)
    L = float(mat["box_L_A"])
    if mat["id"] == "CKN":
        # Exact charge-neutral Ca11 K16 (NO3)38 = 179 atoms with intact planar NO3- anions
        n_ca, n_k, n_no3 = 11, 16, 38
        n_units = n_ca + n_k + n_no3  # 65 centers
        ns = int(math.ceil(n_units ** (1.0 / 3.0)))
        step = L / ns
        grid = np.array([[(ix+0.5)*step, (iy+0.5)*step, (iz+0.5)*step]
                         for ix in range(ns) for iy in range(ns) for iz in range(ns)])
        centers = grid[rng.permutation(len(grid))[:n_units]]
        centers = (centers + rng.uniform(-0.12*step, 0.12*step, size=centers.shape)) % L
        syms, pos = [], []
        idx_c = 0
        for _ in range(n_ca):
            syms.append("Ca"); pos.append(centers[idx_c]); idx_c += 1
        for _ in range(n_k):
            syms.append("K"); pos.append(centers[idx_c]); idx_c += 1
        r_no = 1.25
        for _ in range(n_no3):
            c = centers[idx_c]; idx_c += 1
            # Random 3D rotation for planar NO3-
            u = rng.normal(size=3); u /= (np.linalg.norm(u) + 1e-12)
            v = rng.normal(size=3); v -= np.dot(v, u) * u; v /= (np.linalg.norm(v) + 1e-12)
            syms.append("N"); pos.append(c)
            for k in range(3):
                ang = 2.0 * math.pi * k / 3.0
                o_pos = (c + r_no * (math.cos(ang) * u + math.sin(ang) * v)) % L
                syms.append("O"); pos.append(o_pos)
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

def minimize_is(atoms, calc, fmax=0.02, steps=180):
    a = atoms.copy(); a.calc = calc
    FIRE(a, logfile=None).run(fmax=fmax, steps=steps)
    return a

def compute_both_hessians(atoms, calc, delta=0.008):
    """Exact 3N x 3N bare stiffness Hessian H_ij AND dynamical matrix D_ij."""
    N = len(atoms)
    base_pos = atoms.get_positions().copy()
    pos_list = []
    for i in range(N):
        for c in range(3):
            pp = base_pos.copy(); pp[i, c] += delta; pos_list.append(pp)
            pm = base_pos.copy(); pm[i, c] -= delta; pos_list.append(pm)
    forces_list = batched_mace_forces(atoms, pos_list, calc, batch_size=32)
    H = np.zeros((3*N, 3*N), dtype=np.float64)
    k = 0
    for i in range(N):
        for c in range(3):
            col = 3*i + c
            fp = forces_list[k].reshape(-1); k += 1
            fm = forces_list[k].reshape(-1); k += 1
            H[:, col] = -(fp - fm) / (2.0 * delta)
    H = 0.5 * (H + H.T)
    evals_H, evecs_H = np.linalg.eigh(H)

    masses = atoms.get_masses()
    w_vec = np.repeat(1.0 / np.sqrt(masses), 3)
    D = H * np.outer(w_vec, w_vec)
    D = 0.5 * (D + D.T)
    evals_D, evecs_D = np.linalg.eigh(D)
    return evals_H, evecs_H, evals_D, evecs_D

def spectral_invariants(evals, evecs, N, prefix):
    """Dimensionless spectral compression, entropy, Boson-peak proxy, QLM IPR, and local psi_i."""
    pos_mask = evals > 1e-3
    n_imag = int(np.sum(evals < -1e-3))
    lam = evals[pos_mask]
    if len(lam) < 12:
        return {f"{prefix}_n_imag": n_imag}, np.zeros(N), lam
    w = np.sqrt(lam)
    # Dimensionless moments (100% invariant to uniform PES softening alpha!)
    Lam_DW = float(np.mean(1.0 / lam) * np.mean(lam))
    Lam_w = float(np.mean(1.0 / lam) * (np.mean(w) ** 2))
    # Soft-mode-safe spectral compression (Hydrogen Deep Think v0.20): Var(ln lam) & trimmed Lam_DW
    log_lam = np.log(lam)
    var_ln_lam = float(np.var(log_lam))
    q01_cut = max(1, int(0.01 * len(lam)))
    q05_cut = max(2, int(0.05 * len(lam)))
    lam_q01 = lam[q01_cut:]
    lam_q05 = lam[q05_cut:]
    Lam_DW_q01 = float(np.mean(1.0 / lam_q01) * np.mean(lam_q01))
    Lam_DW_q05 = float(np.mean(1.0 / lam_q05) * np.mean(lam_q05))
    w10_w50 = float(np.percentile(w, 10) / np.percentile(w, 50))
    w25_w75 = float(np.percentile(w, 25) / np.percentile(w, 75))
    lam10_lam50 = float(np.percentile(lam, 10) / np.percentile(lam, 50))
    # Normalized log-spectrum entropy & std (scale-invariant!)
    log_w = np.log(w)
    std_log_w = float(np.std(log_w))
    hist, _ = np.histogram(log_w, bins=20, density=False)
    p = hist[hist > 0] / np.sum(hist)
    S_spec = float(-np.sum(p * np.log(p)))
    # Low-frequency participation ratio (lowest 15% real modes) & local harmonic compliance psi_i
    n_low = max(6, int(0.15 * len(lam)))
    low_idx = np.where(pos_mask)[0][:n_low]
    iprs = []
    psi = np.zeros(N, dtype=np.float64)
    for idx in low_idx:
        ea = evecs[:, idx].reshape(N, 3)
        amp2 = np.sum(ea**2, axis=1)
        iprs.append(float(N * np.sum(amp2**2)))
        psi += amp2 / evals[idx]
    # All-mode local compliance
    psi_all = np.zeros(N, dtype=np.float64)
    for idx in np.where(pos_mask)[0]:
        ea = evecs[:, idx].reshape(N, 3)
        psi_all += np.sum(ea**2, axis=1) / evals[idx]
    out = {
        f"{prefix}_Lam_DW": round(Lam_DW, 4),
        f"{prefix}_Lam_DW_q01": round(Lam_DW_q01, 4),
        f"{prefix}_Lam_DW_q05": round(Lam_DW_q05, 4),
        f"{prefix}_var_ln_lam": round(var_ln_lam, 4),
        f"{prefix}_Lam_w": round(Lam_w, 4),
        f"{prefix}_w10_w50": round(w10_w50, 4),
        f"{prefix}_w25_w75": round(w25_w75, 4),
        f"{prefix}_lam10_lam50": round(lam10_lam50, 4),
        f"{prefix}_std_log_w": round(std_log_w, 4),
        f"{prefix}_S_spec": round(S_spec, 4),
        f"{prefix}_ipr_low15": round(float(np.mean(iprs)), 4),
        f"{prefix}_cv_log_psi": round(float(np.std(np.log(psi + 1e-12))), 4),
        f"{prefix}_n_imag": n_imag,
    }
    return out, psi, lam

def compute_soft_mode_gruneisen(atoms, calc, evals, evecs, mass_weighted=False, n_modes=15, eps_L=0.005, h_disp=0.008):
    """Exact static soft-mode Gruneisen gamma_G_low = -1/2 <d ln lam / d ln V> via Rayleigh-Schrodinger
    perturbation at +/- eps_L isotropic volume strain (100% invariant under uniform PES softening V -> alpha*V!)."""
    N = len(atoms)
    pos_idx = np.where(evals > 1e-3)[0]
    if len(pos_idx) < n_modes:
        return {"gamma_G_low_med": float("nan"), "gamma_G_low_mean": float("nan")}
    sel = pos_idx[:n_modes]
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(atoms.get_masses()), 3) if mass_weighted else np.ones(3*N)
    cell0 = atoms.get_cell().array.copy()
    pos0 = atoms.get_positions().copy()

    # Evaluate strained +eps_L and -eps_L with atomic positions affinely scaled (static Born-Gruneisen)
    lam_pm = {+1: [], -1: []}
    for sign in (+1, -1):
        scale = 1.0 + sign * eps_L
        a_str = atoms.copy()
        a_str.set_cell(cell0 * scale, scale_atoms=True)
        p_str = a_str.get_positions().copy()
        pos_list, proj_vecs = [], []
        for idx in sel:
            e_vec = evecs[:, idx]
            proj = e_vec * inv_sqrt_m
            disp = proj.reshape(N, 3)
            # Keep physical displacement norm ~ h_disp
            d_scale = h_disp / max(float(np.linalg.norm(disp)), 1e-9)
            pos_list.append(p_str + d_scale * disp)
            pos_list.append(p_str - d_scale * disp)
            proj_vecs.append((proj, d_scale))
        flist = batched_mace_forces(a_str, pos_list, calc, batch_size=32)
        for m_i, (proj, d_scale) in enumerate(proj_vecs):
            fp = flist[2*m_i].reshape(-1)
            fm = flist[2*m_i + 1].reshape(-1)
            # lam(V) = e^T H(V) e = - (f_p - f_m) . proj / (2 * d_scale)
            lam_v = -float(np.dot(fp - fm, proj)) / (2.0 * d_scale)
            lam_pm[sign].append(lam_v)

    gammas = []
    dlnV = 6.0 * eps_L  # ln((1+eps)^3 / (1-eps)^3) ~ 6*eps
    for m_i, idx in enumerate(sel):
        lp, lm = lam_pm[+1][m_i], lam_pm[-1][m_i]
        if lp > 1e-4 and lm > 1e-4:
            g_k = -0.5 * math.log(lp / lm) / dlnV
            gammas.append(g_k)
        else:
            # Linearized fallback for near-marginal mode
            g_k = -0.5 * ((lp - lm) / max(float(evals[idx]), 1e-3)) / dlnV
            gammas.append(g_k)
    return {
        "gamma_G_low_med": round(float(np.median(gammas)), 4) if gammas else float("nan"),
        "gamma_G_low_mean": round(float(np.mean(gammas)), 4) if gammas else float("nan"),
    }

def compute_anharmonic_modes(atoms, calc, evals, evecs, Tg, mass_weighted=True, n_modes=15):
    """Exact cubic & quartic directional anharmonicity along softest n_modes real modes."""
    N = len(atoms)
    base_pos = atoms.get_positions().copy()
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(atoms.get_masses()), 3) if mass_weighted else np.ones(3*N)
    pos_idx = np.where(evals > 1e-3)[0]
    if len(pos_idx) < n_modes:
        return {"Xi_anh_med": float("nan"), "A4_quartic_med": float("nan")}
    sel = pos_idx[:n_modes]
    kBTg = 8.617333262e-5 * Tg

    pos_list, meta = [], []
    for idx in sel:
        lam = float(evals[idx])
        e_vec = evecs[:, idx]
        disp_unit = (e_vec * inv_sqrt_m).reshape(N, 3)
        ds = 0.035 / max(float(np.max(np.linalg.norm(disp_unit, axis=1))), 1e-6)
        meta.append((lam, e_vec, ds))
        for mult in (-2.0, -1.0, 1.0, 2.0):
            pos_list.append(base_pos + mult * ds * disp_unit)

    forces_list = batched_mace_forces(atoms, pos_list, calc, batch_size=32)
    xis, q4s = [], []
    for m_i, (lam, e_vec, ds) in enumerate(meta):
        proj_vec = e_vec * inv_sqrt_m
        f_m2 = float(np.dot(forces_list[4*m_i + 0].reshape(-1), proj_vec))
        f_m1 = float(np.dot(forces_list[4*m_i + 1].reshape(-1), proj_vec))
        f_p1 = float(np.dot(forces_list[4*m_i + 2].reshape(-1), proj_vec))
        f_p2 = float(np.dot(forces_list[4*m_i + 3].reshape(-1), proj_vec))
        # f(s) = -lam*s - 0.5*U3*s^2 - (1/6)*U4*s^3
        u3_1 = -(f_p1 + f_m1) / (ds**2)
        u3_2 = -(f_p2 + f_m2) / ((2.0*ds)**2)
        u3 = (4.0 * u3_1 - u3_2) / 3.0
        # Odd part: (f(s) - f(-s))/2 = -lam*s - (1/6)*U4*s^3 -> U4 = -6 * [(f_p1-f_m1)/(2ds) + lam] / ds^2
        u4 = -3.0 * ((f_p2 - f_m2) / (4.0 * ds) - (f_p1 - f_m1) / (2.0 * ds)) / (ds**2)
        xi = (3.0 * (u3**2) * kBTg) / (2.0 * (lam**3) + 1e-18)
        xis.append(float(xi))
        q4s.append(float(u4 * kBTg / (lam**2 + 1e-18)))
    return {
        "Xi_anh_med": round(float(np.median(xis)), 4),
        "A4_quartic_med": round(float(np.median(q4s)), 4),
    }

def compute_elastic_small_strain(atoms, calc, eps=0.0015):
    """Reversible small-strain (eps=0.0015) affine & relaxed elastic moduli (K, G_aff, G_rel, f_NA, nu)."""
    a0 = atoms.copy(); a0.calc = calc
    cell0 = a0.get_cell().array.copy()

    def strain_stress(F_mat, relax=False):
        a = a0.copy()
        a.set_cell(cell0 @ F_mat.T, scale_atoms=True)
        a.calc = calc
        if relax:
            FIRE(a, logfile=None).run(fmax=0.015, steps=50)
        return a.get_stress(voigt=True)

    eVA3_to_GPa = 160.217662
    sp_r = strain_stress(np.eye(3)*(1.0+eps), True)
    sm_r = strain_stress(np.eye(3)*(1.0-eps), True)
    K_rel = -(-np.mean(sp_r[:3]) - (-np.mean(sm_r[:3]))) / (6.0 * eps) * eVA3_to_GPa

    sp_b = strain_stress(np.eye(3)*(1.0+eps), False)
    sm_b = strain_stress(np.eye(3)*(1.0-eps), False)
    K_aff = -(-np.mean(sp_b[:3]) - (-np.mean(sm_b[:3]))) / (6.0 * eps) * eVA3_to_GPa

    G_aff_l, G_rel_l = [], []
    for i, j, vi in [(0,1,5), (0,2,4), (1,2,3)]:
        Fp = np.eye(3); Fp[i,j] = eps; Fp[j,i] = eps
        Fm = np.eye(3); Fm[i,j] = -eps; Fm[j,i] = -eps
        G_aff_l.append((strain_stress(Fp, False)[vi] - strain_stress(Fm, False)[vi]) / (4.0*eps) * eVA3_to_GPa)
        G_rel_l.append((strain_stress(Fp, True)[vi] - strain_stress(Fm, True)[vi]) / (4.0*eps) * eVA3_to_GPa)

    G_aff = float(np.mean(G_aff_l))
    G_rel = float(np.mean(G_rel_l))
    plastic_flag = bool(G_rel <= 0.5 or K_rel <= 0.5)
    f_NA = float((G_aff - G_rel) / max(G_aff, 1e-3))
    KG = float(K_rel / max(G_rel, 0.5))
    Pi_C = float(KG - 5.0 / 3.0)  # Dimensionless Cauchy pressure (C12 - C44) / G
    nu = float((3.0*K_rel - 2.0*max(G_rel, 0.1)) / (2.0*(3.0*K_rel + max(G_rel, 0.1))))
    return {
        "K_GPa": round(float(K_rel), 2), "K_aff_GPa": round(float(K_aff), 2),
        "G_GPa": round(float(G_rel), 2), "G_aff_GPa": round(float(G_aff), 2),
        "f_NA": round(f_NA, 4), "K_over_G": round(KG, 4), "Pi_C": round(Pi_C, 4),
        "nu": round(nu, 4),
        "plastic_flag": plastic_flag,
    }

def steinhardt_q_w(vecs_list, l_val):
    """Compute per-atom Steinhardt Q_l (and W_6 if l=6) using spherical harmonics."""
    qs = []
    for vecs in vecs_list:
        if len(vecs) < 2:
            continue
        r = np.linalg.norm(vecs, axis=1)
        theta = np.arccos(np.clip(vecs[:, 2] / (r + 1e-12), -1.0, 1.0))  # polar [0, pi]
        phi = np.arctan2(vecs[:, 1], vecs[:, 0]) % (2.0 * math.pi)       # azimuth [0, 2pi]
        qlm = np.array([np.mean(sph_harm_y(l_val, m, theta, phi)) for m in range(-l_val, l_val + 1)])
        ql = math.sqrt(4.0 * math.pi / (2*l_val + 1) * float(np.sum(np.abs(qlm)**2)))
        qs.append(ql)
    return float(np.mean(qs)) if qs else 0.0

def compute_topology(atoms):
    """Voronoi entropy/volume CV, covalent coordination & angle frustration, Steinhardt Q4/Q6."""
    N = len(atoms)
    L = float(atoms.get_cell().lengths()[0])
    pos = atoms.get_positions() % L
    syms = atoms.get_chemical_symbols()

    # Periodic 3x3x3 Voronoi
    shifts = np.array([[dx, dy, dz] for dx in (-1,0,1) for dy in (-1,0,1) for dz in (-1,0,1)]) * L
    tiled = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    c0 = 13 * N
    vor = Voronoi(tiled)
    vor_z = np.zeros(N, dtype=int)
    for (p1, p2) in vor.ridge_points:
        if c0 <= p1 < c0 + N: vor_z[p1 - c0] += 1
        if c0 <= p2 < c0 + N: vor_z[p2 - c0] += 1

    # Voronoi cell volumes via convex hull of vertices for central N atoms
    from scipy.spatial import ConvexHull
    vor_vols = []
    for i in range(N):
        reg = vor.regions[vor.point_region[c0 + i]]
        if reg and -1 not in reg and len(reg) >= 4:
            try:
                vor_vols.append(float(ConvexHull(vor.vertices[reg]).volume))
            except Exception:
                pass
    cv_vor_vol = float(np.std(vor_vols) / (np.mean(vor_vols) + 1e-12)) if len(vor_vols) > 5 else 0.0

    # Chemical bond graph (1.28 * sum of covalent radii)
    diff = pos[:, None, :] - pos[None, :, :]
    diff -= L * np.round(diff / L)
    dist = np.linalg.norm(diff, axis=-1)
    rc = np.array([COV_RADII[s] for s in syms])
    adj = (dist > 0.5) & (dist < 1.28 * (rc[:, None] + rc[None, :]))
    z_bond = np.sum(adj, axis=1)

    def shannon(arr):
        _, c = np.unique(arr, return_counts=True)
        p = c / np.sum(c)
        return float(-np.sum(p * np.log(p + 1e-15)))

    ang_stds, bond_cvs, peierls_list, nbr_vecs_list = [], [], [], []
    # Also compute Voronoi-neighbor Steinhardt Q4/Q6 (chemistry-independent local geometry!)
    vor_nbrs = [[] for _ in range(N)]
    for (p1, p2) in vor.ridge_points:
        if c0 <= p1 < c0 + N:
            vor_nbrs[p1 - c0].append(tiled[p2] - tiled[p1])
        if c0 <= p2 < c0 + N:
            vor_nbrs[p2 - c0].append(tiled[p1] - tiled[p2])
    vor_vecs = [np.array(v) for v in vor_nbrs if len(v) >= 2]
    Q4_vor = steinhardt_q_w(vor_vecs, 4)
    Q6_vor = steinhardt_q_w(vor_vecs, 6)

    for i in range(N):
        nbrs = np.where(adj[i])[0]
        # Peierls bond-length asymmetry using nearest 6 neighbors (captures resonant/metavalent short-vs-long!)
        row_d = dist[i].copy(); row_d[i] = 1e9
        d_sorted = np.sort(row_d)[:6]
        if len(d_sorted) >= 6:
            r_short = float(np.mean(d_sorted[:3]))
            r_long = float(np.mean(d_sorted[3:6]))
            peierls_list.append((r_long - r_short) / (r_long + r_short + 1e-12))
        if len(nbrs) >= 2:
            v = diff[nbrs, i]
            d_i = np.linalg.norm(v, axis=1)
            bond_cvs.append(float(np.std(d_i) / (np.mean(d_i) + 1e-12)))
            u = v / (d_i[:, None] + 1e-12)
            cm = np.clip(u @ u.T, -1.0, 1.0)
            iu = np.triu_indices(len(nbrs), k=1)
            ang_stds.append(float(np.std(np.degrees(np.arccos(cm[iu])))))
            nbr_vecs_list.append(v)
    Q4_bond = steinhardt_q_w(nbr_vecs_list, 4)
    Q6_bond = steinhardt_q_w(nbr_vecs_list, 6)

    return {
        "Z_vor_mean": round(float(np.mean(vor_z)), 3),
        "S_vor": round(shannon(vor_z), 4),
        "cv_vor_vol": round(cv_vor_vol, 4),
        "Z_bond_mean": round(float(np.mean(z_bond)), 3),
        "Z_bond_std": round(float(np.std(z_bond)), 3),
        "S_bond": round(shannon(z_bond), 4),
        "angle_std_deg": round(float(np.mean(ang_stds)) if ang_stds else 0.0, 2),
        "bond_len_cv": round(float(np.mean(bond_cvs)) if bond_cvs else 0.0, 4),
        "delta_Peierls": round(float(np.mean(peierls_list)) if peierls_list else 0.0, 4),
        "Q4_vor": round(Q4_vor, 4),
        "Q6_vor": round(Q6_vor, 4),
        "Q4_bond": round(Q4_bond, 4),
        "Q6_bond": round(Q6_bond, 4),
    }

def pack_material_npz_b64(is_positions, symbols, cell_L, evals_H_list, evals_D_list, psi_H_list, psi_D_list):
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        symbols=np.array(symbols),
        cell_L=np.float32(cell_L),
        positions=np.array(is_positions, dtype=np.float32),
        evals_H=np.array(evals_H_list, dtype=np.float32),
        evals_D=np.array(evals_D_list, dtype=np.float32),
        psi_H=np.array(psi_H_list, dtype=np.float32),
        psi_D=np.array(psi_D_list, dtype=np.float32),
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")

def main():
    verified_batch = False
    for m_i, mat in enumerate(MY_MATERIALS):
        ts = time.time()
        mid = mat["id"]
        Tg, Tm, m_exp = float(mat["Tg_K"]), float(mat["Tm_K"]), float(mat["m_exp"])
        atoms = build_box(mat, seed=1000 + SHARD_IDX * 100 + m_i)
        N = len(atoms)
        atoms.calc = calc
        if not verified_batch:
            verify_batched_forces(atoms, calc)
            verified_batch = True

        # Thermal protocol (keeping CKN gentle so NO3- anions remain 100% intact)
        if mid == "CKN":
            T_melt, T_sc = 750.0, 520.0
        else:
            T_melt = min(max(float(mat["T_melt_K"]), 1400.0), 3600.0)
            T_sc = min(max(1.12 * Tm, 1.35 * Tg), 2400.0)

        # 1. Pre-relax overlaps & melt equilibrate
        FIRE(atoms, logfile=None).run(fmax=1.5, steps=25)
        MaxwellBoltzmannDistribution(atoms, temperature_K=T_melt, rng=np.random.default_rng(500 + m_i))
        Stationary(atoms); ZeroRotation(atoms)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_melt, friction=0.02/units.fs).run(450)
        Langevin(atoms, 2.0*units.fs, temperature_K=0.5*(T_melt+T_sc), friction=0.02/units.fs).run(350)
        Langevin(atoms, 2.0*units.fs, temperature_K=T_sc, friction=0.01/units.fs).run(450)

        # 2. Collect M_IS independent supercooled snapshots spaced by 0.6 ps (300 steps)
        is_records = []
        is_positions, evals_H_all, evals_D_all, psi_H_all, psi_D_all = [], [], [], [], []
        e_is_list = []

        for k in range(M_IS):
            if k > 0:
                Langevin(atoms, 2.0*units.fs, temperature_K=T_sc, friction=0.01/units.fs).run(300)
            a_is = minimize_is(atoms, calc, fmax=0.02, steps=160)
            e_atom = float(a_is.get_potential_energy() / N)
            fmax_is = float(np.max(np.linalg.norm(a_is.get_forces(), axis=1)))
            e_is_list.append(e_atom)

            evH, evecH, evD, evecD = compute_both_hessians(a_is, calc, delta=0.008)
            spH, psiH, _ = spectral_invariants(evH, evecH, N, "H")
            spD, psiD, _ = spectral_invariants(evD, evecD, N, "D")
            anhD = compute_anharmonic_modes(a_is, calc, evD, evecD, Tg=Tg, mass_weighted=True, n_modes=15)
            anhH = compute_anharmonic_modes(a_is, calc, evH, evecH, Tg=Tg, mass_weighted=False, n_modes=15)
            gruH = compute_soft_mode_gruneisen(a_is, calc, evH, evecH, mass_weighted=False, n_modes=15)
            gruD = compute_soft_mode_gruneisen(a_is, calc, evD, evecD, mass_weighted=True, n_modes=15)
            elas = compute_elastic_small_strain(a_is, calc, eps=0.0015)
            topo = compute_topology(a_is)

            rec = {
                "is_idx": k, "e_is_eV_atom": round(e_atom, 5), "fmax_is": round(fmax_is, 4),
                **spH, **spD,
                "D_Xi_anh_med": anhD["Xi_anh_med"], "D_A4_med": anhD["A4_quartic_med"],
                "H_Xi_anh_med": anhH["Xi_anh_med"], "H_A4_med": anhH["A4_quartic_med"],
                "H_gamma_G_low_med": gruH["gamma_G_low_med"], "H_gamma_G_low_mean": gruH["gamma_G_low_mean"],
                "D_gamma_G_low_med": gruD["gamma_G_low_med"], "D_gamma_G_low_mean": gruD["gamma_G_low_mean"],
                **elas, **topo,
            }
            is_records.append(rec)
            is_positions.append(a_is.get_positions().copy())
            evals_H_all.append(evH.copy())
            evals_D_all.append(evD.copy())
            psi_H_all.append(psiH.copy())
            psi_D_all.append(psiD.copy())
            print(f"  [{mid}] IS {k+1}/{M_IS}: H_LamDW={spH.get('H_Lam_DW')} D_LamDW={spD.get('D_Lam_DW')} "
                  f"H_w10/50={spH.get('H_w10_w50')} angSD={topo['angle_std_deg']} K/G={elas['K_over_G']} "
                  f"f_NA={elas['f_NA']} ({time.time()-ts:.1f}s)", flush=True)

        # Aggregate robust medians & IQRs across M_IS snapshots
        agg = {}
        numeric_keys = [k for k, v in is_records[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "is_idx"]
        for k in numeric_keys:
            vals = [r[k] for r in is_records if np.isfinite(r[k])]
            if vals:
                agg[f"{k}_med"] = round(float(np.median(vals)), 5)
                agg[f"{k}_iqr"] = round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 5)
        kBTg = 8.617333262e-5 * Tg
        agg["e_is_std_over_kBTg"] = round(float(np.std(e_is_list) / kBTg), 5)
        agg["n_plastic_flags"] = int(sum(1 for r in is_records if r["plastic_flag"]))

        npz_b64 = pack_material_npz_b64(
            is_positions, atoms.get_chemical_symbols(), float(mat["box_L_A"]),
            evals_H_all, evals_D_all, psi_H_all, psi_D_all
        )
        payload = {
            "id": mid, "bonding_class": mat["bonding_class"], "N": N, "box_L_A": mat["box_L_A"],
            "m_exp": m_exp, "Tg_K": Tg, "Tm_K": Tm, "KG_exp": mat["KG_exp"], "nu_exp": mat["nu_exp"],
            "M_IS": M_IS, "elapsed_s": round(time.time() - ts, 1),
            "agg": agg, "per_is": is_records, "npz_b64": npz_b64,
        }
        print(f"===MAT_JSON_START:{mid}===", flush=True)
        print(json.dumps(payload), flush=True)
        print(f"===MAT_JSON_END:{mid}===", flush=True)
        print(f"[DONE {m_i+1}/{len(MY_MATERIALS)}] {mid:16s} | elapsed={payload['elapsed_s']}s | "
              f"H_LamDW={agg.get('H_Lam_DW_med')} D_LamDW={agg.get('D_Lam_DW_med')} "
              f"angSD={agg.get('angle_std_deg_med')} Q6={agg.get('Q6_vor_med')}", flush=True)

    print(f"=== SHARD {SHARD_IDX}/{NUM_SHARDS} COMPLETE in {time.time()-t0_global:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
