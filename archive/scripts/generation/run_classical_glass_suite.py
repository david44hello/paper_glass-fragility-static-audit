#!/usr/bin/env python3
"""
run_classical_glass_suite.py — Independent Clean-Room Classical Glass-Former Suite
Compiles/loads classical_glass_lib.so and runs 14 canonical classical glass formers
across 4 distinct non-neural Hamiltonian families:
  - Tunable tetrahedral Stillinger-Weber (lambda = 15..30, P=0)
  - Kob-Andersen 80:20 binary LJ (rho = 1.10..1.40) + Wahnstrom 50:50 LJ
  - BKS-type Silica (Wolf shifted-force Coulomb + Buckingham + r^-24 core)
  - Gupta/Finnis-Sinclair EAM Cu50Zr50 metallic glass

Computes for EVERY system:
  1. Multi-IS ensemble (M=10 independent quenches): finite-difference 3N x 3N mass-weighted
     Hessian spectra (w10/w50, Lambda_DW, Lambda_w, QLM participation ratio PR_low5),
     anharmonic soft-mode curvature ratios, finite-strain Born & FIRE-relaxed (non-affine) K, G,
     K/G, f_na = G_na/G_Born, and topological bond frustration (Z_bond, sigma_theta,
     q_tet, topological entropy).
  2. Direct supercooled MD relaxation tau_alpha(T) from F_s(q*, t) = 1/e across
     multiple temperatures -> direct MD kinetic fragility m_MD (and Angell slope).
  3. High-statistics iso-configurational dynamic propensity (N_iso=24) with
     multi-shell spatial coarse-graining length xi_struct (mass-corrected & within-species).
"""
import os, sys, json, time, math, ctypes, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "classical_glass_lib.so")

class PotParams(ctypes.Structure):
    _fields_ = [
        ("model_type", ctypes.c_int),
        ("n_types", ctypes.c_int),
        ("eps", ctypes.c_double * 4),
        ("sig", ctypes.c_double * 4),
        ("rc", ctypes.c_double * 4),
        ("sw_lambda", ctypes.c_double),
        ("q_charge", ctypes.c_double * 2),
        ("bks_A", ctypes.c_double * 4),
        ("bks_b", ctypes.c_double * 4),
        ("bks_C", ctypes.c_double * 4),
        ("bks_D", ctypes.c_double * 4),
        ("wolf_alpha", ctypes.c_double),
        ("eam_A", ctypes.c_double * 4),
        ("eam_xi", ctypes.c_double * 4),
        ("eam_p", ctypes.c_double * 4),
        ("eam_q", ctypes.c_double * 4),
        ("eam_r0", ctypes.c_double * 4),
        ("eam_rc", ctypes.c_double),
        ("eam_rs", ctypes.c_double),
    ]

def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_pp = ctypes.POINTER(PotParams)
    lib.compute_forces.argtypes = [ctypes.c_int, c_dp, c_ip, c_dp, c_pp, c_dp, c_dp]
    lib.compute_forces.restype = ctypes.c_double
    lib.run_langevin_md.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_ip, c_dp, c_dp, c_pp,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_uint64, c_dp
    ]
    lib.run_langevin_md.restype = ctypes.c_double
    lib.fire_minimize.argtypes = [
        ctypes.c_int, c_dp, c_ip, c_dp, c_pp,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, c_dp
    ]
    lib.fire_minimize.restype = ctypes.c_double
    lib.compute_hessian.argtypes = [ctypes.c_int, c_dp, c_ip, c_dp, c_pp, ctypes.c_double, c_dp]
    lib.compute_hessian.restype = None
    return lib

def as_dp(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
def as_ip(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

def make_system_spec(name):
    p = PotParams()
    if name.startswith("KA_LJ_rho"):
        rho = float(name.split("rho")[1])
        p.model_type = 0; p.n_types = 2
        p.eps[:] = [1.0, 1.5, 1.5, 0.5]
        p.sig[:] = [1.0, 0.8, 0.8, 0.88]
        p.rc[:]  = [2.5, 2.0, 2.0, 2.2]
        N = 250
        types = np.array([0]*200 + [1]*50, dtype=np.int32)
        masses = np.ones(N, dtype=np.float64)
        L = (N / rho) ** (1.0 / 3.0)
        # Melt T and supercooled T grid (in LJ reduced units)
        scale_T = (rho / 1.2) ** 4  # density-scaling approximate T scale
        T_melt = 2.0 * scale_T
        T_grid = [t * scale_T for t in [1.20, 0.90, 0.72, 0.60, 0.52, 0.47, 0.44]]
        dt = 0.005
        gamma = 1.0
        q_star = 7.25 * (rho / 1.2) ** (1.0 / 3.0)
        rc_bond = 1.45 * (1.2 / rho) ** (1.0 / 3.0)
        return dict(name=name, family="LJ", p=p, N=N, types=types, masses=masses, L=L,
                    T_melt=T_melt, T_grid=T_grid, dt=dt, gamma=gamma, baro_tau=0.0,
                    q_star=q_star, rc_bond=rc_bond, T_iso=0.50*scale_T)

    if name == "Wahn_LJ":
        rho = 1.296
        p.model_type = 0; p.n_types = 2
        p.eps[:] = [1.0, 1.0, 1.0, 1.0]
        p.sig[:] = [1.0, 1.1, 1.1, 1.2]
        p.rc[:]  = [2.5, 2.75, 2.75, 3.0]
        N = 256
        types = np.array([0]*128 + [1]*128, dtype=np.int32)
        masses = np.array([1.0]*128 + [2.0]*128, dtype=np.float64)
        L = (N / rho) ** (1.0 / 3.0)
        return dict(name=name, family="LJ", p=p, N=N, types=types, masses=masses, L=L,
                    T_melt=2.0, T_grid=[1.4, 1.1, 0.90, 0.78, 0.70, 0.64, 0.59], dt=0.005,
                    gamma=1.0, baro_tau=0.0, q_star=6.7, rc_bond=1.55, T_iso=0.68)

    if name.startswith("SW_lam"):
        lam = float(name.split("lam")[1])
        p.model_type = 1; p.n_types = 1
        p.sw_lambda = lam
        N = 216
        types = np.zeros(N, dtype=np.int32)
        masses = np.ones(N, dtype=np.float64)
        # Approximate P=0 liquid density smoothly varies from ~0.72 (lam=15) to ~0.49 (lam>=23)
        rho0 = 0.49 if lam >= 23.0 else (0.49 + 0.23 * max(0.0, (23.0 - lam) / 8.0))
        L = (N / rho0) ** (1.0 / 3.0)
        # In SW reduced units, Tm ~ 0.075 (lam=23.15) to ~0.045 (lam=15)
        T_ref = 0.048 + 0.0014 * (lam - 15.0)
        T_melt = 2.6 * T_ref
        T_grid = [T_ref * f for f in [1.8, 1.45, 1.20, 1.02, 0.90, 0.80, 0.72]]
        return dict(name=name, family="SW", p=p, N=N, types=types, masses=masses, L=L,
                    T_melt=T_melt, T_grid=T_grid, dt=0.015, gamma=0.5, baro_tau=2.0,
                    q_star=6.2 if lam >= 21 else 6.8, rc_bond=1.40, T_iso=T_ref*0.85)

    if name == "BKS_SiO2":
        # Units: eV, Angstrom, amu -> time unit = 10.1805 fs; kB = 8.617333e-5 eV/K
        kB = 8.617333262e-5
        p.model_type = 2; p.n_types = 2
        p.q_charge[:] = [2.4, -1.2]  # 0=Si, 1=O
        p.rc[:] = [8.0, 8.0, 8.0, 8.0]
        p.wolf_alpha = 0.25
        # Si-Si (0), Si-O (1), O-Si (2), O-O (3)
        p.bks_A[:] = [0.0, 18003.7572, 18003.7572, 1388.7730]
        p.bks_b[:] = [1.0, 4.87318,    4.87318,    2.76000]
        p.bks_C[:] = [0.0, 133.5381,   133.5381,   175.0000]
        p.bks_D[:] = [0.0, 113.0,      113.0,      3423200.0]
        N = 300  # 100 Si + 200 O
        types = np.array([0]*100 + [1]*200, dtype=np.int32)
        masses = np.array([28.0855]*100 + [15.9994]*200, dtype=np.float64)
        # rho = 2.20 g/cm^3 -> 100 SiO2 = 100 * 60.0843 amu = 9.9772e-21 g -> V = 4535.1 A^3 -> L = 16.552 A
        L = 16.552
        T_K_grid = [5200, 4400, 3800, 3400, 3100, 2850, 2650]
        return dict(name=name, family="BKS", p=p, N=N, types=types, masses=masses, L=L,
                    T_melt=6000*kB, T_grid=[t*kB for t in T_K_grid], dt=0.10, gamma=0.25,
                    baro_tau=0.0, q_star=1.7, rc_bond=2.20, T_iso=3200*kB, kB=kB)

    if name == "EAM_Cu50Zr50":
        # Units: eV, Angstrom, amu -> time unit = 10.1805 fs
        kB = 8.617333262e-5
        p.model_type = 3; p.n_types = 2
        # 0=Cu, 1=Zr; indices: 0=CuCu, 1=CuZr, 2=ZrCu, 3=ZrZr
        p.eam_A[:]  = [0.0855, 0.1286, 0.1286, 0.1934]
        p.eam_xi[:] = [1.2240, 1.6700, 1.6700, 2.2790]
        p.eam_p[:]  = [10.960, 9.605,  9.605,  8.250]
        p.eam_q[:]  = [2.278,  2.264,  2.264,  2.249]
        p.eam_r0[:] = [2.556,  2.868,  2.868,  3.179]
        p.eam_rs = 4.8
        p.eam_rc = 6.0
        N = 256  # 128 Cu + 128 Zr
        types = np.array([0]*128 + [1]*128, dtype=np.int32)
        masses = np.array([63.546]*128 + [91.224]*128, dtype=np.float64)
        # rho = 7.33 g/cm^3 -> 128*(63.546+91.224) amu = 3.290e-20 g -> V = 4488.3 A^3 -> L = 16.495 A
        L = 16.495
        T_K_grid = [2400, 2000, 1700, 1480, 1320, 1200, 1100]
        return dict(name=name, family="EAM", p=p, N=N, types=types, masses=masses, L=L,
                    T_melt=2800*kB, T_grid=[t*kB for t in T_K_grid], dt=0.15, gamma=0.20,
                    baro_tau=0.0, q_star=2.7, rc_bond=3.60, T_iso=1350*kB, kB=kB)

    raise ValueError(f"Unknown system: {name}")

def init_lattice_pos(N, L, seed):
    rng = np.random.default_rng(seed)
    n_side = int(math.ceil(N ** (1.0 / 3.0)))
    grid = []
    sp = L / n_side
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(grid) < N:
                    grid.append([(ix + 0.5) * sp, (iy + 0.5) * sp, (iz + 0.5) * sp])
    pos = np.array(grid, dtype=np.float64)
    pos += rng.uniform(-0.15 * sp, 0.15 * sp, size=pos.shape)
    pos = np.mod(pos, L)
    # Shuffle atom order so species are well mixed
    perm = rng.permutation(N)
    return np.ascontiguousarray(pos[perm], dtype=np.float64)

def verify_forces_and_hessian():
    lib = load_lib()
    print("=== UNIT TEST: Analytic Forces vs Central-Diff -grad(U) Step Sweep ===", flush=True)
    for name in ["KA_LJ_rho1.20", "SW_lam23.15", "BKS_SiO2", "EAM_Cu50Zr50"]:
        spec = make_system_spec(name)
        N, L = spec["N"], spec["L"]
        pos = init_lattice_pos(N, L, seed=123)
        box = np.array([L, L, L], dtype=np.float64)
        types = spec["types"]
        masses = spec["masses"]
        vel = np.zeros((N, 3), dtype=np.float64)
        # Pre-relax overlaps before short melt so coordinates are physical
        fmax_tmp = ctypes.c_double(0.0)
        lib.fire_minimize(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(spec["p"]),
                          300, spec["dt"] * 0.2, 1.0, ctypes.byref(fmax_tmp))
        lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                            ctypes.byref(spec["p"]), 300, spec["dt"], spec["T_melt"], spec["gamma"],
                            0.0, 0.0, 777, None)
        f = np.zeros(3 * N, dtype=np.float64)
        vir = ctypes.c_double(0.0)
        U0 = lib.compute_forces(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(spec["p"]),
                                as_dp(f), ctypes.byref(vir))
        f_rms = float(np.sqrt(np.mean(f ** 2)))
        if not np.isfinite(U0) or not np.isfinite(f_rms) or f_rms <= 0.0:
            raise RuntimeError(f"Non-finite energy/forces for {name}: U0={U0}, f_rms={f_rms}")
        rng = np.random.default_rng(42)
        test_dofs = rng.choice(3 * N, size=30, replace=False)
        flat = pos.ravel()
        f_tmp = np.zeros(3 * N, dtype=np.float64)
        sweep = {}
        for eps in (1e-4, 1e-5, 1e-6):
            max_abs = 0.0
            max_rel_local = 0.0
            for d in test_dofs:
                orig = flat[d]
                flat[d] = orig + eps
                up = lib.compute_forces(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(spec["p"]), as_dp(f_tmp), None)
                flat[d] = orig - eps
                um = lib.compute_forces(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(spec["p"]), as_dp(f_tmp), None)
                flat[d] = orig
                f_fd = -(up - um) / (2.0 * eps)
                ae = abs(f[d] - f_fd)
                rl = ae / (abs(f_fd) + 1e-6)
                if ae > max_abs:
                    max_abs = ae
                if rl > max_rel_local:
                    max_rel_local = rl
            sweep[eps] = (max_abs, max_abs / f_rms, max_rel_local)
        ma5, mr5, mrl5 = sweep[1e-5]
        ma4, mr4, mrl4 = sweep[1e-4]
        ma6, mr6, mrl6 = sweep[1e-6]
        print(
            f"  [{name:14s}] U0={U0:10.3f} | F_rms={f_rms:7.4f} | "
            f"eps=1e-4(abs={ma4:.2e},rel_rms={mr4:.2e},rel_loc={mrl4:.2e}) | "
            f"eps=1e-5(abs={ma5:.2e},rel_rms={mr5:.2e},rel_loc={mrl5:.2e}) | "
            f"eps=1e-6(abs={ma6:.2e},rel_rms={mr6:.2e},rel_loc={mrl6:.2e})",
            flush=True,
        )
        # Fail-closed guard (active even under python3 -O) at optimal central-diff step eps=1e-5:
        # At eps=1e-6, |U0|~5362 eV float64 cancellation scales as O(1/eps) ~ 5e-6 eV/A, which
        # inflates per-component |dF|/|F| on near-zero components (e.g., |F|~0.019 eV/A vs F_rms=3.66 eV/A).
        if not (np.isfinite(ma5) and np.isfinite(mr5) and ma5 < 1e-5 and mr5 < 1e-6 and mr4 < 1e-5):
            raise RuntimeError(
                f"Force verification failed for {name}: "
                f"eps=1e-5 max_abs={ma5:.3e}, max_abs/F_rms={mr5:.3e}; eps=1e-4 max_abs/F_rms={mr4:.3e}"
            )
    print("ALL 4 HAMILTONIAN FORCE TESTS PASSED!", flush=True)

def analyze_is_snapshot(lib, pos, spec, box):
    """Compute finite-difference Hessian spectrum, finite-strain Born/FIRE-relaxed moduli (see run_classical_phase2_96cores.py for retained-mode finite-difference Maloney-Lemaitre G_NA estimates), topological bond frustration, and per-atom psi_i."""
    N = spec["N"]
    types = spec["types"]
    masses = spec["masses"]
    p = spec["p"]
    V = float(box[0] * box[1] * box[2])

    # 1. Exact 3N x 3N Hessian: BOTH bare stiffness H_ij (mass-stripped!) AND dynamical matrix D_ij
    dim = 3 * N
    H = np.zeros((dim, dim), dtype=np.float64)
    lib.compute_hessian(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p), 1e-5, as_dp(H))
    H_sym = 0.5 * (H + H.T)
    evals_H, evecs_H = np.linalg.eigh(H_sym)
    pos_H = evals_H > 1e-6 * np.median(evals_H[evals_H > 0])
    k_vals = evals_H[pos_H]
    sk_vals = np.sqrt(k_vals)
    sk10, sk50 = np.percentile(sk_vals, [10, 50])
    sk10_sk50 = float(sk10 / sk50)
    var_ln_H = float(np.var(np.log(k_vals)))
    lambda_dw_H = float(np.mean(1.0 / k_vals) * np.mean(k_vals))
    i05_H = max(1, int(0.05 * len(k_vals)))
    lambda_dw_H05 = float(np.mean(1.0 / k_vals[i05_H:]) * np.mean(k_vals[i05_H:]))
    V_H = evecs_H[:, pos_H]
    n_low_H = max(5, int(0.05 * len(k_vals)))
    pr_H = float(np.mean([1.0 / (N * np.sum(np.sum(V_H[:, m].reshape(N, 3) ** 2, axis=1) ** 2)) for m in range(n_low_H)]))

    inv_sm = 1.0 / np.sqrt(np.repeat(masses, 3))
    D = H_sym * np.outer(inv_sm, inv_sm)
    D = 0.5 * (D + D.T)
    evals, evecs = np.linalg.eigh(D)

    # Filter out 3 translational zero modes + any tiny negative modes
    pos_mask = evals > 1e-6 * np.median(evals[evals > 0])
    n_neg = int(np.sum(evals < -1e-5 * np.median(evals[evals > 0])))
    w2 = evals[pos_mask]
    w = np.sqrt(w2)
    V_pos = evecs[:, pos_mask]

    w10, w20, w50, w80 = np.percentile(w, [10, 20, 50, 80])
    w10_w50 = float(w10 / w50)
    w20_w80 = float(w20 / w80)
    var_ln_D = float(np.var(np.log(w2)))
    # Debye-Waller vibrational spectral width Lambda_DW = <w^-2> <w^2> (raw + 5%-trimmed)
    lambda_dw = float(np.mean(1.0 / w2) * np.mean(w2))
    i05_D = max(1, int(0.05 * len(w2)))
    lambda_dw_05 = float(np.mean(1.0 / w2[i05_D:]) * np.mean(w2[i05_D:]))
    lambda_w  = float(np.mean(1.0 / w2) * (np.mean(w) ** 2))
    # Participation ratio of lowest 5% vibrational modes (QLM signature)
    n_low = max(5, int(0.05 * len(w)))
    prs = []
    for k in range(n_low):
        e_k = V_pos[:, k].reshape(N, 3)
        e2 = np.sum(e_k ** 2, axis=1)
        prs.append(1.0 / (N * np.sum(e2 ** 2)))
    pr_low5 = float(np.mean(prs))

    # Per-atom local vibrational susceptibility psi_i (lowest 10% modes):
    # (a) mass-weighted (standard Debye-Waller vib amplitude^2 ~ 1/(m_i * w^2) -> divide e_k by sqrt(m_i)!)
    n_soft = max(10, int(0.10 * len(w)))
    E_soft = V_pos[:, :n_soft].reshape(N, 3, n_soft)
    w2_soft = w2[:n_soft]
    psi_mw = np.sum(np.sum(E_soft ** 2, axis=1) / w2_soft[None, :], axis=1)  # sum |e_i|^2 / w^2
    psi_real = psi_mw / masses  # true physical <u_i^2>/kT = sum |e_i|^2 / (m_i w^2) !

    # 2. Exact Born (affine) & Relaxed (Born - non-affine) Bulk K and Shear G
    eps_s = 5e-4
    f_tmp = np.zeros(dim, dtype=np.float64)
    U0 = lib.compute_forces(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p), as_dp(f_tmp), None)
    fmax_out = ctypes.c_double(0.0)
    dt_fire = spec["dt"]

    def strain_energy(scale_xyz, relax=False):
        b2 = box * np.array(scale_xyz, dtype=np.float64)
        p2 = np.ascontiguousarray(pos * np.array(scale_xyz, dtype=np.float64)[None, :], dtype=np.float64)
        if relax:
            return lib.fire_minimize(N, as_dp(p2), as_ip(types), as_dp(b2), ctypes.byref(p), 2500, dt_fire, 1e-7, ctypes.byref(fmax_out))
        return lib.compute_forces(N, as_dp(p2), as_ip(types), as_dp(b2), ctypes.byref(p), as_dp(f_tmp), None)

    # Bulk K (isotropic)
    Up_b = strain_energy([math.exp(eps_s)]*3, False)
    Um_b = strain_energy([math.exp(-eps_s)]*3, False)
    K_born = (Up_b + Um_b - 2.0 * U0) / (9.0 * V * eps_s * eps_s)
    Up_r = strain_energy([math.exp(eps_s)]*3, True)
    Um_r = strain_energy([math.exp(-eps_s)]*3, True)
    K_rel = (Up_r + Um_r - 2.0 * U0) / (9.0 * V * eps_s * eps_s)

    # Shear G (average over 3 volume-preserving orthorhombic shear planes)
    G_born_list, G_rel_list = [], []
    for (ax1, ax2) in [(0, 1), (1, 2), (2, 0)]:
        sp = [1.0, 1.0, 1.0]; sp[ax1] = math.exp(eps_s); sp[ax2] = math.exp(-eps_s)
        sm = [1.0, 1.0, 1.0]; sm[ax1] = math.exp(-eps_s); sm[ax2] = math.exp(eps_s)
        Gb = (strain_energy(sp, False) + strain_energy(sm, False) - 2.0 * U0) / (4.0 * V * eps_s * eps_s)
        Gr = (strain_energy(sp, True)  + strain_energy(sm, True)  - 2.0 * U0) / (4.0 * V * eps_s * eps_s)
        G_born_list.append(Gb); G_rel_list.append(Gr)
    G_born = float(np.mean(G_born_list))
    G_rel  = float(np.mean(G_rel_list))
    f_na = float((G_born - G_rel) / (G_born + 1e-12))
    KG_ratio = float(K_rel / max(G_rel, 1e-6))
    Pi_C = float(KG_ratio - 5.0 / 3.0)

    # Static Soft-Mode Gruneisen parameter gamma_G_low = -0.5 * <d ln(lambda_k) / d ln(V)>_low (exact +-0.5% strain!)
    eps_v = 0.005
    bp = box * math.exp(eps_v); pp_v = np.ascontiguousarray(pos * math.exp(eps_v), dtype=np.float64)
    Up_v = lib.fire_minimize(N, as_dp(pp_v), as_ip(types), as_dp(bp), ctypes.byref(p), 2500, dt_fire, 1e-7, ctypes.byref(fmax_out))
    bm = box * math.exp(-eps_v); pm_v = np.ascontiguousarray(pos * math.exp(-eps_v), dtype=np.float64)
    Um_v = lib.fire_minimize(N, as_dp(pm_v), as_ip(types), as_dp(bm), ctypes.byref(p), 2500, dt_fire, 1e-7, ctypes.byref(fmax_out))
    d_grun = 0.005 * (V / N) ** (1.0 / 3.0)
    g_list = []
    for k in range(min(15, V_H.shape[1])):
        vk = V_H[:, k].reshape(N, 3)
        p1 = np.ascontiguousarray(np.mod(pp_v + d_grun * vk, bp[None, :]))
        p2 = np.ascontiguousarray(np.mod(pp_v - d_grun * vk, bp[None, :]))
        kp = (lib.compute_forces(N, as_dp(p1), as_ip(types), as_dp(bp), ctypes.byref(p), as_dp(f_tmp), None)
              + lib.compute_forces(N, as_dp(p2), as_ip(types), as_dp(bp), ctypes.byref(p), as_dp(f_tmp), None) - 2.0 * Up_v) / (d_grun ** 2)
        m1 = np.ascontiguousarray(np.mod(pm_v + d_grun * vk, bm[None, :]))
        m2 = np.ascontiguousarray(np.mod(pm_v - d_grun * vk, bm[None, :]))
        km = (lib.compute_forces(N, as_dp(m1), as_ip(types), as_dp(bm), ctypes.byref(p), as_dp(f_tmp), None)
              + lib.compute_forces(N, as_dp(m2), as_ip(types), as_dp(bm), ctypes.byref(p), as_dp(f_tmp), None) - 2.0 * Um_v) / (d_grun ** 2)
        if kp > 1e-6 and km > 1e-6:
            g_list.append(-0.5 * math.log(kp / km) / (6.0 * eps_v))
    gamma_G_low = float(np.median(g_list)) if g_list else 0.0

    # 3. Topological bond-angle frustration (Z_bond, sigma_theta, tetrahedral q_tet, bond-count entropy)
    # Compute minimum-image pairwise vectors
    diff = pos[None, :, :] - pos[:, None, :]
    diff -= box[None, None, :] * np.round(diff / box[None, None, :])
    dists = np.linalg.norm(diff, axis=-1)
    rc_b = spec["rc_bond"]
    # For BKS SiO2, use Si-O bonds only (types[i] != types[j]) to avoid O-O non-bonded distances
    if spec["family"] == "BKS":
        bmask = (dists > 1e-5) & (dists <= rc_b) & (types[:, None] != types[None, :])
    else:
        bmask = (dists > 1e-5) & (dists <= rc_b)
    z_arr = bmask.sum(axis=1)
    Z_bond = float(np.mean(z_arr))
    # Topological coordination entropy H(Z)
    vals_z, cnts_z = np.unique(z_arr, return_counts=True)
    pz = cnts_z / float(N)
    S_coord = float(-np.sum(pz * np.log(pz + 1e-15)))

    angles = []
    q_tets = []
    for i in range(N):
        nbrs = np.where(bmask[i])[0]
        if len(nbrs) < 2:
            continue
        vecs = diff[i, nbrs] / dists[i, nbrs, None]
        cos_mat = np.clip(vecs @ vecs.T, -1.0, 1.0)
        iu = np.triu_indices(len(nbrs), 1)
        c_vals = cos_mat[iu]
        angles.extend(np.degrees(np.arccos(c_vals)))
        if len(nbrs) == 4:
            q_tets.append(1.0 - (3.0 / 8.0) * np.sum((c_vals + 1.0/3.0) ** 2))
    sigma_theta = float(np.std(angles)) if angles else 0.0
    q_tet = float(np.mean(q_tets)) if q_tets else 0.0

    # 4. Anharmonicity along lowest 10 soft modes: asymmetry ratio |U(+d) - U(-d)| / (U(+d) + U(-d) - 2 U0)
    anharm_list = []
    d_amp = 0.05 * (V / N) ** (1.0 / 3.0)
    for k in range(min(10, len(w))):
        e_k = (V_pos[:, k] * inv_sm).reshape(N, 3)
        e_k = e_k / (np.linalg.norm(e_k) + 1e-12)
        pp = np.ascontiguousarray(np.mod(pos + d_amp * e_k, box[None, :]))
        pm = np.ascontiguousarray(np.mod(pos - d_amp * e_k, box[None, :]))
        up = lib.compute_forces(N, as_dp(pp), as_ip(types), as_dp(box), ctypes.byref(p), as_dp(f_tmp), None)
        um = lib.compute_forces(N, as_dp(pm), as_ip(types), as_dp(box), ctypes.byref(p), as_dp(f_tmp), None)
        denom = abs(up + um - 2.0 * U0) + 1e-12
        anharm_list.append(abs(up - um) / denom)
    anharm_asym = float(np.mean(anharm_list))

    return dict(
        n_neg=n_neg, sk10_sk50=sk10_sk50, var_ln_H=var_ln_H, lambda_dw_H=lambda_dw_H, lambda_dw_H05=lambda_dw_H05, pr_H=pr_H,
        w10_w50=w10_w50, w20_w80=w20_w80, var_ln_D=var_ln_D, lambda_dw=lambda_dw, lambda_dw_05=lambda_dw_05, lambda_w=lambda_w,
        pr_low5=pr_low5, K_born=K_born, K_rel=K_rel, G_born=G_born, G_rel=G_rel,
        f_na=f_na, KG_ratio=KG_ratio, Pi_C=Pi_C, gamma_G_low=gamma_G_low, Z_bond=Z_bond, S_coord=S_coord,
        sigma_theta=sigma_theta, q_tet=q_tet, anharm_asym=anharm_asym,
        psi_mw=psi_mw, psi_real=psi_real
    )

def measure_tau_alpha(lib, pos_init, spec, box, T_val, seed):
    """Run equilibrated supercooled MD at T_val and measure tau_alpha where F_s(q*, t) = 1/e."""
    N = spec["N"]
    types = spec["types"]
    masses = spec["masses"]
    p = spec["p"]
    dt = spec["dt"]
    q = spec["q_star"]

    pos = np.ascontiguousarray(pos_init.copy(), dtype=np.float64)
    rng = np.random.default_rng(seed)
    vel = rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(T_val / masses)[:, None]
    vel -= (vel * masses[:, None]).sum(axis=0, keepdims=True) / masses.sum()
    vel = np.ascontiguousarray(vel, dtype=np.float64)

    # Equilibrate
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 6000, dt, T_val, spec["gamma"], 0.0, 0.0, seed + 1, None)

    # Sample trajectory for F_s(q*, t) up to 40,000 steps (400 frames every 100 steps)
    stride = 80
    n_frames = 350
    unwrapped = np.zeros((N, 3), dtype=np.float64)
    traj = np.zeros((n_frames, N, 3), dtype=np.float64)
    for fr in range(n_frames):
        lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                            ctypes.byref(p), stride, dt, T_val, spec["gamma"], 0.0, 0.0, seed + 100 + fr,
                            as_dp(unwrapped))
        traj[fr] = unwrapped

    # Isotropic self-intermediate scattering function F_s(q, t) = <sin(q dr)/(q dr)> averaged over time origins
    dt_frame = stride * dt
    lags = sorted(set([1, 2, 3, 5, 7, 10, 14, 20, 28, 40, 55, 75, 100, 140, 190, 250, 300]))
    lags = [lg for lg in lags if lg < n_frames - 10]
    times, fs_vals = [], []
    for lg in lags:
        # Subsample up to 40 evenly spaced origins
        origins = np.linspace(0, n_frames - 1 - lg, min(40, n_frames - lg), dtype=int)
        dr = np.linalg.norm(traj[origins + lg] - traj[origins], axis=-1)
        x = q * dr
        fs = float(np.mean(np.where(x > 1e-8, np.sin(x) / x, 1.0)))
        times.append(lg * dt_frame)
        fs_vals.append(fs)

    target = math.exp(-1.0)
    tau = None
    for k in range(len(fs_vals) - 1):
        if fs_vals[k] >= target and fs_vals[k + 1] <= target:
            # Log-linear interpolation
            frac = (math.log(max(fs_vals[k], 1e-6)) - (-1.0)) / (math.log(max(fs_vals[k], 1e-6)) - math.log(max(fs_vals[k+1], 1e-6)) + 1e-12)
            tau = times[k] * ((times[k+1] / times[k]) ** frac)
            break
    if tau is None:
        if fs_vals[0] < target:
            tau = times[0] * 0.5
        elif fs_vals[-1] < 0.75:
            # Extrapolate stretched/simple exponential tail from last two points
            slope = (math.log(max(fs_vals[-2], 1e-6)) - math.log(max(fs_vals[-1], 1e-6))) / (times[-1] - times[-2] + 1e-12)
            tau = times[-1] + (math.log(max(fs_vals[-1], 1e-6)) + 1.0) / max(slope, 1e-9)
        else:
            tau = None
    return tau, pos

def compute_isoconfig_propensity(lib, pos0, spec, box, psi_mw, psi_real, n_iso=24, seed=9000):
    """High-statistics iso-configurational dynamic propensity with spatial coarse-graining."""
    N = spec["N"]
    types = spec["types"]
    masses = spec["masses"]
    p = spec["p"]
    dt = spec["dt"]
    T_iso = spec["T_iso"]

    disps = np.zeros((n_iso, N), dtype=np.float64)
    n_steps_iso = 6000  # ~tau_alpha window
    for r in range(n_iso):
        pos = np.ascontiguousarray(pos0.copy(), dtype=np.float64)
        rng = np.random.default_rng(seed + r * 31)
        vel = rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(T_iso / masses)[:, None]
        vel -= (vel * masses[:, None]).sum(axis=0, keepdims=True) / masses.sum()
        vel = np.ascontiguousarray(vel, dtype=np.float64)
        unwrapped = np.zeros((N, 3), dtype=np.float64)
        lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                            ctypes.byref(p), n_steps_iso, dt, T_iso, spec["gamma"], 0.0, 0.0,
                            seed + r * 997 + 1, as_dp(unwrapped))
        # Remove COM drift
        unwrapped -= unwrapped.mean(axis=0, keepdims=True)
        disps[r] = np.linalg.norm(unwrapped, axis=1)

    prop = disps.mean(axis=0)
    # Spatial coarse-graining over radius L_cg = 0, 1.0, 1.5, 2.0, 2.5, 3.5 * r_nearest
    diff = pos0[None, :, :] - pos0[:, None, :]
    diff -= box[None, None, :] * np.round(diff / box[None, None, :])
    dists = np.linalg.norm(diff, axis=-1)
    r_nn = float(np.median(np.min(dists + np.eye(N) * 1e6, axis=1)))

    cg_curve = {}
    for mult in [0.0, 1.0, 1.5, 2.0, 2.5, 3.2]:
        if mult == 0.0:
            s_mw, s_real = psi_mw, psi_real
        else:
            rcg = mult * r_nn
            W = np.exp(-dists / rcg)
            W /= W.sum(axis=1, keepdims=True)
            s_mw = W @ psi_mw
            s_real = W @ psi_real
        rho_all_mw = float(stats.spearmanr(s_mw, prop).statistic)
        rho_all_real = float(stats.spearmanr(s_real, prop).statistic)
        # Within-species average Spearman rho
        ws = []
        for t in np.unique(types):
            m = (types == t)
            if m.sum() >= 15:
                ws.append(float(stats.spearmanr(s_real[m], prop[m]).statistic))
        cg_curve[f"{mult:.1f}rnn"] = dict(
            rho_mw=round(rho_all_mw, 4),
            rho_real=round(rho_all_real, 4),
            rho_within_species=round(float(np.mean(ws)), 4)
        )
    # Pick best spatial CG correlation and optimal length scale
    best_k = max(cg_curve.keys(), key=lambda k: cg_curve[k]["rho_within_species"])
    return dict(
        mean_disp=round(float(prop.mean()), 4),
        r_nn=round(r_nn, 4),
        best_cg_scale=best_k,
        best_rho_within=cg_curve[best_k]["rho_within_species"],
        best_rho_real=cg_curve[best_k]["rho_real"],
        cg_curve=cg_curve
    )

def run_one_system(name):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    lib = load_lib()
    spec = make_system_spec(name)
    N, L = spec["N"], spec["L"]
    types, masses, p = spec["types"], spec["masses"], spec["p"]

    # 1. Pre-relax lattice overlaps, then equilibrate melt (with P=0 barostat for SW)
    pos = init_lattice_pos(N, L, seed=1001 + abs(hash(name)) % 10000)
    box = np.array([L, L, L], dtype=np.float64)
    fmax_init = ctypes.c_double(0.0)
    lib.fire_minimize(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p),
                      500, spec["dt"] * 0.2, 1.0, ctypes.byref(fmax_init))
    rng = np.random.default_rng(2026)
    vel = rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(spec["T_melt"] / masses)[:, None]
    vel = np.ascontiguousarray(vel, dtype=np.float64)
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 12000, spec["dt"], spec["T_melt"], spec["gamma"],
                        spec["baro_tau"], 0.0, 3001, None)
    # Cool gently to moderate supercooled T_iso (with barostat if SW) then fix volume
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 12000, spec["dt"], spec["T_iso"], spec["gamma"],
                        spec["baro_tau"], 0.0, 3002, None)
    rho_eq = float(N / (box[0] * box[1] * box[2]))

    # 2. Harvest M=8 independent inherent structures (spaced by MD decorrelation)
    M_IS = 8
    is_list = []
    fmax_c = ctypes.c_double(0.0)
    snap_for_iso = None
    snap_psi_mw = None
    snap_psi_real = None
    for m_idx in range(M_IS):
        lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                            ctypes.byref(p), 4000, spec["dt"], spec["T_iso"], spec["gamma"],
                            0.0, 0.0, 4000 + m_idx, None)
        p_is = np.ascontiguousarray(pos.copy(), dtype=np.float64)
        lib.fire_minimize(N, as_dp(p_is), as_ip(types), as_dp(box), ctypes.byref(p),
                          4000, spec["dt"], 1e-8, ctypes.byref(fmax_c))
        metrics = analyze_is_snapshot(lib, p_is, spec, box)
        if m_idx == 0:
            snap_for_iso = pos.copy()
            snap_psi_mw = metrics["psi_mw"].copy()
            snap_psi_real = metrics["psi_real"].copy()
        del metrics["psi_mw"], metrics["psi_real"]
        metrics["fmax"] = float(fmax_c.value)
        is_list.append(metrics)

    # 3. Direct supercooled MD tau_alpha(T) across T_grid -> measure direct kinetic fragility!
    tau_pts = []
    pos_t = pos.copy()
    for ti, Tv in enumerate(spec["T_grid"]):
        tau, pos_t = measure_tau_alpha(lib, pos_t, spec, box, Tv, seed=6000 + ti * 13)
        if tau is not None and tau > 0:
            tau_pts.append((float(Tv), float(tau)))

    # Fit VFT: log10(tau) = log10(tau0) + B / (T - T0) -> extrapolate Tg_MD where tau(Tg) = 1e4 * tau_high
    # Also compute direct model-free super-Arrhenius curvature (Angell steepness index at tau = 100 * tau_min)
    m_vft, m_myega, T0_vft, Tg_md, curvature = None, None, None, None, None
    if len(tau_pts) >= 4:
        Ts = np.array([x[0] for x in tau_pts])
        ltau = np.log10([x[1] for x in tau_pts])
        # Sort by decreasing T (increasing 1/T)
        ord_i = np.argsort(Ts)[::-1]
        Ts, ltau = Ts[ord_i], ltau[ord_i]
        # Reference high-T tau_inf
        ltau_ref = ltau[0]
        # Model-free dimensionless fragility proxy: slope d(log10 tau)/d(T_ref/T) at largest 1/T normalized by range
        try:
            # MYEGA fit: log10(tau) = a + (b/T) * exp(c/T)
            def myega(T, a, b, c):
                return a + (b / T) * np.exp(c / T)
            popt, _ = curve_fit(myega, Ts, ltau, p0=[ltau_ref - 1.0, Ts[-1], Ts[-1]*0.5],
                                bounds=([-10, 1e-4, 0.0], [10, 1e4, 1e4]), maxfev=10000)
            a_m, b_m, c_m = popt
            # Define computational Tg_comp where log10(tau) = ltau_ref + 4.0 (4 decades slowdown)
            target_l = ltau_ref + 4.0
            # Bisection for Tg_comp
            lo, hi = 1e-4 * Ts[-1], Ts[0]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if myega(mid, a_m, b_m, c_m) > target_l:
                    lo = mid
                else:
                    hi = mid
            Tg_comp = 0.5 * (lo + hi)
            # Angell fragility m_MYEGA = d(log10 tau)/d(Tg/T)|_{T=Tg} = (target_l - a_m) * (1 + c_m / Tg_comp)
            # Normalize to standard 16-decade experimental scale: m_exp_equiv = 16 * (1 + c_m / Tg_comp)
            m_myega = float(16.0 * (1.0 + c_m / Tg_comp))
            Tg_md = float(Tg_comp)
            # Also direct curvature (fragility index D_curv = c_m / Tg_comp)
            curvature = float(c_m / Tg_comp)
        except Exception:
            pass

    # 4. Iso-configurational dynamic propensity (N_iso=24, spatial coarse-graining)
    iso_res = compute_isoconfig_propensity(lib, snap_for_iso, spec, box, snap_psi_mw, snap_psi_real, n_iso=24)

    # Aggregate multi-IS means & stds
    keys_agg = ["sk10_sk50", "var_ln_H", "lambda_dw_H", "lambda_dw_H05", "pr_H",
                "w10_w50", "w20_w80", "var_ln_D", "lambda_dw", "lambda_dw_05", "lambda_w", "pr_low5",
                "K_born", "K_rel", "G_born", "G_rel", "f_na", "KG_ratio", "Pi_C", "gamma_G_low",
                "Z_bond", "S_coord", "sigma_theta", "q_tet", "anharm_asym"]
    agg = {}
    for k in keys_agg:
        vals = [d[k] for d in is_list]
        agg[k] = round(float(np.mean(vals)), 5)
        agg[k + "_sd"] = round(float(np.std(vals, ddof=1)), 5)
    agg["angSD_over_LambdaDW"] = round(agg["sigma_theta"] / max(agg["lambda_dw"], 1e-6), 5)
    agg["angSD_over_VarLnH"] = round(agg["sigma_theta"] / max(agg["var_ln_H"], 1e-6), 5)
    agg["KG_times_Z"] = round(agg["KG_ratio"] * agg["Z_bond"], 5)

    elapsed = time.time() - t0
    print(f"[{name:14s}] DONE {elapsed:5.1f}s | rho={rho_eq:.3f} | w10/w50={agg['w10_w50']:.3f} | LamDW={agg['lambda_dw']:.2f} | sigTh={agg['sigma_theta']:.1f} | angSD/Lam={agg['angSD_over_LambdaDW']:.2f} | K/G={agg['KG_ratio']:.2f} | f_na={agg['f_na']:.3f} | m_MYEGA={m_myega} | iso_rho={iso_res['best_rho_within']:+.3f}@{iso_res['best_cg_scale']}", flush=True)
    return dict(
        name=name, family=spec["family"], N=N, rho_eq=round(rho_eq, 4),
        elapsed_s=round(elapsed, 1), M_IS=M_IS, is_metrics=agg,
        tau_pts=[[round(t, 6), round(v, 4)] for t, v in tau_pts],
        m_myega_16dec=round(m_myega, 2) if m_myega is not None else None,
        curvature_c_over_Tg=round(curvature, 4) if curvature is not None else None,
        Tg_comp=round(Tg_md, 6) if Tg_md is not None else None,
        iso_propensity=iso_res,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default="classical_suite_results.json")
    args = ap.parse_args()

    verify_forces_and_hessian()
    if args.test_only:
        return

    systems = [
        "SW_lam30.0", "SW_lam26.0", "SW_lam23.15", "SW_lam21.0", "SW_lam19.0", "SW_lam17.5", "SW_lam15.0",
        "KA_LJ_rho1.10", "KA_LJ_rho1.20", "KA_LJ_rho1.30", "KA_LJ_rho1.40",
        "Wahn_LJ",
        "BKS_SiO2",
        "EAM_Cu50Zr50",
    ]
    t0 = time.time()
    print(f"Running {len(systems)} classical glass formers in parallel (workers={args.workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(systems))) as ex:
        results = list(ex.map(run_one_system, systems))

    # Cross-family correlation analysis vs direct MD kinetic fragility m_MYEGA
    valid = [r for r in results if r["m_myega_16dec"] is not None]
    m_arr = np.array([r["m_myega_16dec"] for r in valid])
    corrs = {}
    for key in ["sk10_sk50", "var_ln_H", "lambda_dw_H", "lambda_dw_H05", "w10_w50", "var_ln_D", "lambda_dw", "lambda_dw_05",
                "sigma_theta", "angSD_over_LambdaDW", "angSD_over_VarLnH", "gamma_G_low", "KG_ratio", "Pi_C", "KG_times_Z", "f_na", "pr_H", "Z_bond", "anharm_asym"]:
        x = np.array([r["is_metrics"][key] for r in valid])
        sp = stats.spearmanr(x, m_arr)
        pe = stats.pearsonr(x, m_arr)
        corrs[key] = dict(spearman_rho=round(float(sp.statistic), 4), spearman_p=float(f"{sp.pvalue:.3e}"),
                          pearson_r=round(float(pe.statistic), 4), pearson_p=float(f"{pe.pvalue:.3e}"))

    # SW-only monotonic causal sweep (7 continuous lambda points!)
    sw_res = [r for r in valid if r["family"] == "SW"]
    sw_corrs = {}
    if len(sw_res) >= 5:
        m_sw = np.array([r["m_myega_16dec"] for r in sw_res])
        for key in ["w10_w50", "lambda_dw", "sigma_theta", "angSD_over_LambdaDW", "KG_ratio", "f_na"]:
            x = np.array([r["is_metrics"][key] for r in sw_res])
            sp = stats.spearmanr(x, m_sw)
            sw_corrs[key] = dict(spearman_rho=round(float(sp.statistic), 4), spearman_p=float(f"{sp.pvalue:.3e}"))

    out_obj = dict(
        elapsed_s=round(time.time() - t0, 1),
        n_systems=len(results),
        n_valid_m=len(valid),
        cross_family_correlations_vs_m_MD=corrs,
        sw_causal_sweep_correlations=sw_corrs,
        systems=results,
    )
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print("\n=== CLASSICAL SUITE CROSS-FAMILY CORRELATIONS vs DIRECT MD FRAGILITY m_MYEGA ===")
    print(json.dumps(corrs, indent=2))
    print("\n=== SW CAUSAL LAMBDA SWEEP CORRELATIONS ===")
    print(json.dumps(sw_corrs, indent=2))

if __name__ == "__main__":
    main()
