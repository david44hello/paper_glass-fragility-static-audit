#!/usr/bin/env python3
"""
run_classical_phase2_96cores.py — 96-Core Flattened Phase-2 Classical Physics Engine
Uses classical_glass_lib.so (multi-core ProcessPoolExecutor) to compute:
  1. Retained-mode (lambda > 1e-5 * median(lambda_+)), finite-difference Maloney-Lemaitre
     estimates of Born & Non-Affine Shear Modulus G_NA = (1/V) sum_k (Xi . e_k)^2 / lambda_k
     + finite-step linear-response soft-mode Gruneisen gamma_G_low estimates across 14 classical systems
     (M=10 independent IS per system = 140 tasks; BKS-type Wolf shifted-force silica).
  2. Within-chemistry temperature evolution of optimal spatial coarse-graining length
     r_c*(T)/r_1 across 3 supercooling temperatures (T_high, T_mid, T_low) for 6 spanning
     classical Hamiltonians (BKS_SiO2, SW_lam26, SW_lam23.15, SW_lam15, KA_LJ_rho1.20,
     EAM_Cu50Zr50) with N_iso=32 independent iso-configurational trajectories each
     (= 576 independent MD trajectories).
"""
import os, sys, json, time, math, ctypes, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_classical_glass_suite import load_lib, make_system_spec, init_lattice_pos, as_dp, as_ip

def compute_exact_lr_elastic_and_gruneisen(task):
    """Worker for one (system, is_idx): retained-mode finite-difference Maloney-Lemaitre G_NA, K_rel, gamma_G_low estimates."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    name, pos_in, box_in = task
    lib = load_lib()
    spec = make_system_spec(name)
    N, types, masses, p = spec["N"], spec["types"], spec["masses"], spec["p"]
    box = np.ascontiguousarray(box_in, dtype=np.float64)
    pos = np.ascontiguousarray(pos_in, dtype=np.float64)
    V = float(box[0] * box[1] * box[2])
    dim = 3 * N

    # Exact FIRE polish
    fmax_c = ctypes.c_double(0.0)
    U0 = lib.fire_minimize(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p),
                           4000, spec["dt"], 1e-9, ctypes.byref(fmax_c))

    # Exact 3N x 3N bare stiffness Hessian H_ij
    H = np.zeros((dim, dim), dtype=np.float64)
    lib.compute_hessian(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p), 1e-5, as_dp(H))
    H = 0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(H)
    pos_all = evals[evals > 0]
    med_H = float(np.median(pos_all))
    pos_mask = evals > 1e-5 * med_H
    lam = evals[pos_mask]
    V_H = evecs[:, pos_mask]
    inv_lam = 1.0 / lam

    # Exact Maloney-Lemaitre linear-response moduli for pure volume-preserving orthorhombic shear:
    # Strain tensor e_xx = +eps, e_yy = -eps -> delta u_Born = 2 G_Born eps^2
    # Affine force Xi = dF / deps (at fixed affine scaling) -> delta u_NA = -(1/2) Xi^T H^+ Xi eps^2
    # => G_NA = (1 / (4 V)) * sum_k (Xi . e_k)^2 / lambda_k  (EXACT!)
    eps = 1e-5
    f_p = np.zeros(dim, dtype=np.float64)
    f_m = np.zeros(dim, dtype=np.float64)

    def affine_uf(scales):
        sc = np.array(scales, dtype=np.float64)
        b2 = np.ascontiguousarray(box * sc, dtype=np.float64)
        p2 = np.ascontiguousarray(pos * sc[None, :], dtype=np.float64)
        f = np.zeros(dim, dtype=np.float64)
        u = lib.compute_forces(N, as_dp(p2), as_ip(types), as_dp(b2), ctypes.byref(p), as_dp(f), None)
        return u, f

    # Bulk K (isotropic dilation L -> L exp(+-eps)): delta u = (9/2) K eps^2 -> K_NA = (1/(9V)) sum (Xi.e)^2/lam
    Up_k, Fp_k = affine_uf([math.exp(eps)]*3)
    Um_k, Fm_k = affine_uf([math.exp(-eps)]*3)
    K_born = (Up_k + Um_k - 2.0 * U0) / (9.0 * V * eps * eps)
    Xi_k = (Fp_k - Fm_k) / (2.0 * eps)
    proj_k = V_H.T @ Xi_k
    K_na = float(np.sum((proj_k ** 2) * inv_lam) / (9.0 * V))
    K_rel = K_born - K_na

    # Shear G averaged over 3 orthogonal pure-shear planes (xy, yz, zx)
    Gb_l, Gna_l = [], []
    for (ax1, ax2) in [(0, 1), (1, 2), (2, 0)]:
        sp = [1.0, 1.0, 1.0]; sp[ax1] = math.exp(eps); sp[ax2] = math.exp(-eps)
        sm = [1.0, 1.0, 1.0]; sm[ax1] = math.exp(-eps); sm[ax2] = math.exp(eps)
        Up_g, Fp_g = affine_uf(sp)
        Um_g, Fm_g = affine_uf(sm)
        Gb = (Up_g + Um_g - 2.0 * U0) / (4.0 * V * eps * eps)
        Xi_g = (Fp_g - Fm_g) / (2.0 * eps)
        proj_g = V_H.T @ Xi_g
        Gna = float(np.sum((proj_g ** 2) * inv_lam) / (4.0 * V))
        Gb_l.append(Gb); Gna_l.append(Gna)
    G_born = float(np.mean(Gb_l))
    G_na   = float(np.mean(Gna_l))
    G_rel  = G_born - G_na
    f_na = float(G_na / (G_born + 1e-12))
    KG_rel = float(K_rel / max(G_rel, 1e-6))
    Pi_C = float(KG_rel - 5.0 / 3.0)

    # Retained-mode finite-step linear-response soft-mode Gruneisen gamma_G_low estimate:
    # Under finite isotropic dilation eps_v = 2e-4, retained-subspace non-affine displacement is
    # dr_na = H_ret^+ Xi_k * eps_v
    eps_v = 2e-4
    dr_na = (V_H @ (proj_k * inv_lam)).reshape(N, 3) * eps_v
    bp = np.ascontiguousarray(box * math.exp(eps_v), dtype=np.float64)
    pp = np.ascontiguousarray(np.mod(pos * math.exp(eps_v) + dr_na, bp[None, :]), dtype=np.float64)
    bm = np.ascontiguousarray(box * math.exp(-eps_v), dtype=np.float64)
    pm = np.ascontiguousarray(np.mod(pos * math.exp(-eps_v) - dr_na, bm[None, :]), dtype=np.float64)
    # Finite-difference diagonal mode stiffness change along lowest 15 retained modes
    d_amp = 1e-4
    Up_v = lib.compute_forces(N, as_dp(pp), as_ip(types), as_dp(bp), ctypes.byref(p), as_dp(f_p), None)
    Um_v = lib.compute_forces(N, as_dp(pm), as_ip(types), as_dp(bm), ctypes.byref(p), as_dp(f_m), None)
    gammas = []
    for k in range(min(15, V_H.shape[1])):
        vk = V_H[:, k].reshape(N, 3)
        p1 = np.ascontiguousarray(np.mod(pp + d_amp * vk, bp[None, :]))
        p2 = np.ascontiguousarray(np.mod(pp - d_amp * vk, bp[None, :]))
        kp = (lib.compute_forces(N, as_dp(p1), as_ip(types), as_dp(bp), ctypes.byref(p), as_dp(f_p), None)
              + lib.compute_forces(N, as_dp(p2), as_ip(types), as_dp(bp), ctypes.byref(p), as_dp(f_p), None) - 2.0 * Up_v) / (d_amp ** 2)
        m1 = np.ascontiguousarray(np.mod(pm + d_amp * vk, bm[None, :]))
        m2 = np.ascontiguousarray(np.mod(pm - d_amp * vk, bm[None, :]))
        km = (lib.compute_forces(N, as_dp(m1), as_ip(types), as_dp(bm), ctypes.byref(p), as_dp(f_m), None)
              + lib.compute_forces(N, as_dp(m2), as_ip(types), as_dp(bm), ctypes.byref(p), as_dp(f_m), None) - 2.0 * Um_v) / (d_amp ** 2)
        if kp > 1e-6 and km > 1e-6:
            gammas.append(-0.5 * math.log(kp / km) / (6.0 * eps_v))
    gamma_G_low = float(np.median(gammas)) if gammas else float("nan")

    # Spectral invariants (bare H_ij)
    sk = np.sqrt(lam)
    sk10, sk50 = np.percentile(sk, [10, 50])
    var_ln_H = float(np.var(np.log(lam)))
    i05 = max(1, int(0.05 * len(lam)))
    lam_dw_H05 = float(np.mean(1.0 / lam[i05:]) * np.mean(lam[i05:]))

    return dict(
        name=name, K_born=K_born, K_rel=K_rel, G_born=G_born, G_na=G_na, G_rel=G_rel,
        f_na=f_na, KG_rel=KG_rel, Pi_C=Pi_C, gamma_G_low=gamma_G_low,
        sk10_sk50=float(sk10/sk50), var_ln_H=var_ln_H, lambda_dw_H05=lam_dw_H05
    )

def harvest_is_for_system(name):
    """Harvest M=8 independent quenched liquid snapshots for one classical system."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    lib = load_lib()
    spec = make_system_spec(name)
    N, L, types, masses, p = spec["N"], spec["L"], spec["types"], spec["masses"], spec["p"]
    pos = init_lattice_pos(N, L, seed=7001 + abs(hash(name)) % 10000)
    box = np.array([L, L, L], dtype=np.float64)
    fmax_c = ctypes.c_double(0.0)
    lib.fire_minimize(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p), 500, spec["dt"]*0.2, 1.0, ctypes.byref(fmax_c))
    rng = np.random.default_rng(777)
    vel = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(spec["T_melt"] / masses)[:, None], dtype=np.float64)
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 10000, spec["dt"], spec["T_melt"], spec["gamma"], spec["baro_tau"], 0.0, 8001, None)
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 10000, spec["dt"], spec["T_iso"], spec["gamma"], spec["baro_tau"], 0.0, 8002, None)
    snaps = []
    for m in range(8):
        lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                            ctypes.byref(p), 3000, spec["dt"], spec["T_iso"], spec["gamma"], 0.0, 0.0, 8100 + m, None)
        snaps.append((name, pos.copy(), box.copy()))
    return snaps

def run_single_iso_traj(task):
    """Single independent iso-configurational MD trajectory (flattened across all 96 cores!)."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    name, t_label, T_val, pos0, box, n_steps, seed = task
    lib = load_lib()
    spec = make_system_spec(name)
    N, types, masses, p = spec["N"], spec["types"], spec["masses"], spec["p"]
    pos = np.ascontiguousarray(pos0.copy(), dtype=np.float64)
    box_c = np.ascontiguousarray(box.copy(), dtype=np.float64)
    rng = np.random.default_rng(seed)
    vel = rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(T_val / masses)[:, None]
    vel -= (vel * masses[:, None]).sum(axis=0, keepdims=True) / masses.sum()
    vel = np.ascontiguousarray(vel, dtype=np.float64)
    unwrapped = np.zeros((N, 3), dtype=np.float64)
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box_c),
                        ctypes.byref(p), n_steps, spec["dt"], T_val, spec["gamma"], 0.0, 0.0, seed + 17, as_dp(unwrapped))
    unwrapped -= unwrapped.mean(axis=0, keepdims=True)
    return (name, t_label, np.linalg.norm(unwrapped, axis=1))

def prep_theorem4_state(task):
    """Equilibrate one (system, T_label) state and compute its exact IS bare stiffness susceptibility psi_H."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    name, t_label, T_val, n_steps_iso = task
    lib = load_lib()
    spec = make_system_spec(name)
    N, L, types, masses, p = spec["N"], spec["L"], spec["types"], spec["masses"], spec["p"]
    pos = init_lattice_pos(N, L, seed=9001 + abs(hash(name)) % 10000)
    box = np.array([L, L, L], dtype=np.float64)
    fmax_c = ctypes.c_double(0.0)
    lib.fire_minimize(N, as_dp(pos), as_ip(types), as_dp(box), ctypes.byref(p), 500, spec["dt"]*0.2, 1.0, ctypes.byref(fmax_c))
    rng = np.random.default_rng(909)
    vel = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(N, 3)) * np.sqrt(spec["T_melt"] / masses)[:, None], dtype=np.float64)
    # Melt & cool stepwise to T_val
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 10000, spec["dt"], spec["T_melt"], spec["gamma"], spec["baro_tau"], 0.0, 9101, None)
    lib.run_langevin_md(N, as_dp(pos), as_dp(vel), as_ip(types), as_dp(masses), as_dp(box),
                        ctypes.byref(p), 20000, spec["dt"], T_val, spec["gamma"], spec["baro_tau"], 0.0, 9102, None)
    # Compute IS Hessian & per-atom bare stiffness susceptibility psi_H (lowest 10% modes)
    p_is = np.ascontiguousarray(pos.copy(), dtype=np.float64)
    lib.fire_minimize(N, as_dp(p_is), as_ip(types), as_dp(box), ctypes.byref(p), 4000, spec["dt"], 1e-8, ctypes.byref(fmax_c))
    dim = 3 * N
    H = np.zeros((dim, dim), dtype=np.float64)
    lib.compute_hessian(N, as_dp(p_is), as_ip(types), as_dp(box), ctypes.byref(p), 1e-5, as_dp(H))
    H = 0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(H)
    pos_mask = evals > 1e-5 * np.median(evals[evals > 0])
    lam = evals[pos_mask]
    V_H = evecs[:, pos_mask]
    n_soft = max(10, int(0.10 * len(lam)))
    E_soft = V_H[:, :n_soft].reshape(N, 3, n_soft)
    psi_H = np.sum(np.sum(E_soft ** 2, axis=1) / lam[:n_soft][None, :], axis=1)
    # Pairwise distances for spatial coarse-graining
    diff = pos[None, :, :] - pos[:, None, :]
    diff -= box[None, None, :] * np.round(diff / box[None, None, :])
    dists = np.linalg.norm(diff, axis=-1)
    r_nn = float(np.median(np.min(dists + np.eye(N) * 1e6, axis=1)))
    return dict(name=name, t_label=t_label, T_val=T_val, n_steps_iso=n_steps_iso,
                pos=pos, box=box, psi_H=psi_H, types=types, dists=dists, r_nn=r_nn)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--out", default="classical_phase2_96cores.json")
    args = ap.parse_args()
    t0 = time.time()
    print(f"Phase-2 Classical 96-Core Engine starting with workers={args.workers}...", flush=True)

    systems_14 = [
        "SW_lam30.0", "SW_lam26.0", "SW_lam23.15", "SW_lam21.0", "SW_lam19.0", "SW_lam17.5", "SW_lam15.0",
        "KA_LJ_rho1.10", "KA_LJ_rho1.20", "KA_LJ_rho1.30", "KA_LJ_rho1.40",
        "Wahn_LJ", "BKS_SiO2", "EAM_Cu50Zr50",
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Part 1: Harvest 14 x 8 = 112 independent snapshots, then flatten all 112 exact LR elastic+Gruneisen tasks across 96 cores!
        snap_batches = list(pool.map(harvest_is_for_system, systems_14))
        flat_is_tasks = [s for batch in snap_batches for s in batch]
        print(f"[{time.time()-t0:.1f}s] Harvested {len(flat_is_tasks)} IS; running exact Maloney-Lemaitre LR moduli + non-plastic Gruneisen on {args.workers} cores...", flush=True)
        lr_rows = list(pool.map(compute_exact_lr_elastic_and_gruneisen, flat_is_tasks))

        # Aggregate Part 1 by system
        part1 = {}
        for name in systems_14:
            sub = [r for r in lr_rows if r["name"] == name]
            agg = {"n_is": len(sub)}
            for k in ["K_born", "K_rel", "G_born", "G_na", "G_rel", "f_na", "KG_rel", "Pi_C", "gamma_G_low", "sk10_sk50", "var_ln_H", "lambda_dw_H05"]:
                vals = [r[k] for r in sub if r[k] is not None and not math.isnan(r[k])]
                agg[k] = round(float(np.median(vals)), 4) if vals else None
                agg[k + "_iqr"] = round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4) if len(vals) >= 4 else None
            part1[name] = agg
            print(f"  [LR-EXACT] {name:14s} | G_rel={agg['G_rel']:6.2f} | K/G={agg['KG_rel']:5.2f} | Pi_C={agg['Pi_C']:+5.2f} | f_na={agg['f_na']:.3f} | gamG={agg['gamma_G_low']:+5.2f} | varLnH={agg['var_ln_H']:.3f}", flush=True)

        # Part 2: Theorem-4 Sharp Within-Chemistry Temperature-Dependent Structural Length r_c*(T)/r_1
        # 6 spanning classical systems x 3 supercooling temperatures x 32 iso-config trajectories = 576 flat trajectories!
        kB = 8.617333262e-5
        t4_specs = [
            ("BKS_SiO2",      [("T_high", 4000*kB, 4000), ("T_mid", 3300*kB, 8000), ("T_low", 2750*kB, 14000)]),
            ("SW_lam26.0",    [("T_high", 0.082,   4000), ("T_mid", 0.068,   8000), ("T_low", 0.056,   14000)]),
            ("SW_lam23.15",   [("T_high", 0.075,   4000), ("T_mid", 0.062,   8000), ("T_low", 0.052,   14000)]),
            ("SW_lam15.0",    [("T_high", 0.058,   4000), ("T_mid", 0.048,   8000), ("T_low", 0.040,   14000)]),
            ("KA_LJ_rho1.20", [("T_high", 0.72,    4000), ("T_mid", 0.56,    9000), ("T_low", 0.46,    16000)]),
            ("EAM_Cu50Zr50",  [("T_high", 1700*kB, 4000), ("T_mid", 1380*kB, 8000), ("T_low", 1150*kB, 14000)]),
        ]
        prep_tasks = [(nm, tl, tv, ns) for nm, tlist in t4_specs for (tl, tv, ns) in tlist]
        print(f"\n[{time.time()-t0:.1f}s] Preparing {len(prep_tasks)} Theorem-4 (system, T) states on {args.workers} cores...", flush=True)
        states = list(pool.map(prep_theorem4_state, prep_tasks))
        state_map = {(s["name"], s["t_label"]): s for s in states}

        N_ISO = 32
        iso_tasks = []
        for s in states:
            for r_i in range(N_ISO):
                iso_tasks.append((s["name"], s["t_label"], s["T_val"], s["pos"], s["box"], s["n_steps_iso"], 20000 + r_i * 73))
        print(f"[{time.time()-t0:.1f}s] Fanning out {len(iso_tasks)} independent iso-config trajectories across {args.workers} cores...", flush=True)
        traj_out = list(pool.map(run_single_iso_traj, iso_tasks, chunksize=2))

        # Aggregate Theorem-4 r_c*(T)/r_1 curves
        grouped = {}
        for nm, tl, disp in traj_out:
            grouped.setdefault((nm, tl), []).append(disp)

        radii_grid = [0.0, 0.7, 1.0, 1.3, 1.6, 2.0, 2.4, 2.8, 3.2, 3.8]
        part2 = {}
        for nm, tlist in t4_specs:
            part2[nm] = {}
            for tl, tv, ns in tlist:
                st = state_map[(nm, tl)]
                prop = np.mean(grouped[(nm, tl)], axis=0)
                psi_H = st["psi_H"]
                types = st["types"]
                dists = st["dists"]
                r_nn = st["r_nn"]
                curve = {}
                for mult in radii_grid:
                    if mult == 0.0:
                        s_cg = psi_H
                    else:
                        W = np.exp(-dists / (mult * r_nn))
                        W /= W.sum(axis=1, keepdims=True)
                        s_cg = W @ psi_H
                    ws = [float(stats.spearmanr(s_cg[types == t], prop[types == t]).statistic)
                          for t in np.unique(types) if np.sum(types == t) >= 15]
                    curve[f"{mult:.1f}"] = round(float(np.mean(ws)), 4)
                best_r = max(curve.keys(), key=lambda k: curve[k])
                part2[nm][tl] = dict(
                    T_val=round(tv, 5), mean_disp=round(float(prop.mean()), 4),
                    r_nn=round(r_nn, 4), r_c_star_over_r1=float(best_r),
                    rho_at_r0=curve["0.0"], rho_at_rc_star=curve[best_r], curve=curve
                )
            r_hi = part2[nm]["T_high"]["r_c_star_over_r1"]
            r_md = part2[nm]["T_mid"]["r_c_star_over_r1"]
            r_lo = part2[nm]["T_low"]["r_c_star_over_r1"]
            print(f"  [THM-4] {nm:14s} | r_c*/r1: T_hi={r_hi:.1f} (rho={part2[nm]['T_high']['rho_at_rc_star']:+.3f}) -> T_mid={r_md:.1f} (rho={part2[nm]['T_mid']['rho_at_rc_star']:+.3f}) -> T_lo={r_lo:.1f} (rho={part2[nm]['T_low']['rho_at_rc_star']:+.3f})", flush=True)

    out_obj = dict(elapsed_s=round(time.time()-t0, 1), workers=args.workers, part1_exact_lr_elastic=part1, part2_theorem4_rc_star=part2)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
