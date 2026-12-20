#!/usr/bin/env python3
"""replay_all_tables_and_stats.py — Self-contained replay recomputing and asserting EVERY tabled
metric in Tables 1, 2, 3 and main text directly from archived per-quench, per-glass, and per-melt
JSON/CSV files.

Supports both:
  python3 scripts/replay_all_tables_and_stats.py --data-dir data --test
  python3 scripts/replay_all_tables_and_stats.py --bundle archive_data_bundle.json --test
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.spatial import ConvexHull, Voronoi

COV_RADII = {
    "Ag": 1.45, "Al": 1.21, "As": 1.19, "Au": 1.36, "B": 0.84, "Be": 0.96,
    "Ca": 1.76, "Cl": 1.02, "Cu": 1.32, "F": 0.57, "Fe": 1.32, "Ge": 1.20,
    "K": 2.03, "La": 2.07, "Li": 1.28, "Mg": 1.41, "N": 0.71, "Na": 1.66,
    "Ni": 1.24, "O": 0.66, "P": 1.07, "Pb": 1.46, "Pd": 1.39, "Pt": 1.36,
    "S": 1.05, "Sb": 1.39, "Se": 1.20, "Si": 1.11, "Te": 1.38, "Ti": 1.60,
    "Y": 1.90, "Zn": 1.22, "Zr": 1.75,
}


def require(cond: bool, msg: str) -> None:
    """Fail-closed runtime check that remains active even under python3 -O."""
    if not cond:
        raise RuntimeError(msg)


def geom_from_raw_coords(syms: list[str], L: float, pos: np.ndarray, c_cut: float = 1.28) -> tuple[float, float, float, float]:
    """Recompute Z_bond, sigma_theta_local (deg), f_bridge, and sigma_{Z>=3} (deg) directly from 3D coordinates."""
    pos_arr = np.asarray(pos, dtype=float)
    if not (np.isfinite(L) and L > 0.0 and pos_arr.ndim == 2 and pos_arr.shape == (len(syms), 3) and np.all(np.isfinite(pos_arr))):
        raise ValueError("geom_from_raw_coords requires finite coordinates and positive finite box length L")
    rc = np.array([COV_RADII[s] for s in syms], dtype=float)
    diff = pos_arr[:, None, :] - pos_arr[None, :, :]
    diff -= L * np.round(diff / L)
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist > 0.5) & (dist < c_cut * (rc[:, None] + rc[None, :]))
    z_mean = float(np.mean(np.sum(adj, axis=1)))
    stds_all, stds_ge3 = [], []
    n_bridge, n_ge2 = 0, 0
    for i in range(len(syms)):
        nb = np.where(adj[i])[0]
        zi = len(nb)
        if zi < 2:
            continue
        n_ge2 += 1
        if zi == 2:
            n_bridge += 1
            stds_all.append(0.0)
            continue
        vecs = diff[nb, i, :]
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        iu = np.triu_indices(zi, k=1)
        angs = np.degrees(np.arccos(np.clip((vecs @ vecs.T)[iu], -1.0, 1.0)))
        sd = float(np.std(angs, ddof=0))
        stds_all.append(sd)
        stds_ge3.append(sd)
    if n_ge2 == 0:
        raise ValueError("geom_from_raw_coords: angular dispersion is undefined when N_{>=2} == 0")
    return (
        z_mean,
        float(np.mean(stds_all)),
        n_bridge / n_ge2,
        float(np.mean(stds_ge3)) if stds_ge3 else 0.0,
    )


def rh_from_raw_evals(ev_row: np.ndarray, n_inter: int | None = None) -> float:
    """Recompute spectral ratio R_H = P10(sqrt(lam)) / P50(sqrt(lam)) directly from raw Hessian eigenvalues."""
    ev = np.asarray(ev_row, dtype=float)
    if ev.size == 0 or not np.all(np.isfinite(ev)):
        raise ValueError("rh_from_raw_evals requires a nonempty finite eigenvalue array")
    pos_all = ev[ev > 0.0]
    if pos_all.size == 0:
        raise ValueError("rh_from_raw_evals requires at least one strictly positive eigenvalue")
    med = float(np.median(pos_all))
    lam = np.sort(ev[ev > 1e-4 * med])
    if n_inter is not None:
        lam = lam[:n_inter]
    if lam.size == 0:
        raise ValueError("rh_from_raw_evals: empty retained positive spectrum")
    w = np.sqrt(lam)
    return float(np.percentile(w, 10) / np.percentile(w, 50))


def periodic_voronoi_cv_from_coords(pos: np.ndarray, L: float) -> float:
    """Exact 3D periodic Voronoi cell-volume CV directly from raw coordinates via 3x3x3 tiling."""
    N = len(pos)
    pos_w = pos % L
    shifts = np.array(
        [[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1) if not (ix == 0 and iy == 0 and iz == 0)],
        dtype=float,
    ) * L
    pts = np.vstack([pos_w] + [pos_w + s for s in shifts])
    vor = Voronoi(pts)
    vols = np.array([ConvexHull(vor.vertices[vor.regions[vor.point_region[i]]]).volume for i in range(N)], dtype=float)
    return float(np.std(vols, ddof=0) / np.mean(vols))


class DataStore:
    """Unified loader reading either a directory of files or a single bundled JSON."""
    def __init__(self, data_dir: Path | None = None, bundle_path: Path | None = None) -> None:
        self.data_dir = data_dir
        self.bundle: dict[str, Any] | None = None
        if bundle_path is not None:
            self.bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    def load_json(self, name: str) -> Any:
        if self.bundle is not None:
            val = self.bundle[name]
            return json.loads(val) if isinstance(val, str) else val
        require(self.data_dir is not None, "DataStore requires either data_dir or bundle_path")
        return json.loads((self.data_dir / name).read_text(encoding="utf-8"))

    def load_csv(self, name: str) -> list[dict[str, str]]:
        if self.bundle is not None:
            return list(csv.DictReader(io.StringIO(self.bundle[name])))
        require(self.data_dir is not None, "DataStore requires either data_dir or bundle_path")
        with (self.data_dir / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))


def compute_dyre_lobco(
    psi_vals: np.ndarray,
    m_vals: np.ndarray,
    classes: list[str],
    m0: float = 16.0,
    mode: str = "geom",
) -> dict[str, Any]:
    """Compute global and strict leave-one-bonding-class-out (LOBCO) metrics for m = m0 + A * Psi^beta."""
    psi_vals = np.asarray(psi_vals, dtype=float)
    m_vals = np.asarray(m_vals, dtype=float)
    if not (np.all(np.isfinite(psi_vals)) and np.all(np.isfinite(m_vals))):
        raise ValueError("compute_dyre_lobco requires finite feature and target values")
    if np.any(psi_vals <= 0.0):
        raise ValueError("compute_dyre_lobco requires strictly positive feature values (psi_vals > 0)")
    if np.any(m_vals <= m0):
        raise ValueError(f"compute_dyre_lobco requires m_vals > m0 ({m0})")
    log_x = np.log(psi_vals)
    log_ex = np.log(m_vals - m0)
    log_m = np.log(m_vals)

    if mode == "geom":
        a_full = float(np.exp(np.mean(log_ex - log_x)))
        beta_full = 1.0
        pred_glob = m0 + a_full * psi_vals
    elif mode == "ols":
        a_full = float(np.dot(psi_vals, m_vals - m0) / np.dot(psi_vals, psi_vals))
        beta_full = 1.0
        pred_glob = m0 + a_full * psi_vals
    elif mode == "power":
        beta_full, ic, *_ = stats.linregress(log_x, log_ex)
        a_full = float(np.exp(ic))
        pred_glob = m0 + a_full * (psi_vals ** beta_full)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    unique_cls = sorted(set(classes))
    if len(unique_cls) < 2:
        raise ValueError("compute_dyre_lobco requires at least 2 distinct bonding classes")
    pred_lobco = np.zeros_like(m_vals)
    for cls in unique_cls:
        tr = np.array([c != cls for c in classes])
        te = ~tr
        if mode == "geom":
            a_tr = float(np.exp(np.mean(log_ex[tr] - log_x[tr])))
            pred_lobco[te] = m0 + a_tr * psi_vals[te]
        elif mode == "ols":
            a_tr = float(np.dot(psi_vals[tr], m_vals[tr] - m0) / np.dot(psi_vals[tr], psi_vals[tr]))
            pred_lobco[te] = m0 + a_tr * psi_vals[te]
        else:
            b_tr, ic_tr, *_ = stats.linregress(log_x[tr], log_ex[tr])
            pred_lobco[te] = m0 + np.exp(ic_tr + b_tr * log_x[te])

    r_glob = float(stats.pearsonr(np.log(pred_glob), log_m)[0])
    rho_glob = float(stats.spearmanr(pred_glob, m_vals)[0])
    r_lobco = float(stats.pearsonr(np.log(pred_lobco), log_m)[0])
    rho_lobco = float(stats.spearmanr(pred_lobco, m_vals)[0])
    mre_pct = float(np.median(np.abs(pred_lobco - m_vals) / m_vals) * 100.0)
    meanre_pct = float(np.mean(np.abs(pred_lobco - m_vals) / m_vals) * 100.0)

    per_class = {}
    exp_meds, pred_meds = [], []
    for cls in unique_cls:
        mask = np.array([c == cls for c in classes])
        em = float(np.median(m_vals[mask]))
        pm = float(np.median(pred_lobco[mask]))
        exp_meds.append(em); pred_meds.append(pm)
        if int(np.sum(mask)) >= 3 and np.ptp(psi_vals[mask]) > 0.0 and np.ptp(m_vals[mask]) > 0.0:
            rho_in = float(stats.spearmanr(psi_vals[mask], m_vals[mask])[0])
        else:
            rho_in = None
        per_class[cls] = {
            "n": int(np.sum(mask)),
            "exp_med": round(em, 1),
            "pred_med": round(pm, 1),
            "bias_pct": round((pm - em) / em * 100.0, 1),
            "within_rho": round(rho_in, 3) if rho_in is not None else None,
        }
    cls_med_rho = float(stats.spearmanr(pred_meds, exp_meds)[0]) if len(unique_cls) >= 3 else None
    return {
        "n": int(len(m_vals)),
        "mode": mode,
        "A_full": round(a_full, 4),
        "beta_full": round(float(beta_full), 4),
        "glob_r_logm": round(r_glob, 4),
        "glob_rho": round(rho_glob, 4),
        "lobco_r_logm": round(r_lobco, 4),
        "lobco_rho": round(rho_lobco, 4),
        "lobco_mre_pct": round(mre_pct, 1),
        "lobco_meanre_pct": round(meanre_pct, 1),
        "class_median_rho": round(cls_med_rho, 4) if cls_med_rho is not None else None,
        "per_class": per_class,
    }


def eval_baseline_lobco(x: np.ndarray, m: np.ndarray, cls: np.ndarray) -> dict[str, Any]:
    pl_lin, pl_log = np.zeros_like(m), np.zeros_like(m)
    for c in np.unique(cls):
        tr = cls != c
        te = ~tr
        sl, ic, *_ = stats.linregress(x[tr], m[tr])
        pl_lin[te] = ic + sl * x[te]
        sl2, ic2, *_ = stats.linregress(np.log(x[tr]), np.log(m[tr]))
        pl_log[te] = np.exp(ic2 + sl2 * np.log(x[te]))
    return {
        "raw_r": round(float(stats.pearsonr(x, m)[0]), 4),
        "raw_p": float(stats.pearsonr(x, m)[1]),
        "lobco_lin_r": round(float(stats.pearsonr(pl_lin, m)[0]), 4),
        "lobco_lin_rho": round(float(stats.spearmanr(pl_lin, m)[0]), 4),
        "lobco_lin_mre_pct": round(float(np.median(np.abs(pl_lin - m) / m) * 100.0), 1),
        "lobco_loglog_r": round(float(stats.pearsonr(np.log(np.clip(pl_log, 1e-6, None)), np.log(m))[0]), 4),
        "lobco_loglog_rho": round(float(stats.spearmanr(pl_log, m)[0]), 4),
        "lobco_loglog_mre_pct": round(float(np.median(np.abs(pl_log - m) / m) * 100.0), 1),
    }


def exact_anova_slope_decomp(psi: np.ndarray, m: np.ndarray, cls: list[str]) -> dict[str, Any]:
    """Exact material-weighted ANOVA decomposition of the pooled log-log slope into between-class and within-class slopes."""
    lx = np.log(psi)
    ly = np.log(m - 16.0)
    lm = np.log(m)
    by_c: dict[str, list[int]] = {}
    for i, c in enumerate(cls):
        by_c.setdefault(c, []).append(i)
    x_bar = np.zeros_like(lx)
    y_bar = np.zeros_like(ly)
    lm_bar = np.zeros_like(lm)
    for idxs in by_c.values():
        x_bar[idxs] = np.mean(lx[idxs])
        y_bar[idxs] = np.mean(ly[idxs])
        lm_bar[idxs] = np.mean(lm[idxs])
    dx_b = x_bar - np.mean(lx)
    dy_b = y_bar - np.mean(ly)
    dx_w = lx - x_bar
    dy_w = ly - y_bar
    b_between = float(np.dot(dx_b, dy_b) / np.dot(dx_b, dx_b))
    b_within = float(np.dot(dx_w, dy_w) / np.dot(dx_w, dx_w))
    b_pooled = float(stats.linregress(lx, ly)[0])
    # Exact check: pooled slope is weighted combination of between and within slopes
    w_b = float(np.dot(dx_b, dx_b) / (np.dot(dx_b, dx_b) + np.dot(dx_w, dx_w)))
    require(abs(b_pooled - (w_b * b_between + (1.0 - w_b) * b_within)) < 1e-10, "ANOVA slope decomposition identity failed")
    return {
        "pooled_beta": round(b_pooled, 4),
        "between_class_beta_weighted": round(b_between, 5),
        "within_class_beta": round(b_within, 5),
        "within_class_r": round(float(stats.pearsonr(dx_w, dy_w)[0]), 4),
        "insample_class_mean_r_logm": round(float(stats.pearsonr(lm_bar, lm)[0]), 4),
    }


def run_permutations(psi: np.ndarray, m: np.ndarray, cls: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    def lobco_r(m_arr: np.ndarray) -> float:
        pred = np.zeros_like(m_arr)
        for c in np.unique(cls):
            tr = cls != c
            te = ~tr
            a_tr = np.exp(np.mean(np.log(m_arr[tr] - 16.0) - np.log(psi[tr])))
            pred[te] = 16.0 + a_tr * psi[te]
        return float(stats.pearsonr(np.log(pred), np.log(m_arr))[0])

    obs = lobco_r(m)
    pooled_ge = sum(1 for _ in range(n_perm) if lobco_r(rng.permutation(m)) >= obs)
    idx_by_c = [np.where(cls == c)[0] for c in np.unique(cls)]
    within_ge = 0
    for _ in range(n_perm):
        mp = m.copy()
        for idx in idx_by_c:
            mp[idx] = rng.permutation(mp[idx])
        if lobco_r(mp) >= obs:
            within_ge += 1
    return {
        "seed": seed,
        "obs_lobco_r": round(obs, 4),
        "n_perm": n_perm,
        "pooled_exceedances": int(pooled_ge),
        "pooled_p_hat": round((pooled_ge + 1) / (n_perm + 1), 5),
        "within_class_exceedances": int(within_ge),
        "within_class_p_hat": round((within_ge + 1) / (n_perm + 1), 4),
    }


def main_replay(store: DataStore, run_perms: bool = True) -> dict[str, Any]:
    inorg = store.load_json("inorg47_mace_master.json")["materials"]
    raw_struct = store.load_json("inorg47_structures_and_spectra.json")
    fp64_data = store.load_json("strict_minima_fp64_14.json")
    mol6 = store.load_json("molecular6_maceoff_master.json")["results"]
    c53 = store.load_json("cleanroom_verify_53_universal_law.json")
    cr47 = store.load_json("cleanroom_verify_inorg47.json")
    phase2 = store.load_json("phase2_dynamics_master.json")["materials"]
    orb = store.load_json("orb_v3_curl_audit.json")["results"]
    msim = store.load_json("mattersim_core13.json")["results"]
    chg = store.load_json("chgnet_core13.json")["results"]
    zen38 = store.load_json("zenodo_38_oxides_topology.json")
    cls14 = store.load_json("classical_phase2_96cores.json")
    bm53_raw = store.load_json("glass_benchmark_53.json")
    bm_list = bm53_raw if isinstance(bm53_raw, list) else bm53_raw.get("materials", bm53_raw.get("glasses", []))
    bm_map = {x["id"]: x for x in bm_list}

    csv_rows = store.load_csv("table_all53_row_ledger.csv")
    require(len(csv_rows) == 53, f"Expected 53 CSV rows, got {len(csv_rows)}")
    csv_map = {r["id"]: r for r in csv_rows}

    ckn_rh = float(c53["ckn_inter_cleanroom"]["R_H_inter"])
    se_rh = float(c53["se_inter_cleanroom"]["R_H_inter"])

    rec47 = []
    n_snaps_tot, n_snaps_neg = 0, 0
    zero_min_rows = []
    max_fmax_zero_neg = 0.0
    max_psi_med_vs_prod_pct = 0.0
    for r in inorg:
        a = r["agg"]
        pis = r["per_is"]
        evs_raw = np.array(raw_struct[r["id"]]["evals_H"], dtype=float)
        z_indices = []
        rh_quench = []
        for k_i in range(evs_raw.shape[0]):
            n_snaps_tot += 1
            rh_quench.append(rh_from_raw_evals(evs_raw[k_i], None))
            if np.any(evs_raw[k_i] < -1e-4):
                n_snaps_neg += 1
            else:
                z_indices.append(k_i)
        rh_raw = float(a["H_w10_w50_med"])
        rh_trunc = ckn_rh if r["id"] == "CKN" else (se_rh if r["id"] == "Se" else rh_raw)
        ang_rad = math.radians(float(a["angle_std_deg_med"]))
        z_b = float(a["Z_bond_mean_med"])
        psi_prod = rh_raw * ang_rad / z_b
        psi_q = [float(pis[k_i]["H_w10_w50"]) * math.radians(float(pis[k_i]["angle_std_deg"])) / float(pis[k_i]["Z_bond_mean"]) for k_i in range(len(pis))]
        max_psi_med_vs_prod_pct = max(max_psi_med_vs_prod_pct, abs(float(np.median(psi_q)) - psi_prod) / psi_prod * 100.0)
        bm_r = bm_map[r["id"]]
        rho_d = float(bm_r.get("rho_g_cm3", bm_r.get("density_g_cm3", bm_r.get("rho"))))
        kg_val = float(r["KG_exp"])
        nu_iso = round((3.0 * kg_val - 2.0) / (6.0 * kg_val + 2.0), 4)
        csv_r = csv_map[r["id"]]
        require(csv_r["bonding_class"] == r["bonding_class"], f"CSV bonding_class mismatch on {r['id']}")
        require(abs(float(r["m_exp"]) - float(csv_r["m_exp"])) < 1e-6, f"CSV m_exp mismatch on {r['id']}")
        require(abs(kg_val - float(csv_r["KG_exp"])) < 1e-4, f"CSV KG_exp mismatch on {r['id']}")
        require(abs(rho_d - float(csv_r["rho_g_cm3"])) < 1e-3, f"CSV rho mismatch on {r['id']}")
        require(abs(nu_iso - float(csv_r["nu_exp"])) < 1e-4, f"CSV nu mismatch on {r['id']}")
        require(abs(rh_raw - float(csv_r["R_H"])) < 2e-4, f"CSV R_H mismatch on {r['id']}")
        require(abs(psi_prod - float(csv_r["Psi_rad"])) < 2e-5, f"CSV Psi_rad mismatch on {r['id']}")
        require(abs(z_b - float(csv_r["Z_bond"])) < 1e-3, f"CSV Z_bond mismatch on {r['id']}")
        require(abs(float(a["angle_std_deg_med"]) - float(csv_r["sigma_theta_local_deg"])) < 2e-2, f"CSV sigma_theta mismatch on {r['id']}")
        require(abs(float(a["cv_vor_vol_med"]) - float(csv_r["cv_vor_vol"])) < 2e-3, f"CSV cv_vor mismatch on {r['id']}")
        rec47.append({
            "id": r["id"], "cls": r["bonding_class"], "m": float(r["m_exp"]),
            "N": int(r["N"]), "kg": kg_val, "nu": nu_iso, "rho": rho_d,
            "R_H": rh_raw, "R_H_trunc": rh_trunc, "ang_deg": float(a["angle_std_deg_med"]), "ang_rad": ang_rad, "Z": z_b,
            "psi_rad": psi_prod, "psi_trunc_rad": rh_trunc * ang_rad / z_b,
            "cv_vor": float(a["cv_vor_vol_med"]),
            "f_NA": float(a["f_NA_med"]),
            "fmax_med": float(np.median([q["fmax_is"] for q in pis])),
            "gamma": float(np.median([q["H_gamma_G_low_med"] for q in pis])),
            "G_aff": float(a["G_aff_GPa_med"]),
            "LamD05": float(a["D_Lam_DW_q05_med"]),
            "L_half": float(r["box_L_A"]) / 2.0,
        })
        if r["id"] != "Se" and z_indices:
            max_fmax_zero_neg = max(max_fmax_zero_neg, max(float(pis[k_i]["fmax_is"]) for k_i in z_indices))
            rh_z = float(np.median([float(pis[k_i]["H_w10_w50"]) for k_i in z_indices]))
            ang_z = math.radians(float(np.median([pis[k_i]["angle_std_deg"] for k_i in z_indices])))
            z_z = float(np.median([pis[k_i]["Z_bond_mean"] for k_i in z_indices]))
            zero_min_rows.append({"id": r["id"], "cls": r["bonding_class"], "m": float(r["m_exp"]), "psi_rad": rh_z * ang_z / z_z})

    rec46 = [r for r in rec47 if r["id"] != "Se"]
    rec45 = [r for r in rec46 if r["id"] != "CKN"]
    rec_fmax05 = [r for r in rec46 if r["fmax_med"] <= 0.05]

    psi47_arr = np.array([r["psi_rad"] for r in rec47])
    m47_arr = np.array([r["m"] for r in rec47])
    c47_list = [r["cls"] for r in rec47]
    psi46_arr = np.array([r["psi_rad"] for r in rec46])
    m46_arr = np.array([r["m"] for r in rec46])
    c46_list = [r["cls"] for r in rec46]

    inorg47_geom = compute_dyre_lobco(psi47_arr, m47_arr, c47_list, mode="geom")
    inorg47_ols  = compute_dyre_lobco(psi47_arr, m47_arr, c47_list, mode="ols")
    inorg47_pow  = compute_dyre_lobco(psi47_arr, m47_arr, c47_list, mode="power")
    inorg46_geom = compute_dyre_lobco(psi46_arr, m46_arr, c46_list, mode="geom")
    inorg46_ols  = compute_dyre_lobco(psi46_arr, m46_arr, c46_list, mode="ols")
    inorg46_pow  = compute_dyre_lobco(psi46_arr, m46_arr, c46_list, mode="power")
    inorg47_trunc = compute_dyre_lobco(np.array([r["psi_trunc_rad"] for r in rec47]), m47_arr, c47_list, mode="geom")
    inorg46_trunc = compute_dyre_lobco(np.array([r["psi_trunc_rad"] for r in rec46]), m46_arr, c46_list, mode="geom")
    inorg45_geom = compute_dyre_lobco(np.array([r["psi_rad"] for r in rec45]), np.array([r["m"] for r in rec45]), [r["cls"] for r in rec45], mode="geom")
    zero_neg_sub = compute_dyre_lobco(np.array([r["psi_rad"] for r in zero_min_rows]), np.array([r["m"] for r in zero_min_rows]), [r["cls"] for r in zero_min_rows], mode="geom")
    fmax05_sub   = compute_dyre_lobco(np.array([r["psi_rad"] for r in rec_fmax05]), np.array([r["m"] for r in rec_fmax05]), [r["cls"] for r in rec_fmax05], mode="geom")

    decomp47 = exact_anova_slope_decomp(psi47_arr, m47_arr, c47_list)
    decomp46 = exact_anova_slope_decomp(psi46_arr, m46_arr, c46_list)

    rng_b = np.random.default_rng(123)
    A46_g = inorg46_geom["A_full"]
    b_betas, b_grs, b_grhos = [], [], []
    for _ in range(5000):
        idx = rng_b.integers(0, len(m46_arr), len(m46_arr))
        b_betas.append(stats.linregress(np.log(psi46_arr[idx]), np.log(m46_arr[idx] - 16.0))[0])
        pg = 16.0 + A46_g * psi46_arr[idx]
        b_grs.append(stats.pearsonr(np.log(pg), np.log(m46_arr[idx]))[0])
        b_grhos.append(stats.spearmanr(pg, m46_arr[idx])[0])
    boot46 = {
        "seed": 123, "B": 5000, "note": "conditional row-resampling diagnostic at fixed A_geom",
        "beta_ci95": [round(float(x), 3) for x in np.percentile(b_betas, [2.5, 97.5])],
        "glob_r_ci95": [round(float(x), 3) for x in np.percentile(b_grs, [2.5, 97.5])],
        "glob_rho_ci95": [round(float(x), 3) for x in np.percentile(b_grhos, [2.5, 97.5])],
    }

    ab_drh = compute_dyre_lobco(np.array([r["ang_rad"] / r["Z"] for r in rec46]), m46_arr, c46_list, mode="power")
    ab_dz  = compute_dyre_lobco(np.array([r["R_H"] * r["ang_rad"] for r in rec46]), m46_arr, c46_list, mode="power")
    ab_ds  = compute_dyre_lobco(np.array([r["R_H"] / r["Z"] for r in rec46]), m46_arr, c46_list, mode="power")
    ab_sz47_g = compute_dyre_lobco(np.array([r["ang_rad"] / r["Z"] for r in rec47]), m47_arr, c47_list, mode="geom")
    ab_rh47_g = compute_dyre_lobco(np.array([r["R_H"] for r in rec47]), m47_arr, c47_list, mode="geom")
    ab_sz46_g = compute_dyre_lobco(np.array([r["ang_rad"] / r["Z"] for r in rec46]), m46_arr, c46_list, mode="geom")
    ab_rh46_g = compute_dyre_lobco(np.array([r["R_H"] for r in rec46]), m46_arr, c46_list, mode="geom")
    def const_med_oof_mre(m_v: np.ndarray, cls_v: list[str]) -> float:
        ca = np.array(cls_v)
        pr = np.zeros_like(m_v)
        for uc in sorted(set(cls_v)):
            tr = ca != uc; te = ~tr
            pr[te] = float(np.median(m_v[tr]))
        return round(float(np.median(np.abs(pr - m_v) / m_v) * 100.0), 1)
    abl46 = {
        "drop_R_H": {"r": ab_drh["lobco_r_logm"], "mre_pct": ab_drh["lobco_mre_pct"], "metallic_med": ab_drh["per_class"]["metallic"]["pred_med"]},
        "drop_1_over_Z": {"r": ab_dz["lobco_r_logm"], "mre_pct": ab_dz["lobco_mre_pct"], "metallic_med": ab_dz["per_class"]["metallic"]["pred_med"]},
        "drop_sigma_theta": {"r": ab_ds["lobco_r_logm"], "mre_pct": ab_ds["lobco_mre_pct"]},
        "geom_sig_over_Z_47": {"r": ab_sz47_g["lobco_r_logm"], "mre_pct": ab_sz47_g["lobco_mre_pct"]},
        "geom_R_H_only_47": {"r": ab_rh47_g["lobco_r_logm"], "mre_pct": ab_rh47_g["lobco_mre_pct"]},
        "geom_sig_over_Z_46": {"r": ab_sz46_g["lobco_r_logm"], "mre_pct": ab_sz46_g["lobco_mre_pct"]},
        "geom_R_H_only_46": {"r": ab_rh46_g["lobco_r_logm"], "mre_pct": ab_rh46_g["lobco_mre_pct"]},
        "const_median_oof_mre_47_pct": const_med_oof_mre(m47_arr, c47_list),
        "const_median_oof_mre_46_pct": const_med_oof_mre(m46_arr, c46_list),
    }

    # 2. Molecular 6-liquid sensitivity + glycerol per-quench medians
    A46_o = inorg46_ols["A_full"]
    A46_p = inorg46_pow["A_full"]
    b46_p = inorg46_pow["beta_full"]
    mol_recs = []
    gly_pairs = []
    for r in mol6:
        qs = r["quenches"]
        rh = float(np.median([q["inter_H"]["R_w10_50"] for q in qs]))
        ang_deg = float(np.median([q["com_topo"]["com_angle_std_deg"] for q in qs]))
        ang_rad = math.radians(ang_deg)
        z_m = float(np.median([q["com_topo"]["com_Z_mean"] for q in qs]))
        gam = float(np.median([q["gamma_G_low"] for q in qs]))
        psi_mol = rh * ang_rad / z_m
        csv_m = csv_map[r["id"]]
        require(csv_m["bonding_class"] == "molecular", f"CSV molecular class mismatch on {r['id']}")
        require(abs(float(r["m_exp"]) - float(csv_m["m_exp"])) < 1e-6, f"CSV molecular m_exp mismatch on {r['id']}")
        require(abs(float(r["rho"]) - float(csv_m["rho_g_cm3"])) < 1e-3, f"CSV molecular rho mismatch on {r['id']}")
        require(abs(rh - float(csv_m["R_H"])) < 1e-4, f"CSV molecular R_H mismatch on {r['id']}")
        require(abs(ang_deg - float(csv_m["sigma_theta_local_deg"])) < 2e-2, f"CSV molecular angle mismatch on {r['id']}")
        require(abs(z_m - float(csv_m["Z_bond"])) < 1e-3, f"CSV molecular Z mismatch on {r['id']}")
        require(abs(psi_mol - float(csv_m["Psi_rad"])) < 2e-5, f"CSV molecular Psi_rad mismatch on {r['id']}")
        require(abs(gam - float(csv_m["Gamma_G_low_aff"])) < 2e-2, f"CSV molecular Gamma mismatch on {r['id']}")
        if r["id"] == "Glycerol":
            gly_pairs = [[round(float(q["inter_H"]["Lambda_DW"]), 2), round(float(q["inter_H"]["Lambda_DW_trim5"]), 2)] for q in qs]
        mol_recs.append({
            "id": r["id"], "m": float(r["m_exp"]), "cls": "molecular", "rho": float(r["rho"]),
            "psi_rad": psi_mol, "psi_rad_z12": rh * ang_rad / 12.0, "gamma": gam,
        })
    mol_sens = {
        "exp_med": float(np.median([r["m"] for r in mol_recs])),
        "pred_135rNN_geom_med": round(float(np.median([16.0 + A46_g * r["psi_rad"] for r in mol_recs])), 1),
        "pred_135rNN_ols_med": round(float(np.median([16.0 + A46_o * r["psi_rad"] for r in mol_recs])), 1),
        "pred_135rNN_pow_med": round(float(np.median([16.0 + A46_p * (r["psi_rad"] ** b46_p) for r in mol_recs])), 1),
        "pred_Z12_geom_med": round(float(np.median([16.0 + A46_g * r["psi_rad_z12"] for r in mol_recs])), 1),
        "pred_Z12_ols_med": round(float(np.median([16.0 + A46_o * r["psi_rad_z12"] for r in mol_recs])), 1),
        "pred_Z12_pow_med": round(float(np.median([16.0 + A46_p * (r["psi_rad_z12"] ** b46_p) for r in mol_recs])), 1),
        "within_rho_135rNN": round(float(stats.spearmanr([r["psi_rad"] for r in mol_recs], [r["m"] for r in mol_recs])[0]), 3),
        "m_toluidine_gamma": round([r["gamma"] for r in mol_recs if r["id"] == "mToluidine"][0], 2),
        "glycerol_quench_pairs_untrim_trim5": gly_pairs,
        "glycerol_medians_untrim_trim5": [round(float(np.median([p[0] for p in gly_pairs])), 2), round(float(np.median([p[1] for p in gly_pairs])), 2)],
    }
    full52_rows = rec46 + mol_recs
    full52_geom = compute_dyre_lobco(np.array([r["psi_rad"] for r in full52_rows]), np.array([r["m"] for r in full52_rows]), [r["cls"] for r in full52_rows], mode="geom")
    full52_ols  = compute_dyre_lobco(np.array([r["psi_rad"] for r in full52_rows]), np.array([r["m"] for r in full52_rows]), [r["cls"] for r in full52_rows], mode="ols")

    c47_arr = np.array(c47_list)
    c46_arr = np.array(c46_list)
    baselines = {
        "inorg47_KG": eval_baseline_lobco(np.array([r["kg"] for r in rec47]), m47_arr, c47_arr),
        "inorg47_nu": eval_baseline_lobco(np.array([r["nu"] for r in rec47]), m47_arr, c47_arr),
        "inorg47_rho": eval_baseline_lobco(np.array([r["rho"] for r in rec47]), m47_arr, c47_arr),
        "full52_rho": eval_baseline_lobco(np.array([r["rho"] for r in full52_rows]), np.array([r["m"] for r in full52_rows]), np.array([r["cls"] for r in full52_rows])),
        "inorg47_matched_1param_KG": compute_dyre_lobco(np.array([r["kg"] for r in rec47]), m47_arr, c47_list, mode="geom"),
        "inorg47_matched_1param_nu": compute_dyre_lobco(np.array([r["nu"] for r in rec47]), m47_arr, c47_list, mode="geom"),
        "inorg47_matched_1param_rho": compute_dyre_lobco(np.array([r["rho"] for r in rec47]), m47_arr, c47_list, mode="geom"),
        "inorg46_matched_1param_KG": compute_dyre_lobco(np.array([r["kg"] for r in rec46]), m46_arr, c46_list, mode="geom"),
        "inorg46_matched_1param_nu": compute_dyre_lobco(np.array([r["nu"] for r in rec46]), m46_arr, c46_list, mode="geom"),
        "inorg46_matched_1param_rho": compute_dyre_lobco(np.array([r["rho"] for r in rec46]), m46_arr, c46_list, mode="geom"),
    }

    perms46 = run_permutations(psi46_arr, m46_arr, c46_arr, n_perm=10000, seed=42) if run_perms else None
    perms52 = run_permutations(np.array([r["psi_rad"] for r in full52_rows]), np.array([r["m"] for r in full52_rows]), np.array([r["cls"] for r in full52_rows]), n_perm=10000, seed=42) if run_perms else None

    # 4. Voronoi CV(V_Vor), Phi_frag, External 38 Oxides (RECOMPUTED from 38 paired rows) & Gruneisen
    met = [r for r in rec47 if r["cls"] == "metallic"]
    modox = [r for r in rec47 if r["cls"] == "modified_oxide"]
    nmet33 = [r for r in rec47 if r["cls"] != "metallic" and r["id"] != "CKN"]
    nm34 = [r for r in rec47 if r["cls"] != "metallic"]
    nm32 = [r for r in nm34 if r["id"] not in ("CKN", "Se")]
    z38_rows = cr47["zenodo_38_per_glass"]
    require(len(z38_rows) == 38, f"Expected 38 external oxide rows, got {len(z38_rows)}")
    z38_l0 = np.array([float(x["L0_cv_vor_vol"]) for x in z38_rows])
    z38_l2 = np.array([float(x["L2_cv_vor_vol"]) for x in z38_rows])
    met_r_res = stats.pearsonr([r["cv_vor"] for r in met], [r["m"] for r in met])
    voronoi = {
        "metallic_n13_r": round(float(met_r_res[0]), 4),
        "metallic_n13_p": float(f"{float(met_r_res[1]):.6e}"),
        "metallic_n13_p_bonf6": round(min(1.0, 6.0 * float(met_r_res[1])), 5),
        "metallic_n13_rho": round(float(stats.spearmanr([r["cv_vor"] for r in met], [r["m"] for r in met])[0]), 4),
        "nonmetallic_n33_r": round(float(stats.pearsonr([r["cv_vor"] for r in nmet33], [r["m"] for r in nmet33])[0]), 4),
        "all47_r": round(float(stats.pearsonr([r["cv_vor"] for r in rec47], m47_arr)[0]), 4),
        "all47_rho": round(float(stats.spearmanr([r["cv_vor"] for r in rec47], m47_arr)[0]), 4),
        "phi_frag_metallic_rho": round(float(stats.spearmanr([r["psi_rad"] * r["f_NA"] / r["cv_vor"] for r in met], [r["m"] for r in met])[0]), 3),
        "phi_frag_modox_rho": round(float(stats.spearmanr([r["psi_rad"] * r["f_NA"] / r["cv_vor"] for r in modox], [r["m"] for r in modox])[0]), 3),
        "external_38_oxides_cv_vor_r_recomputed": round(float(stats.pearsonr(z38_l0, z38_l2)[0]), 6),
        "external_38_oxides_cv_vor_rho_recomputed": round(float(stats.spearmanr(z38_l0, z38_l2)[0]), 6),
        "external_38_oxides_angle_std_r": float(zen38["L0_vs_L2_angle_std"]["pearson_r"]),
        "external_38_oxides_Z_bond_r": float(zen38["L0_vs_L2_Z_bond"]["pearson_r"]),
    }
    gruneisen = {
        "status": "unaudited_exploratory_diagnostic_per_mode_lambda_pm_and_fallback_flags_not_archived",
        "nonmetallic_n34_rho": round(float(stats.spearmanr([r["gamma"] for r in nm34], [r["m"] for r in nm34])[0]), 4),
        "nonmetallic_n32_rho": round(float(stats.spearmanr([r["gamma"] for r in nm32], [r["m"] for r in nm32])[0]), 4),
        "metallic_n13_rho": round(float(stats.spearmanr([r["gamma"] for r in met], [r["m"] for r in met])[0]), 4),
    }

    # 5. Cross-architecture (MatterSim-v1, CHGNet v0.3.0 Core-13 full Psi, & Orb-v3)
    inorg_map = {r["id"]: r for r in rec47}
    ms_map = {r["id"]: r for r in msim}
    ms_rh_x = [inorg_map[r["id"]]["R_H"] for r in msim if r["id"] in inorg_map]
    ms_rh_y = [float(r["sk10_sk50"]) for r in msim if r["id"] in inorg_map]
    ms_rh_ard = [abs(y - x) / x * 100.0 for x, y in zip(ms_rh_x, ms_rh_y)]
    ms_g_ard = [abs(float(r["G_born"]) - inorg_map[r["id"]]["G_aff"]) / inorg_map[r["id"]]["G_aff"] * 100.0 for r in msim if r["id"] in inorg_map]
    ms_lamd_x = [inorg_map[r["id"]]["LamD05"] for r in msim if r["id"] in inorg_map]
    ms_lamd_y = [float(r["lambda_dw_D05"]) for r in msim if r["id"] in inorg_map]
    ms_z_x = [inorg_map[r["id"]]["Z"] for r in msim if r["id"] in inorg_map]
    ms_z_y = [float(r["Z_bond"]) for r in msim if r["id"] in inorg_map]
    ms_curl_med = float(np.median([float(r["eta_curl"]) for r in msim]))

    chg_psi_x = [inorg_map[r["id"]]["psi_rad"] for r in chg]
    chg_psi_y = [float(r["R_H"]) * math.radians(float(r["sigma_theta_local"])) / float(r["Z_bond"]) for r in chg]
    chg_rh_x  = [inorg_map[r["id"]]["R_H"] for r in chg]
    chg_rh_y  = [float(r["R_H"]) for r in chg]
    chg_ang_x = [inorg_map[r["id"]]["ang_deg"] for r in chg]
    chg_ang_y = [float(r["sigma_theta_local"]) for r in chg]
    chg_z_x   = [inorg_map[r["id"]]["Z"] for r in chg]
    chg_z_y   = [float(r["Z_bond"]) for r in chg]
    chg_cv_x  = [inorg_map[r["id"]]["cv_vor"] for r in chg]
    chg_cv_y  = [float(r["cv_vor_vol"]) for r in chg]
    chg_m     = [float(r["m_exp"]) for r in chg]
    chg_psi_ard = [abs(y - x) / x * 100.0 for x, y in zip(chg_psi_x, chg_psi_y)]
    chg_rh_ard  = [abs(y - x) / x * 100.0 for x, y in zip(chg_rh_x, chg_rh_y)]
    chg_curl_med = float(np.median([float(r["eta_curl"]) for r in chg]))

    orb_dir_cplx = [float(r["orb_direct"]["frac_complex_eigs"]) * 100.0 for r in orb]
    orb_dir_curl = [float(r["orb_direct"]["eta_curl"]) for r in orb]
    orb_cons_cplx = [float(r["orb_conservative"]["frac_complex_eigs"]) * 100.0 for r in orb]
    orb_cons_curl = [float(r["orb_conservative"]["eta_curl"]) for r in orb]
    orb_cons_rh_x = [inorg_map[r["id"]]["R_H"] for r in orb if r["id"] in inorg_map]
    orb_cons_rh_y = [float(r["orb_conservative"]["sk10_sk50"]) for r in orb if r["id"] in inorg_map]
    orb_ms_rh_x = [float(ms_map[r["id"]]["sk10_sk50"]) for r in orb if r["id"] in ms_map]
    orb_ms_rh_y = [float(r["orb_conservative"]["sk10_sk50"]) for r in orb if r["id"] in ms_map]
    orb_ms_lam_x = [float(ms_map[r["id"]]["lambda_dw_H05"]) for r in orb if r["id"] in ms_map]
    orb_ms_lam_y = [float(r["orb_conservative"]["lambda_dw_H05"]) for r in orb if r["id"] in ms_map]

    cross_arch = {
        "mattersim_n": len(ms_rh_x),
        "mattersim_R_H_r": round(float(stats.pearsonr(ms_rh_x, ms_rh_y)[0]), 4),
        "mattersim_R_H_rho": round(float(stats.spearmanr(ms_rh_x, ms_rh_y)[0]), 4),
        "mattersim_Z_bond_r": round(float(stats.pearsonr(ms_z_x, ms_z_y)[0]), 4),
        "mattersim_R_H_med_ard_pct": round(float(np.median(ms_rh_ard)), 2),
        "mattersim_G_aff_med_ard_pct": round(float(np.median(ms_g_ard)), 1),
        "mattersim_G_aff_max_ard_pct": round(float(np.max(ms_g_ard)), 1),
        "mattersim_LamD05_r": round(float(stats.pearsonr(ms_lamd_x, ms_lamd_y)[0]), 4),
        "mattersim_LamD05_rho": round(float(stats.spearmanr(ms_lamd_x, ms_lamd_y)[0]), 4),
        "mattersim_eta_curl_med": round(ms_curl_med, 6),
        "chgnet_n": len(chg),
        "chgnet_Psi_r": round(float(stats.pearsonr(chg_psi_x, chg_psi_y)[0]), 4),
        "chgnet_Psi_rho": round(float(stats.spearmanr(chg_psi_x, chg_psi_y)[0]), 4),
        "chgnet_Psi_med_ard_pct": round(float(np.median(chg_psi_ard)), 2),
        "chgnet_R_H_r": round(float(stats.pearsonr(chg_rh_x, chg_rh_y)[0]), 4),
        "chgnet_R_H_med_ard_pct": round(float(np.median(chg_rh_ard)), 2),
        "chgnet_eta_curl_med": round(chg_curl_med, 6),
        "chgnet_eta_curl_range": [round(float(min(float(r["eta_curl"]) for r in chg)), 5), round(float(max(float(r["eta_curl"]) for r in chg)), 5)],
        "chgnet_ang_r": round(float(stats.pearsonr(chg_ang_x, chg_ang_y)[0]), 4),
        "chgnet_Z_r": round(float(stats.pearsonr(chg_z_x, chg_z_y)[0]), 4),
        "chgnet_cv_vor_r": round(float(stats.pearsonr(chg_cv_x, chg_cv_y)[0]), 4),
        "chgnet_standalone_Psi_vs_m_rho": round(float(stats.spearmanr(chg_psi_y, chg_m)[0]), 4),
        "chgnet_standalone_Psi_vs_m_r_log": round(float(stats.pearsonr(np.log(chg_psi_y), np.log(chg_m))[0]), 4),
        "orb_direct_n": len(orb_dir_cplx),
        "orb_direct_median_complex_pct": round(float(np.median(orb_dir_cplx)), 2),
        "orb_direct_range_complex_pct": [round(float(min(orb_dir_cplx)), 2), round(float(max(orb_dir_cplx)), 2)],
        "orb_direct_max_complex_pct": round(float(np.max(orb_dir_cplx)), 2),
        "orb_direct_median_eta_curl": round(float(np.median(orb_dir_curl)), 4),
        "orb_direct_range_eta_curl": [round(float(min(orb_dir_curl)), 4), round(float(max(orb_dir_curl)), 4)],
        "orb_direct_max_eta_curl": round(float(np.max(orb_dir_curl)), 4),
        "orb_cons_median_complex_pct": round(float(np.median(orb_cons_cplx)), 2),
        "orb_cons_range_complex_pct": [round(float(min(orb_cons_cplx)), 2), round(float(max(orb_cons_cplx)), 2)],
        "orb_cons_median_eta_curl": round(float(np.median(orb_cons_curl)), 4),
        "orb_cons_range_eta_curl": [round(float(min(orb_cons_curl)), 4), round(float(max(orb_cons_curl)), 4)],
        "orb_cons_vs_mace_R_H_r": round(float(stats.pearsonr(orb_cons_rh_x, orb_cons_rh_y)[0]), 4),
        "orb_cons_vs_ms_R_H_r": round(float(stats.pearsonr(orb_ms_rh_x, orb_ms_rh_y)[0]), 4),
        "orb_cons_vs_ms_LamH05_r": round(float(stats.pearsonr(orb_ms_lam_x, orb_ms_lam_y)[0]), 4),
        "orb_cons_vs_ms_LamH05_rho": round(float(stats.spearmanr(orb_ms_lam_x, orb_ms_lam_y)[0]), 4),
    }

    # 6. Classical 14-system controls (including exact 8-IS Gruneisen IQRs & R_H)
    p1_cls = cls14["part1_exact_lr_elastic"]
    classical = {
        "n_systems": len(p1_cls),
        "BKS_SiO2_G_rel_GPa": round(float(p1_cls["BKS_SiO2"]["G_rel"]) * 160.2176634, 1),
        "BKS_SiO2_R_H": round(float(p1_cls["BKS_SiO2"]["sk10_sk50"]), 4),
        "BKS_SiO2_gamma_G_low": round(float(p1_cls["BKS_SiO2"]["gamma_G_low"]), 2),
        "BKS_SiO2_gamma_iqr": round(float(p1_cls["BKS_SiO2"]["gamma_G_low_iqr"]), 2),
        "EAM_Cu50Zr50_R_H": round(float(p1_cls["EAM_Cu50Zr50"]["sk10_sk50"]), 4),
        "EAM_Cu50Zr50_gamma_G_low": round(float(p1_cls["EAM_Cu50Zr50"]["gamma_G_low"]), 2),
        "EAM_Cu50Zr50_gamma_iqr": round(float(p1_cls["EAM_Cu50Zr50"]["gamma_G_low_iqr"]), 2),
        "SW_lam21_gamma_G_low": round(float(p1_cls["SW_lam21.0"]["gamma_G_low"]), 2),
        "SW_lam21_gamma_iqr": round(float(p1_cls["SW_lam21.0"]["gamma_G_low_iqr"]), 2),
    }

    # 7. Phase-2A (all 14 rows, 5-T G_rel OLS slopes/SEs, endpoint GPa splits, and Wilcoxon + Holm)
    r0_hi_14, r0_lo_14, rc_hi_14, rc_lo_14 = [], [], [], []
    r0_hi_11, r0_lo_11, rc_hi_11, rc_lo_11 = [], [], [], []
    r0_hi_6, r0_lo_6, rc_hi_6, rc_lo_6 = [], [], [], []
    above_tm = 0
    post_cage_ids, both_caged_ids, crossing_ids = [], [], []
    table3_rows = {}
    for m in phase2:
        mid = m["id"]
        L_half = inorg_map[mid]["L_half"]
        Tm = float(m["Tm_K"])
        ts = m["T_sweep"]
        Ts = np.array([x["T_K"] for x in ts], float)
        gr = np.array([x["G_rel_GPa"] for x in ts], float)
        ga = np.array([x["G_aff_GPa"] for x in ts], float)
        pos = gr > 0
        lr_rel = stats.linregress(np.log(Ts[pos]), np.log(gr[pos])) if np.sum(pos) >= 3 else None
        lr_aff = stats.linregress(np.log(Ts), np.log(ga))
        hi_d = m["propensity_by_T"]["T_high"]
        lo_d = m["propensity_by_T"]["T_low"]
        if float(hi_d["T_iso_K"]) > Tm:
            above_tm += 1
        if float(lo_d["T_iso_K"]) > Tm:
            above_tm += 1
        t_hi_s = min(ts, key=lambda x: abs(float(x["T_K"]) - float(hi_d["T_iso_K"])))
        t_lo_s = min(ts, key=lambda x: abs(float(x["T_K"]) - float(lo_d["T_iso_K"])))
        tt_hi = float(hi_d["tau_ps"]) / float(t_hi_s["tau_alpha_ps"])
        tt_lo = float(lo_d["tau_ps"]) / float(t_lo_s["tau_alpha_ps"])
        r0h = float([c for c in hi_d["cg_curve"] if c["L_cg_A"] == 0.0][0]["rho_H_ws"])
        r0l = float([c for c in lo_d["cg_curve"] if c["L_cg_A"] == 0.0][0]["rho_H_ws"])
        best_h = max([c for c in hi_d["cg_curve"] if c["L_cg_A"] <= L_half + 1e-9], key=lambda c: c["rho_H_ws"])
        best_l = max([c for c in lo_d["cg_curve"] if c["L_cg_A"] <= L_half + 1e-9], key=lambda c: c["rho_H_ws"])
        rch, rcl = float(best_h["rho_H_ws"]), float(best_l["rho_H_ws"])
        r0_hi_14.append(r0h); r0_lo_14.append(r0l); rc_hi_14.append(rch); rc_lo_14.append(rcl)
        if tt_lo <= 1.0:
            r0_hi_11.append(r0h); r0_lo_11.append(r0l); rc_hi_11.append(rch); rc_lo_11.append(rcl)
            if tt_hi <= 1.0:
                reg = "B"; both_caged_ids.append(mid)
                r0_hi_6.append(r0h); r0_lo_6.append(r0l); rc_hi_6.append(rch); rc_lo_6.append(rcl)
            else:
                reg = "C"; crossing_ids.append(mid)
        else:
            reg = "P"; post_cage_ids.append(mid)
        table3_rows[mid] = {
            "N": int(inorg_map[mid]["N"]), "L_half": round(L_half, 2), "m_exp": int(round(float(m["m_exp"]))),
            "reg": reg, "T_hi_over_Tm": round(float(hi_d["T_iso_K"]) / Tm, 2), "T_lo_over_Tm": round(float(lo_d["T_iso_K"]) / Tm, 2),
            "t_over_tau_hi": round(tt_hi, 2), "t_over_tau_lo": round(tt_lo, 2),
            "beta_Gaff": round(-lr_aff.slope, 3),
            "beta_Grel": round(-lr_rel.slope, 3) if lr_rel else None, "beta_Grel_se": round(lr_rel.stderr, 3) if lr_rel else None,
            "beta_Grel_p": round(lr_rel.pvalue, 4) if lr_rel else None,
            "dGrel_GPa": round(float(gr[-1] - gr[0]), 3), "dGaff_GPa": round(float(ga[-1] - ga[0]), 3),
            "Grel_Tmax_GPa": round(float(gr[0]), 3), "Grel_Thi_GPa": round(float(t_hi_s["G_rel_GPa"]), 3),
            "r0_hi": round(r0h, 3), "r0_lo": round(r0l, 3), "rc_hi": round(rch, 3), "rc_lo": round(rcl, 3),
            "rc_star_over_r1": round(float(best_l["L_over_r1"]), 2),
        }

    p_all14 = float(stats.wilcoxon(r0_lo_14, r0_hi_14, alternative="two-sided", method="exact").pvalue)
    p_cold11 = float(stats.wilcoxon(r0_lo_11, r0_hi_11, alternative="two-sided", method="exact").pvalue)
    p_both6_r0 = float(stats.wilcoxon(r0_lo_6, r0_hi_6, alternative="two-sided", method="exact").pvalue)
    p_both6_rc = float(stats.wilcoxon(rc_lo_6, rc_hi_6, alternative="two-sided", method="exact").pvalue)
    # 1.8 ps lag-window extrapolation audit (3.6 ps trajectory -> max_lag = 1.8 ps) & GeO2 boundary exclusion (n=10)
    extrap_70 = sum(1 for m in phase2 for pt in m["T_sweep"] if pt.get("tau_alpha_ps") is not None and float(pt["tau_alpha_ps"]) > 1.8)
    cold10_hi = [table3_rows[mid]["r0_hi"] for mid in (both_caged_ids + crossing_ids) if mid != "GeO2"]
    cold10_lo = [table3_rows[mid]["r0_lo"] for mid in (both_caged_ids + crossing_ids) if mid != "GeO2"]
    p_cold10_no_geo2 = float(stats.wilcoxon(cold10_lo, cold10_hi, alternative="two-sided", method="exact").pvalue)
    p_holm4 = [
        round(min(1.0, 4.0 * p_all14), 4),
        round(max(min(1.0, 4.0 * p_all14), min(1.0, 3.0 * p_cold11)), 4),
        round(max(min(1.0, 4.0 * p_all14), min(1.0, 3.0 * p_cold11), min(1.0, 2.0 * p_both6_rc)), 4),
        round(max(min(1.0, 4.0 * p_all14), min(1.0, 3.0 * p_cold11), min(1.0, 2.0 * p_both6_rc), p_both6_r0), 4),
    ]
    m_hi14, m_lo14 = float(np.median(r0_hi_14)), float(np.median(r0_lo_14))

    phase2_summary = {
        "n_melts": len(phase2),
        "state_points_above_Tm": f"{above_tm}/28",
        "both_caged_ids": both_caged_ids,
        "crossing_into_caged_ids": crossing_ids,
        "post_cage_ids": post_cage_ids,
        "all14_rc0_med_hi_to_lo": [round(m_hi14, 4), round(m_lo14, 4)],
        "all14_rc0_pct_gain": round((m_lo14 - m_hi14) / m_hi14 * 100.0, 1),
        "all14_rc0_wilcoxon_two_sided_p": round(p_all14, 5),
        "all14_rc0_holm_4tests_p": p_holm4[0],
        "holm_4tests_all_p": {"all14_r0": p_holm4[0], "cold11_r0": p_holm4[1], "both6_rc": p_holm4[2], "both6_r0": p_holm4[3]},
        "all14_clipped_med_hi_to_lo": [round(float(np.median(rc_hi_14)), 4), round(float(np.median(rc_lo_14)), 4)],
        "cold11_rc0_med_hi_to_lo": [round(float(np.median(r0_hi_11)), 4), round(float(np.median(r0_lo_11)), 4)],
        "cold11_rc0_wilcoxon_two_sided_p": round(p_cold11, 5),
        "extrapolated_gt_1p8ps_of_70": extrap_70,
        "cold10_excl_GeO2_rc0_med_hi_to_lo": [round(float(np.median(cold10_hi)), 4), round(float(np.median(cold10_lo)), 4)],
        "cold10_excl_GeO2_rc0_wilcoxon_two_sided_p": round(p_cold10_no_geo2, 5),
        "cold11_clipped_med_hi_to_lo": [round(float(np.median(rc_hi_11)), 4), round(float(np.median(rc_lo_11)), 4)],
        "both6_rc0_med_hi_to_lo": [round(float(np.median(r0_hi_6)), 4), round(float(np.median(r0_lo_6)), 4)],
        "both6_rc0_wilcoxon_two_sided_p": round(p_both6_r0, 5),
        "both6_clipped_med_hi_to_lo": [round(float(np.median(rc_hi_6)), 4), round(float(np.median(rc_lo_6)), 4)],
        "both6_clipped_wilcoxon_two_sided_p": round(p_both6_rc, 5),
        "table3_rows": table3_rows,
    }

    # 8. From-scratch regeneration directly from all 235 raw quenched atomic structures & 235 Hessian spectra + 14 strict fp64 minima + class-level inference!
    z_raw_rec, s_raw_rec, r_raw_rec, fb_raw_rec, sg_raw_rec = [], [], [], [], []
    z_ref, s_ref, r_ref, fb_ref, sg_ref = [], [], [], [], []
    vor_met_raw, vor_met_ref, vor_met_m = [], [], []
    for r in rec47:
        mid = r["id"]
        rs = raw_struct[mid]
        syms = rs["symbols"]
        L = float(rs["cell_L"])
        pos_all = np.array(rs["positions"], dtype=float)
        ev_all = np.array(rs["evals_H"], dtype=float)
        zs, ss, rhs, fbs, sgs, vmet = [], [], [], [], [], []
        for k in range(pos_all.shape[0]):
            zm, sl, fb, sg = geom_from_raw_coords(syms, L, pos_all[k], 1.28)
            zs.append(zm); ss.append(sl); fbs.append(fb); sgs.append(sg)
            rhs.append(rh_from_raw_evals(ev_all[k], None))
            if r["cls"] == "metallic":
                vmet.append(periodic_voronoi_cv_from_coords(pos_all[k], L))
        z_raw_rec.append(float(np.median(zs))); z_ref.append(r["Z"])
        s_raw_rec.append(float(np.median(ss))); s_ref.append(r["ang_deg"])
        r_raw_rec.append(float(np.median(rhs))); r_ref.append(r["R_H"])
        fb_raw_rec.append(float(np.median(fbs))); fb_ref.append(float(csv_map[mid]["f_bridge"]))
        sg_raw_rec.append(float(np.median(sgs))); sg_ref.append(float(csv_map[mid]["sigma_Z_ge3_deg"]))
        if r["cls"] == "metallic":
            vor_met_raw.append(float(np.median(vmet))); vor_met_ref.append(r["cv_vor"]); vor_met_m.append(r["m"])

    ccut_sweep_46 = {}
    ccut_sweep_47 = {}
    ccut_sweep_47_sigZ = {}
    psi_cc47_map: dict[str, np.ndarray] = {}
    sz_cc47_map: dict[str, np.ndarray] = {}
    for cc in (1.20, 1.25, 1.28, 1.32):
        p_cc47, sz_cc47, m_cc47, c_cc47 = [], [], [], []
        for r in rec47:
            mid = r["id"]
            rs = raw_struct[mid]
            syms = rs["symbols"]; L = float(rs["cell_L"])
            pos_all = np.array(rs["positions"], dtype=float); ev_all = np.array(rs["evals_H"], dtype=float)
            zs, ss, rhs = [], [], []
            for k in range(pos_all.shape[0]):
                zm, sl, _, _ = geom_from_raw_coords(syms, L, pos_all[k], cc)
                zs.append(zm); ss.append(sl); rhs.append(rh_from_raw_evals(ev_all[k], None))
            sz_val = math.radians(float(np.median(ss))) / float(np.median(zs))
            sz_cc47.append(sz_val)
            p_cc47.append(float(np.median(rhs)) * sz_val)
            m_cc47.append(r["m"]); c_cc47.append(r["cls"])
        key_c = f"{cc:.2f}"
        psi_cc47_map[key_c] = np.array(p_cc47)
        sz_cc47_map[key_c] = np.array(sz_cc47)
        res_cc47 = compute_dyre_lobco(psi_cc47_map[key_c], np.array(m_cc47), c_cc47, mode="geom")
        ccut_sweep_47[key_c] = {"lobco_r": res_cc47["lobco_r_logm"], "lobco_rho": res_cc47["lobco_rho"], "mre_pct": res_cc47["lobco_mre_pct"], "class_median_rho": res_cc47["class_median_rho"]}
        res_sz47 = compute_dyre_lobco(sz_cc47_map[key_c], np.array(m_cc47), c_cc47, mode="geom")
        ccut_sweep_47_sigZ[key_c] = {"lobco_r": res_sz47["lobco_r_logm"], "lobco_rho": res_sz47["lobco_rho"], "mre_pct": res_sz47["lobco_mre_pct"], "class_median_rho": res_sz47["class_median_rho"]}
        m46_mask = [r["id"] != "Se" for r in rec47]
        res_cc46 = compute_dyre_lobco(np.array([p_cc47[i] for i in range(len(rec47)) if m46_mask[i]]), np.array([m_cc47[i] for i in range(len(rec47)) if m46_mask[i]]), [c_cc47[i] for i in range(len(rec47)) if m46_mask[i]], mode="geom")
        ccut_sweep_46[key_c] = {"lobco_r": res_cc46["lobco_r_logm"], "lobco_rho": res_cc46["lobco_rho"], "mre_pct": res_cc46["lobco_mre_pct"], "class_median_rho": res_cc46["class_median_rho"]}

    # 1) Training-set cutoff selection within each outer LOBCO fold + 2) True inner-LOBCO nested cutoff selection
    def _nested_ccut(tbl: dict[str, np.ndarray], crit: str) -> dict[str, Any]:
        cls_arr = np.array(c47_list)
        preds = np.zeros(len(rec47))
        chosen: dict[str, str] = {}
        for cl in sorted(set(c47_list)):
            tr = cls_arr != cl; te = ~tr
            best_k, best_v, best_A = "", None, 0.0
            for k in ("1.20", "1.25", "1.28", "1.32"):
                x_tr, m_tr = tbl[k][tr], m47_arr[tr]
                A = float(np.exp(np.mean(np.log((m_tr - 16.0) / x_tr))))
                pr_tr = 16.0 + A * x_tr
                val = float(np.median(np.abs(pr_tr - m_tr) / m_tr) * 100.0) if crit == "mre" else float(stats.pearsonr(np.log(pr_tr), np.log(m_tr))[0])
                if best_v is None or (val < best_v if crit == "mre" else val > best_v):
                    best_k, best_v, best_A = k, val, A
            chosen[cl] = best_k
            preds[te] = 16.0 + best_A * tbl[best_k][te]
        return {
            "lobco_r": round(float(stats.pearsonr(np.log(preds), np.log(m47_arr))[0]), 4),
            "mre_pct": round(float(np.median(np.abs(preds - m47_arr) / m47_arr) * 100.0), 1),
            "chosen_per_fold": chosen,
        }

    def _inner_lobco_ccut(tbl: dict[str, np.ndarray]) -> dict[str, Any]:
        cls_arr = np.array(c47_list)
        preds = np.zeros(len(rec47))
        chosen: dict[str, str] = {}
        for cl in sorted(set(c47_list)):
            tr = cls_arr != cl; te = ~tr
            tr_cls = [c47_list[i] for i in range(len(rec47)) if tr[i]]
            best_k, best_mre, best_A = "", None, 0.0
            for k in ("1.20", "1.25", "1.28", "1.32"):
                # Score inner 5-class LOBCO on unrounded MRE (round only for display)
                x_tr_all, m_tr_all = tbl[k][tr], m47_arr[tr]
                tr_cls_arr = np.array(tr_cls)
                pr_in = np.zeros(len(m_tr_all))
                for cl_in in sorted(set(tr_cls)):
                    itr = tr_cls_arr != cl_in; ite = ~itr
                    A_in = float(np.exp(np.mean(np.log((m_tr_all[itr] - 16.0) / x_tr_all[itr]))))
                    pr_in[ite] = 16.0 + A_in * x_tr_all[ite]
                mre_unrounded = float(np.median(np.abs(pr_in - m_tr_all) / m_tr_all) * 100.0)
                if best_mre is None or mre_unrounded < best_mre:
                    best_mre = mre_unrounded
                    best_k = k
                    best_A = float(np.exp(np.mean(np.log((m_tr_all - 16.0) / x_tr_all))))
            chosen[cl] = best_k
            preds[te] = 16.0 + best_A * tbl[best_k][te]
        return {
            "lobco_r": round(float(stats.pearsonr(np.log(preds), np.log(m47_arr))[0]), 4),
            "mre_pct": round(float(np.median(np.abs(preds - m47_arr) / m47_arr) * 100.0), 1),
            "chosen_per_fold": chosen,
        }

    # 3) Descriptive 6-class cluster resampling (B=5000, seed=123) of MRE(const_median) - MRE(model)
    cls_arr47 = np.array(c47_list)
    uniq47 = sorted(set(c47_list))
    idx_map47 = {c: np.where(cls_arr47 == c)[0] for c in uniq47}
    rng_mre = np.random.default_rng(123)
    dm_psi, dm_sz, dm_trp = [], [], []
    for _ in range(5000):
        samp = list(rng_mre.choice(uniq47, size=len(uniq47), replace=True))
        if len(set(samp)) < 2:
            continue
        ii = np.concatenate([idx_map47[c] for c in samp])
        cc_s = np.concatenate([np.full(len(idx_map47[c]), c) for c in samp])
        m_ii = m47_arr[ii]
        pr_cm = np.zeros(len(ii)); pr_p = np.zeros(len(ii)); pr_s = np.zeros(len(ii)); pr_tp = np.zeros(len(ii))
        for c in set(samp):
            tr = cc_s != c; te = ~tr
            pr_cm[te] = float(np.median(m_ii[tr]))
            xp = psi_cc47_map["1.28"][ii[tr]]
            pr_p[te] = 16.0 + float(np.exp(np.mean(np.log((m_ii[tr] - 16.0) / xp)))) * psi_cc47_map["1.28"][ii[te]]
            xs = sz_cc47_map["1.28"][ii[tr]]
            pr_s[te] = 16.0 + float(np.exp(np.mean(np.log((m_ii[tr] - 16.0) / xs)))) * sz_cc47_map["1.28"][ii[te]]
            bc, bv, bA = "", None, 0.0
            for k in ("1.20", "1.25", "1.28", "1.32"):
                xt = psi_cc47_map[k][ii[tr]]
                A = float(np.exp(np.mean(np.log((m_ii[tr] - 16.0) / xt))))
                v = float(np.median(np.abs(16.0 + A * xt - m_ii[tr]) / m_ii[tr]) * 100.0)
                if bv is None or v < bv:
                    bc, bv, bA = k, v, A
            pr_tp[te] = 16.0 + bA * psi_cc47_map[bc][ii[te]]
        mre_cm = float(np.median(np.abs(pr_cm - m_ii) / m_ii) * 100.0)
        dm_psi.append(mre_cm - float(np.median(np.abs(pr_p - m_ii) / m_ii) * 100.0))
        dm_sz.append(mre_cm - float(np.median(np.abs(pr_s - m_ii) / m_ii) * 100.0))
        dm_trp.append(mre_cm - float(np.median(np.abs(pr_tp - m_ii) / m_ii) * 100.0))

    def _summ_dm(vals: list[float]) -> dict[str, Any]:
        a = np.array(vals)
        return {
            "p2p5_p97p5_pp": [round(float(x), 1) for x in np.percentile(a, [2.5, 97.5])],
            "pct_le_zero": round(float(np.mean(a <= 0.0) * 100.0), 1),
        }

    nested_ccut_47 = {
        "Psi_by_train_mre": _nested_ccut(psi_cc47_map, "mre"),
        "Psi_by_train_r": _nested_ccut(psi_cc47_map, "r"),
        "sigZ_by_train_mre": _nested_ccut(sz_cc47_map, "mre"),
        "sigZ_by_train_r": _nested_ccut(sz_cc47_map, "r"),
        "Psi_inner_lobco_mre": _inner_lobco_ccut(psi_cc47_map),
        "sigZ_inner_lobco_mre": _inner_lobco_ccut(sz_cc47_map),
        "delta_mre_const_minus_model_6cls_B5000": {
            "Psi_1p28": _summ_dm(dm_psi),
            "sigZ_1p28": _summ_dm(dm_sz),
            "Psi_outer_train_ccut": _summ_dm(dm_trp),
        },
    }

    cls_bef2_cov = ["covalent_oxide" if r["id"] == "BeF2" else r["cls"] for r in rec47]
    bef2_cov_47 = compute_dyre_lobco(psi47_arr, m47_arr, cls_bef2_cov, mode="geom")
    single_quench_cls_rho_47 = []
    for qk in range(5):
        pq = np.array([float(inorg[i]["per_is"][qk]["H_w10_w50"]) * math.radians(float(inorg[i]["per_is"][qk]["angle_std_deg"])) / float(inorg[i]["per_is"][qk]["Z_bond_mean"]) for i in range(len(inorg))])
        single_quench_cls_rho_47.append(compute_dyre_lobco(pq, m47_arr, c47_list, mode="geom")["class_median_rho"])

    psi_raw_47 = np.array([r_raw_rec[i] * math.radians(s_raw_rec[i]) / z_raw_rec[i] for i in range(len(rec47))])
    raw47_lobco = compute_dyre_lobco(psi_raw_47, m47_arr, c47_list, mode="geom")
    raw46_mask = np.array([r["id"] != "Se" for r in rec47])
    raw46_lobco = compute_dyre_lobco(psi_raw_47[raw46_mask], m47_arr[raw46_mask], [c47_list[i] for i in range(len(rec47)) if raw46_mask[i]], mode="geom")

    raw_regeneration = {
        "n_raw_structures": sum(len(v["positions"]) for v in raw_struct.values()),
        "N_atoms_min": min(len(v["symbols"]) for v in raw_struct.values()),
        "N_atoms_max": max(len(v["symbols"]) for v in raw_struct.values()),
        "Z_bond_raw_vs_master_r": round(float(stats.pearsonr(z_raw_rec, z_ref)[0]), 6),
        "Z_bond_raw_vs_master_max_abs": round(float(np.max(np.abs(np.array(z_raw_rec) - np.array(z_ref)))), 6),
        "sigma_theta_raw_vs_master_r": round(float(stats.pearsonr(s_raw_rec, s_ref)[0]), 6),
        "sigma_theta_raw_vs_master_max_abs_deg": round(float(np.max(np.abs(np.array(s_raw_rec) - np.array(s_ref)))), 4),
        "f_bridge_raw_vs_csv_max_abs": round(float(np.max(np.abs(np.array(fb_raw_rec) - np.array(fb_ref)))), 6),
        "sigma_Z_ge3_raw_vs_csv_max_abs_deg": round(float(np.max(np.abs(np.array(sg_raw_rec) - np.array(sg_ref)))), 4),
        "R_H_raw_vs_master_r": round(float(stats.pearsonr(r_raw_rec, r_ref)[0]), 6),
        "R_H_raw_vs_master_max_abs": round(float(np.max(np.abs(np.array(r_raw_rec) - np.array(r_ref)))), 5),
        "raw_path_inorg47_lobco": {"r": raw47_lobco["lobco_r_logm"], "rho": raw47_lobco["lobco_rho"], "mre_pct": raw47_lobco["lobco_mre_pct"]},
        "raw_path_inorg46_lobco": {"r": raw46_lobco["lobco_r_logm"], "rho": raw46_lobco["lobco_rho"], "mre_pct": raw46_lobco["lobco_mre_pct"]},
        "voronoi_metallic_65snaps_raw_vs_master_r": round(float(stats.pearsonr(vor_met_raw, vor_met_ref)[0]), 6),
        "voronoi_metallic_raw_vs_m_r": round(float(stats.pearsonr(vor_met_raw, vor_met_m)[0]), 4),
        "c_cut_sweep_inorg47_from_raw_coords": ccut_sweep_47,
        "c_cut_sweep_inorg47_sigZ_from_raw_coords": ccut_sweep_47_sigZ,
        "nested_ccut_lobco_47": nested_ccut_47,
        "c_cut_sweep_inorg46_from_raw_coords": ccut_sweep_46,
        "bef2_as_covalent_oxide_47": {"lobco_r": bef2_cov_47["lobco_r_logm"], "mre_pct": bef2_cov_47["lobco_mre_pct"], "class_median_rho": bef2_cov_47["class_median_rho"]},
        "single_quench_class_median_rho_47": single_quench_cls_rho_47,
    }

    # 9. Tightly converged float64 minima verification (14/14 spanning all 6 classes, uniform raw spectra!)
    fp64_mats = fp64_data["materials"]
    fp64_psi, fp64_rh, orig_q0_psi, orig_5is_psi, orig_5is_rh, fp64_m, fp64_cls = [], [], [], [], [], [], []
    fp64_max_fmax, fp64_total_n_neg = 0.0, 0
    for r64 in fp64_mats:
        mid = r64["id"]
        evs = np.array(r64["evals_H"], dtype=float)
        fp64_total_n_neg += int(np.sum(evs < -1e-4))
        fp64_max_fmax = max(fp64_max_fmax, float(r64["fmax_final_eV_A"]))
        rh_rec = rh_from_raw_evals(evs, None)
        syms = raw_struct[mid]["symbols"]
        zm, sl_deg, _, _ = geom_from_raw_coords(syms, float(r64["cell_L"]), np.array(r64["positions_final"], dtype=float), 1.28)
        psi_rec = rh_rec * math.radians(sl_deg) / zm
        fp64_psi.append(psi_rec); fp64_rh.append(rh_rec)
        orig_q0_psi.append(float(r64["orig_fp32_q0_Psi_rad"]))
        orig_5is_psi.append(float(r64["orig_fp32_5is_Psi_rad"]))
        orig_5is_rh.append(float(r64["orig_fp32_5is_R_H"]))
        fp64_m.append(float(r64["m_exp"])); fp64_cls.append(r64["bonding_class"])
    fp64_lobco = compute_dyre_lobco(np.array(fp64_psi), np.array(fp64_m), fp64_cls, mode="geom")
    fp32_14_lobco = compute_dyre_lobco(np.array(orig_5is_psi), np.array(fp64_m), fp64_cls, mode="geom")
    require(fp64_data["dyre_6class_lobco_14_fp64"]["lobco_r_logm"] == fp64_lobco["lobco_r_logm"], "fp64 JSON r mismatch")
    require(fp64_data["dyre_6class_lobco_14_fp64"]["lobco_mre_pct"] == fp64_lobco["lobco_mre_pct"], "fp64 JSON MRE mismatch")
    require(fp64_data["dyre_6class_lobco_14_fp32"]["lobco_r_logm"] == fp32_14_lobco["lobco_r_logm"], "fp32 JSON r mismatch")
    require(fp64_data["dyre_6class_lobco_14_fp32"]["lobco_mre_pct"] == fp32_14_lobco["lobco_mre_pct"], "fp32 JSON MRE mismatch")
    strict_fp64 = {
        "n_glasses": len(fp64_mats),
        "max_fmax_eV_A": round(fp64_max_fmax, 6),
        "total_n_neg_raw_evals": fp64_total_n_neg,
        "Psi_fp64_vs_q0_r": round(float(stats.pearsonr(fp64_psi, orig_q0_psi)[0]), 5),
        "Psi_fp64_vs_q0_rho": round(float(stats.spearmanr(fp64_psi, orig_q0_psi)[0]), 5),
        "Psi_fp64_vs_q0_med_ard_pct": round(float(np.median(np.abs(np.array(fp64_psi) - np.array(orig_q0_psi)) / np.array(orig_q0_psi)) * 100.0), 2),
        "Psi_fp64_vs_5is_r": round(float(stats.pearsonr(fp64_psi, orig_5is_psi)[0]), 5),
        "Psi_fp64_vs_5is_rho": round(float(stats.spearmanr(fp64_psi, orig_5is_psi)[0]), 5),
        "Psi_fp64_vs_5is_med_ard_pct": round(float(np.median(np.abs(np.array(fp64_psi) - np.array(orig_5is_psi)) / np.array(orig_5is_psi)) * 100.0), 2),
        "R_H_fp64_vs_5is_r": round(float(stats.pearsonr(fp64_rh, orig_5is_rh)[0]), 5),
        "R_H_fp64_vs_5is_med_ard_pct": round(float(np.median(np.abs(np.array(fp64_rh) - np.array(orig_5is_rh)) / np.array(orig_5is_rh)) * 100.0), 2),
        "lobco_14_fp64": {"r": fp64_lobco["lobco_r_logm"], "rho": fp64_lobco["lobco_rho"], "mre_pct": fp64_lobco["lobco_mre_pct"]},
        "lobco_14_fp32": {"r": fp32_14_lobco["lobco_r_logm"], "rho": fp32_14_lobco["lobco_rho"], "mre_pct": fp32_14_lobco["lobco_mre_pct"]},
        "const_median_oof_mre_14_pct": const_med_oof_mre(np.array(fp64_m), fp64_cls),
    }

    # 10. Class-level sensitivity diagnostics (nested 7-cand LOBCO, uncalibrated 6! class-center perm, descriptive 6-class resampling)
    def run_class_level(recs_sub: list[dict[str, Any]]) -> dict[str, Any]:
        psi_s = np.array([x["psi_rad"] for x in recs_sub])
        m_s = np.array([x["m"] for x in recs_sub])
        cls_s = np.array([x["cls"] for x in recs_sub])
        uniq = sorted(set(cls_s))
        cands = {
            "Psi": psi_s,
            "sig/Z": np.array([x["ang_rad"] / x["Z"] for x in recs_sub]),
            "R_H*sig": np.array([x["R_H"] * x["ang_rad"] for x in recs_sub]),
            "R_H/Z": np.array([x["R_H"] / x["Z"] for x in recs_sub]),
            "R_H": np.array([x["R_H"] for x in recs_sub]),
            "K/G": np.array([x["kg"] for x in recs_sub]),
            "nu": np.array([x["nu"] for x in recs_sub]),
        }
        picks, pred_nested = {}, np.zeros_like(m_s)
        for c in uniq:
            tr = cls_s != c; te = ~tr
            best_n, best_sc, best_a = "", -9.0, 0.0
            for nm, xv in cands.items():
                p_in = np.zeros(int(np.sum(tr)))
                ctr, xtr, mtr = cls_s[tr], xv[tr], m_s[tr]
                for c2 in sorted(set(ctr)):
                    t2 = ctr != c2; e2 = ~t2
                    p_in[e2] = 16.0 + np.exp(np.mean(np.log(mtr[t2] - 16.0) - np.log(xtr[t2]))) * xtr[e2]
                sc = float(stats.pearsonr(np.log(p_in), np.log(mtr))[0])
                if sc > best_sc:
                    best_sc, best_n = sc, nm
                    best_a = float(np.exp(np.mean(np.log(mtr - 16.0) - np.log(xtr))))
            picks[c] = best_n
            pred_nested[te] = 16.0 + best_a * cands[best_n][te]
        # Uncalibrated fixed-Psi 6! = 720 class-center permutation sensitivity diagnostic
        def lr_fn(ma: np.ndarray) -> float:
            pr = np.zeros_like(ma)
            for c in uniq:
                tr = cls_s != c; te = ~tr
                pr[te] = 16.0 + np.exp(np.mean(np.log(ma[tr] - 16.0) - np.log(psi_s[tr]))) * psi_s[te]
            return float(stats.pearsonr(np.log(pr), np.log(ma))[0])
        obs_r = lr_fn(m_s)
        lm16 = np.log(m_s - 16.0)
        c_means = {c: float(np.mean(lm16[cls_s == c])) for c in uniq}
        resid = np.array([lm16[i] - c_means[cls_s[i]] for i in range(len(m_s))])
        mlist = [c_means[c] for c in uniq]
        ge_720 = 0
        for perm in itertools.permutations(range(len(uniq))):
            mp = np.array([16.0 + math.exp(mlist[perm[uniq.index(cls_s[i])]] + resid[i]) for i in range(len(m_s))])
            if lr_fn(mp) >= obs_r - 1e-12:
                ge_720 += 1
        # Uncalibrated descriptive 6-class cluster resampling (B=5000, seed=123): held-out, in-sample, incremental over sig/Z, and vs matched 1-param baselines
        sz_s = np.array([x["ang_rad"] / x["Z"] for x in recs_sub])
        kg_s = np.array([x["kg"] for x in recs_sub])
        nu_s = np.array([x["nu"] for x in recs_sub])
        rh_s = np.array([x["rho"] for x in recs_sub])
        rng_c = np.random.default_rng(123)
        idx_map = {c: np.where(cls_s == c)[0] for c in uniq}
        br_in, br_ho, b_dr, b_dmre, b_dkg, b_dnu, b_drho = [], [], [], [], [], [], []
        for _ in range(5000):
            ch = rng_c.choice(uniq, size=len(uniq), replace=True)
            uch = sorted(set(ch))
            if len(uch) < 2:
                continue
            ii = np.concatenate([idx_map[c] for c in ch])
            Ab = np.exp(np.mean(np.log(m_s[ii] - 16.0) - np.log(psi_s[ii])))
            br_in.append(float(stats.pearsonr(np.log(16.0 + Ab * psi_s[ii]), np.log(m_s[ii]))[0]))
            ch_cls = np.concatenate([np.full(len(idx_map[c]), c) for c in ch])
            pr_ho = np.zeros(len(ii)); pr_sz = np.zeros(len(ii))
            pr_kg = np.zeros(len(ii)); pr_nu = np.zeros(len(ii)); pr_rh = np.zeros(len(ii))
            for c in uch:
                tr = ch_cls != c; te = ~tr
                lm_tr = np.log(m_s[ii][tr] - 16.0)
                pr_ho[te] = 16.0 + np.exp(np.mean(lm_tr - np.log(psi_s[ii][tr]))) * psi_s[ii][te]
                pr_sz[te] = 16.0 + np.exp(np.mean(lm_tr - np.log(sz_s[ii][tr]))) * sz_s[ii][te]
                pr_kg[te] = 16.0 + np.exp(np.mean(lm_tr - np.log(kg_s[ii][tr]))) * kg_s[ii][te]
                pr_nu[te] = 16.0 + np.exp(np.mean(lm_tr - np.log(nu_s[ii][tr]))) * nu_s[ii][te]
                pr_rh[te] = 16.0 + np.exp(np.mean(lm_tr - np.log(rh_s[ii][tr]))) * rh_s[ii][te]
            lm_ii = np.log(m_s[ii])
            r_p = float(stats.pearsonr(np.log(pr_ho), lm_ii)[0])
            r_g = float(stats.pearsonr(np.log(pr_sz), lm_ii)[0])
            mre_p = float(np.median(np.abs(pr_ho - m_s[ii]) / m_s[ii]) * 100.0)
            mre_g = float(np.median(np.abs(pr_sz - m_s[ii]) / m_s[ii]) * 100.0)
            br_ho.append(r_p)
            b_dr.append(r_p - r_g)
            b_dmre.append(mre_g - mre_p)
            b_dkg.append(r_p - float(stats.pearsonr(np.log(pr_kg), lm_ii)[0]))
            b_dnu.append(r_p - float(stats.pearsonr(np.log(pr_nu), lm_ii)[0]))
            b_drho.append(r_p - float(stats.pearsonr(np.log(pr_rh), lm_ii)[0]))
        # Class-constant null (replace each material's Psi by its bonding-class median Psi)
        c_med_map = {c: float(np.median(psi_s[cls_s == c])) for c in uniq}
        psi_cc = np.array([c_med_map[c] for c in cls_s])
        cc_lob = compute_dyre_lobco(psi_cc, m_s, list(cls_s), mode="geom")
        # Weber et al. (2018) PCM alternative-label sensitivity (Ge15Te85 -> 50, GeTe -> 76)
        m_web = np.array([50.0 if x["id"] == "Ge15Te85" else (76.0 if x["id"] == "GeTe" else x["m"]) for x in recs_sub])
        web_lob = compute_dyre_lobco(psi_s, m_web, list(cls_s), mode="geom")
        # Wang, Angell & Richert (2006) Table I row 44 alternative B2O3 fragility sensitivity (B2O3: 32 -> 36)
        m_b2o3 = np.array([36.0 if x["id"] == "B2O3" else x["m"] for x in recs_sub])
        b2o3_lob = compute_dyre_lobco(psi_s, m_b2o3, list(cls_s), mode="geom")
        # Open-access locator-traced subset (n=11 spanning all 6 classes; n=10 excl 1D Se across 5 classes)
        traced_ids = {"SiO2", "GeO2", "B2O3", "CKN", "Se", "Na2Si2O5", "CaMgSi2O6", "PbSiO3", "Mg65Cu25Y10", "Ge2Sb2Te5", "GeTe"}
        tr_sub = [x for x in recs_sub if x["id"] in traced_ids]
        tr_psi = compute_dyre_lobco(np.array([x["psi_rad"] for x in tr_sub]), np.array([x["m"] for x in tr_sub]), [x["cls"] for x in tr_sub], mode="geom")
        tr_sz = compute_dyre_lobco(np.array([x["ang_rad"] / x["Z"] for x in tr_sub]), np.array([x["m"] for x in tr_sub]), [x["cls"] for x in tr_sub], mode="geom")
        tr_m = np.array([x["m"] for x in tr_sub]); tr_c = np.array([x["cls"] for x in tr_sub])
        tr_cm_pr = np.zeros(len(tr_sub))
        for _c in set(tr_c):
            tr_cm_pr[tr_c == _c] = float(np.median(tr_m[tr_c != _c]))
        tr_cm_mre = round(float(np.median(np.abs(tr_cm_pr - tr_m) / tr_m) * 100.0), 1)
        # Constant-median OOF mean relative error (MeanRE) alongside MRE
        cm_pr_all = np.zeros(len(m_s))
        for _c in uniq:
            cm_pr_all[cls_s == _c] = float(np.median(m_s[cls_s != _c]))
        const_meanre = round(float(np.mean(np.abs(cm_pr_all - m_s) / m_s) * 100.0), 1)
        # Source-traced alternative-label sensitivity (OA-25: 25 rows spanning 6 classes, 1 row each in chalcogenide/ionic; OA-24 excl 1D Se: 5 classes)
        # Reports BOTH matched original-label and substituted alternative-label metrics side-by-side!
        oa_alt_m = {
            "SiO2": 20.0, "GeO2": 20.0, "B2O3": 32.0,
            "CKN": 93.0, "Se": 87.0,
            "NaAlSi3O8": 24.4, "Na2Si3O7": 26.7, "K2Si2O5": 30.3, "Li2Si2O5": 34.7, "Na2Si2O5": 45.0,
            "Na2SiO3": 40.3, "PbSiO3": 51.8, "CaMgSi2O6": 59.1, "CaAl2Si2O8": 60.0, "Na2B4O7": 82.1, "Li2B4O7": 88.2,
            "Mg65Cu25Y10": 45.0, "Au49BMG": 46.0, "Vit1": 46.0, "Pd40Ni40P20": 50.0, "Pd40Cu30Ni10P20": 60.0, "Pt57.5BMG": 62.0,
            "Ge2Sb2Te5": 90.0, "Ge15Te85": 50.0, "GeTe": 76.0,
        }
        oa_sub = [x for x in recs_sub if x["id"] in oa_alt_m]
        oa_psi = np.array([x["psi_rad"] for x in oa_sub])
        oa_sz = np.array([x["ang_rad"] / x["Z"] for x in oa_sub])
        oa_m_orig = np.array([x["m"] for x in oa_sub])
        oa_m_alt = np.array([oa_alt_m[x["id"]] for x in oa_sub])
        oa_c = [x["cls"] for x in oa_sub]
        oa_ca = np.array(oa_c)
        def _oa_block(m_vec: np.ndarray) -> dict[str, Any]:
            lp = compute_dyre_lobco(oa_psi, m_vec, oa_c, mode="geom")
            ls = compute_dyre_lobco(oa_sz, m_vec, oa_c, mode="geom")
            cm_p = np.zeros(len(m_vec))
            for _c in set(oa_c):
                cm_p[oa_ca == _c] = float(np.median(m_vec[oa_ca != _c]))
            return {
                "Psi": {"r": lp["lobco_r_logm"], "mre_pct": lp["lobco_mre_pct"], "meanre_pct": lp["lobco_meanre_pct"], "class_median_rho": lp["class_median_rho"]},
                "sigZ": {"r": ls["lobco_r_logm"], "mre_pct": ls["lobco_mre_pct"], "meanre_pct": ls["lobco_meanre_pct"]},
                "const_median_oof_mre_pct": round(float(np.median(np.abs(cm_p - m_vec) / m_vec) * 100.0), 1),
                "const_median_oof_meanre_pct": round(float(np.mean(np.abs(cm_p - m_vec) / m_vec) * 100.0), 1),
                "within_class_r": exact_anova_slope_decomp(oa_psi, m_vec, oa_c)["within_class_r"],
            }
        oa_orig_blk = _oa_block(oa_m_orig)
        oa_alt_blk = _oa_block(oa_m_alt)
        return {
            "note": "uncalibrated descriptive class-level diagnostics (K_cls=6 classes; not calibrated 95% CI or exchangeable class null)",
            "const_median_oof_meanre_pct": const_meanre,
            "class_constant_null_lobco": {"r": cc_lob["lobco_r_logm"], "rho": cc_lob["lobco_rho"], "mre_pct": cc_lob["lobco_mre_pct"], "meanre_pct": cc_lob["lobco_meanre_pct"]},
            "source_traced_alt_label_sensitivity": {
                "n": len(oa_sub),
                "matched_original_labels": oa_orig_blk,
                "substituted_alt_labels": oa_alt_blk,
            },
            "traced_locator_subset": {
                "n": len(tr_sub),
                "Psi": {"r": tr_psi["lobco_r_logm"], "rho": tr_psi["lobco_rho"], "mre_pct": tr_psi["lobco_mre_pct"], "meanre_pct": tr_psi["lobco_meanre_pct"], "class_median_rho": tr_psi["class_median_rho"]},
                "sigZ": {"r": tr_sz["lobco_r_logm"], "rho": tr_sz["lobco_rho"], "mre_pct": tr_sz["lobco_mre_pct"], "class_median_rho": tr_sz["class_median_rho"]},
                "const_median_oof_mre_pct": tr_cm_mre,
            },
            "weber2018_pcm_label_sensitivity": {
                "r": web_lob["lobco_r_logm"], "rho": web_lob["lobco_rho"], "mre_pct": web_lob["lobco_mre_pct"],
                "pcm_bias_pct": web_lob["per_class"]["phase_change"]["bias_pct"],
            },
            "war06_b2o3_label_sensitivity": {
                "r": b2o3_lob["lobco_r_logm"], "rho": b2o3_lob["lobco_rho"], "mre_pct": b2o3_lob["lobco_mre_pct"],
                "class_median_rho": b2o3_lob["class_median_rho"],
                "cov_oxide_bias_pct": b2o3_lob["per_class"]["covalent_oxide"]["bias_pct"],
            },
            "nested_picks_Psi_count": sum(1 for v in picks.values() if v == "Psi"),
            "nested_lobco_r": round(float(stats.pearsonr(np.log(pred_nested), np.log(m_s))[0]), 4),
            "perm_720_uncalibrated_diag_exceedances": ge_720,
            "perm_720_uncalibrated_diag_frac": round(ge_720 / 720.0, 4),
            "cluster_resamp_6cls_heldout_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(br_ho, [2.5, 97.5])],
            "cluster_resamp_6cls_insample_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(br_in, [2.5, 97.5])],
            "delta_r_Psi_minus_sigZ_6cls_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(b_dr, [2.5, 97.5])],
            "delta_mre_gain_Psi_vs_sigZ_6cls_p2p5_p97p5": [round(float(x), 1) for x in np.percentile(b_dmre, [2.5, 97.5])],
            "delta_r_Psi_minus_KG_6cls_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(b_dkg, [2.5, 97.5])],
            "delta_r_Psi_minus_nu_6cls_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(b_dnu, [2.5, 97.5])],
            "delta_r_Psi_minus_rho_6cls_p2p5_p97p5": [round(float(x), 3) for x in np.percentile(b_drho, [2.5, 97.5])],
        }

    class_inf = {"inorg47": run_class_level(rec47), "inorg46": run_class_level(rec46)}

    summary = {
        "quench_audit": {
            "total_inorg_snaps": n_snaps_tot,
            "snaps_with_evals_lt_neg1e4": n_snaps_neg,
            "zero_neg_threshold_materials": len(zero_min_rows),
            "max_fmax_in_zero_neg_snaps": round(max_fmax_zero_neg, 4),
            "max_psi_median_vs_prod_pct": round(max_psi_med_vs_prod_pct, 2),
        },
        "strict_minima_fp64_14": strict_fp64,
        "class_level_diagnostics": class_inf,
        "raw_235_structure_regeneration": raw_regeneration,
        "primary_inorg47_geom": inorg47_geom,
        "primary_inorg47_ols": inorg47_ols,
        "primary_inorg47_power": inorg47_pow,
        "posthoc_inorg46_geom": inorg46_geom,
        "posthoc_inorg46_ols": inorg46_ols,
        "posthoc_inorg46_power": inorg46_pow,
        "fixed_count_truncation_sensitivity": {
            "inorg47_ckn298_se353_geom": inorg47_trunc,
            "inorg46_ckn298_geom": inorg46_trunc,
        },
        "primary_inorg45_geom": inorg45_geom,
        "slope_decomp_inorg47": decomp47,
        "slope_decomp_inorg46": decomp46,
        "zero_neg_threshold_n15": zero_neg_sub,
        "low_fmax_005_n10": fmax05_sub,
        "bootstrap_inorg46_row_diag": boot46,
        "ablations_inorg46_power": abl46,
        "baselines": baselines,
        "permutations_inorg46": perms46,
        "permutations_full52": perms52,
        "molecular_cutoff_sensitivity": mol_sens,
        "pooled_7class_n52_geom": full52_geom,
        "pooled_7class_n52_ols": full52_ols,
        "voronoi_and_external38": voronoi,
        "gruneisen_affine": gruneisen,
        "cross_architecture": cross_arch,
        "classical_14": classical,
        "phase2_dynamics": phase2_summary,
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_tests(store: DataStore) -> None:
    res = main_replay(store, run_perms=True)
    checks = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise RuntimeError(f"FAILED CHECK: {msg}")
        checks += 1

    # Quench audit (direct from raw evals_H < -1e-4) + per-quench median aggregation check
    chk(res["quench_audit"]["total_inorg_snaps"] == 235, "total snaps 235")
    chk(res["quench_audit"]["snaps_with_evals_lt_neg1e4"] == 214, "raw snaps < -1e-4 == 214")
    chk(res["quench_audit"]["zero_neg_threshold_materials"] == 15, "zero_neg mats 15")
    chk(abs(res["quench_audit"]["max_fmax_in_zero_neg_snaps"] - 0.6693) < 0.001, "max fmax 0.6693")
    chk(res["quench_audit"]["max_psi_median_vs_prod_pct"] <= 3.0, "max |median(Psi_q) - prod(medians)| <= 3.0%")

    # Tightly converged float64 minima (14/14 spanning all 6 classes, uniform raw spectra)
    s64 = res["strict_minima_fp64_14"]
    chk(s64["n_glasses"] == 14 and s64["max_fmax_eV_A"] <= 1e-4 and s64["total_n_neg_raw_evals"] == 0, "14/14 fp64 minima")
    chk(abs(s64["Psi_fp64_vs_q0_r"] - 0.99255) < 0.001 and abs(s64["Psi_fp64_vs_q0_rho"] - 0.9956) < 0.001, "fp64 vs q0 Psi parity")
    chk(abs(s64["Psi_fp64_vs_5is_r"] - 0.99296) < 0.001 and abs(s64["R_H_fp64_vs_5is_r"] - 0.99384) < 0.001, "fp64 vs 5is parity")
    chk(abs(s64["lobco_14_fp64"]["r"] - 0.7062) < 0.001 and abs(s64["lobco_14_fp64"]["rho"] - 0.8867) < 0.001 and s64["lobco_14_fp64"]["mre_pct"] == 30.7, "fp64 14-glass LOBCO r/rho/MRE")
    chk(abs(s64["lobco_14_fp32"]["r"] - 0.6917) < 0.001 and abs(s64["lobco_14_fp32"]["rho"] - 0.8163) < 0.001 and s64["lobco_14_fp32"]["mre_pct"] == 29.6 and s64["const_median_oof_mre_14_pct"] == 49.5, "fp32 14-glass LOBCO & const OOF")

    # Uncalibrated descriptive class-level diagnostics (nested 7-cand LOBCO, 6! class-center perm, 6-class cluster resampling)
    ci47 = res["class_level_diagnostics"]["inorg47"]
    ci46 = res["class_level_diagnostics"]["inorg46"]
    chk(ci47["class_constant_null_lobco"]["r"] == 0.7281 and ci47["class_constant_null_lobco"]["mre_pct"] == 16.3, "class-constant null 47")
    chk(ci46["class_constant_null_lobco"]["r"] == 0.7819 and ci46["class_constant_null_lobco"]["mre_pct"] == 17.5, "class-constant null 46")
    chk(ci47["weber2018_pcm_label_sensitivity"]["r"] == 0.5699 and ci47["weber2018_pcm_label_sensitivity"]["pcm_bias_pct"] == -18.2, "Weber2018 PCM label sens 47")
    chk(ci46["weber2018_pcm_label_sensitivity"]["r"] == 0.7145 and ci46["weber2018_pcm_label_sensitivity"]["pcm_bias_pct"] == -21.6, "Weber2018 PCM label sens 46")
    chk(ci47["war06_b2o3_label_sensitivity"]["r"] == 0.5951 and ci47["war06_b2o3_label_sensitivity"]["class_median_rho"] == 1.0 and ci47["war06_b2o3_label_sensitivity"]["cov_oxide_bias_pct"] == 57.1, "WAR06 B2O3=36 label sens 47")
    chk(ci46["war06_b2o3_label_sensitivity"]["r"] == 0.7338 and ci46["war06_b2o3_label_sensitivity"]["class_median_rho"] == 1.0 and ci46["war06_b2o3_label_sensitivity"]["cov_oxide_bias_pct"] == 53.0, "WAR06 B2O3=36 label sens 46")
    chk(res["primary_inorg47_geom"]["lobco_meanre_pct"] == 24.7 and ci47["const_median_oof_meanre_pct"] == 40.6, "all-47 MeanRE Psi=24.7% & const=40.6%")
    chk(ci47["traced_locator_subset"]["n"] == 11 and abs(ci47["traced_locator_subset"]["Psi"]["r"] - 0.2767) < 0.002 and ci47["traced_locator_subset"]["Psi"]["mre_pct"] == 39.6 and ci47["traced_locator_subset"]["const_median_oof_mre_pct"] == 47.8, "traced-locator subset n=11")
    chk(ci46["traced_locator_subset"]["n"] == 10 and abs(ci46["traced_locator_subset"]["Psi"]["r"] - 0.6283) < 0.002 and ci46["traced_locator_subset"]["Psi"]["mre_pct"] == 30.7 and ci46["traced_locator_subset"]["sigZ"]["mre_pct"] == 30.3 and ci46["traced_locator_subset"]["const_median_oof_mre_pct"] == 50.8, "traced-locator subset n=10 excl Se")
    oa25 = ci47["source_traced_alt_label_sensitivity"]; oa24 = ci46["source_traced_alt_label_sensitivity"]
    chk(oa25["n"] == 25 and abs(oa25["matched_original_labels"]["Psi"]["r"] - 0.3687) < 0.002 and oa25["matched_original_labels"]["Psi"]["mre_pct"] == 24.3 and oa25["matched_original_labels"]["const_median_oof_mre_pct"] == 23.3, "OA-25 matched original-label baseline")
    chk(abs(oa25["matched_original_labels"]["within_class_r"] - (-0.5337)) < 0.002 and abs(oa24["matched_original_labels"]["within_class_r"] - (-0.5337)) < 0.002, "OA-25/OA-24 matched original-label within_class_r=-0.5337")
    chk(abs(oa25["substituted_alt_labels"]["Psi"]["r"] - 0.2227) < 0.002 and oa25["substituted_alt_labels"]["Psi"]["mre_pct"] == 30.6 and oa25["substituted_alt_labels"]["const_median_oof_mre_pct"] == 39.1 and abs(oa25["substituted_alt_labels"]["within_class_r"] - (-0.4008)) < 0.002, "OA-25 substituted alt-label sensitivity")
    chk(oa24["n"] == 24 and abs(oa24["matched_original_labels"]["Psi"]["r"] - 0.6628) < 0.002 and oa24["matched_original_labels"]["Psi"]["mre_pct"] == 18.2 and oa24["matched_original_labels"]["const_median_oof_mre_pct"] == 17.5, "OA-24 matched original-label baseline")
    chk(abs(oa24["substituted_alt_labels"]["Psi"]["r"] - 0.4825) < 0.002 and oa24["substituted_alt_labels"]["Psi"]["mre_pct"] == 31.1 and oa24["substituted_alt_labels"]["Psi"]["meanre_pct"] == 33.6 and oa24["substituted_alt_labels"]["const_median_oof_mre_pct"] == 31.6 and oa24["substituted_alt_labels"]["const_median_oof_meanre_pct"] == 42.5, "OA-24 substituted alt-label sensitivity")
    chk(abs(res["voronoi_and_external38"]["metallic_n13_p_bonf6"] - 0.00348) < 0.0002, "metallic Voronoi Bonferroni-6 adjusted p=0.0035")
    chk(ci47["nested_picks_Psi_count"] == 6 and abs(ci47["nested_lobco_r"] - 0.6069) < 0.001, "nested LOBCO 47 raw")
    chk(ci46["nested_picks_Psi_count"] == 6 and abs(ci46["nested_lobco_r"] - 0.7470) < 0.001, "nested LOBCO 46 raw")
    chk(ci47["perm_720_uncalibrated_diag_exceedances"] == 3 and ci46["perm_720_uncalibrated_diag_exceedances"] == 4, "6! uncalibrated diag")
    chk(ci47["cluster_resamp_6cls_heldout_p2p5_p97p5"] == [0.105, 0.775] and ci46["cluster_resamp_6cls_heldout_p2p5_p97p5"] == [0.366, 0.794], "6-class held-out resampling")
    chk(ci47["cluster_resamp_6cls_insample_p2p5_p97p5"] == [0.140, 0.844] and ci46["cluster_resamp_6cls_insample_p2p5_p97p5"] == [0.517, 0.865], "6-class in-sample resampling")
    chk(ci47["delta_r_Psi_minus_sigZ_6cls_p2p5_p97p5"] == [-0.119, 0.699] and ci46["delta_r_Psi_minus_sigZ_6cls_p2p5_p97p5"] == [-0.076, 0.801], "6-class delta_r crosses zero")
    chk(ci47["delta_mre_gain_Psi_vs_sigZ_6cls_p2p5_p97p5"] == [-10.1, 12.3] and ci46["delta_mre_gain_Psi_vs_sigZ_6cls_p2p5_p97p5"] == [-7.0, 13.6], "6-class delta_MRE crosses zero")

    # Primary UNIFORM RAW all-47 + post-hoc 46 + secondary fixed-count truncation sensitivity + ANOVA slope decompositions
    chk(abs(res["primary_inorg47_geom"]["lobco_r_logm"] - 0.6069) < 0.001 and res["primary_inorg47_geom"]["lobco_mre_pct"] == 17.4, "inorg47 raw geom r/MRE")
    chk(res["primary_inorg47_geom"]["per_class"]["covalent_oxide"]["bias_pct"] == 57.1 and res["primary_inorg47_geom"]["per_class"]["phase_change"]["bias_pct"] == -30.4, "inorg47 endpoint biases")
    chk(res["primary_inorg47_geom"]["class_median_rho"] == 1.0, "inorg47 6-class med rho=1.0")
    chk(abs(res["primary_inorg47_ols"]["lobco_r_logm"] - 0.5922) < 0.001, "inorg47 ols r")
    chk(res["primary_inorg47_ols"]["lobco_mre_pct"] == 23.7, "inorg47 ols mre")
    chk(abs(res["primary_inorg47_power"]["lobco_r_logm"] - 0.4920) < 0.001, "inorg47 power r")
    chk(abs(res["posthoc_inorg46_geom"]["lobco_r_logm"] - 0.7470) < 0.001 and res["posthoc_inorg46_geom"]["lobco_mre_pct"] == 17.5, "inorg46 raw geom r/MRE")
    chk(abs(res["posthoc_inorg46_geom"]["lobco_rho"] - 0.7474) < 0.001, "inorg46 raw geom rho")
    chk(res["posthoc_inorg46_geom"]["class_median_rho"] == 1.0, "inorg46 6-class med rho=1.0")
    chk(abs(res["posthoc_inorg46_ols"]["lobco_r_logm"] - 0.7301) < 0.001, "inorg46 ols r")
    chk(abs(res["fixed_count_truncation_sensitivity"]["inorg47_ckn298_se353_geom"]["lobco_r_logm"] - 0.6353) < 0.001, "trunc sens 47")
    chk(abs(res["fixed_count_truncation_sensitivity"]["inorg46_ckn298_geom"]["lobco_r_logm"] - 0.7666) < 0.001, "trunc sens 46")
    chk(abs(res["slope_decomp_inorg46"]["between_class_beta_weighted"] - 1.51914) < 0.0005, "inorg46 weighted between beta")
    chk(abs(res["slope_decomp_inorg46"]["within_class_beta"] - 0.3334) < 0.001 and abs(res["slope_decomp_inorg46"]["within_class_r"] - 0.2357) < 0.001, "inorg46 within beta & r")
    chk(abs(res["slope_decomp_inorg47"]["between_class_beta_weighted"] - 1.3617) < 0.0005 and abs(res["slope_decomp_inorg47"]["within_class_r"] - 0.0101) < 0.001, "inorg47 weighted between beta & within r")
    chk(res["slope_decomp_inorg46"]["insample_class_mean_r_logm"] == 0.8198, "inorg46 class mean r")
    chk(res["slope_decomp_inorg47"]["insample_class_mean_r_logm"] == 0.7760, "inorg47 class mean r")

    # Table 1 per-class medians & biases (GEOM, OLS, Power, within-class rho) — UNIFORM RAW n=46
    g_cls = res["posthoc_inorg46_geom"]["per_class"]
    o_cls = res["posthoc_inorg46_ols"]["per_class"]
    p_cls = res["posthoc_inorg46_power"]["per_class"]
    expected_t1 = {
        "covalent_oxide": (20.0, 30.6, 53.0, 32.3, 61.4, 30.6, -0.447),
        "ionic_halide":   (30.0, 34.2, 14.0, 37.6, 25.3, 33.0,  1.000),
        "chalcogenide":   (35.0, 39.1, 11.6, 43.3, 23.7, 38.5,  0.205),
        "metallic":       (52.0, 48.7, -6.4, 56.9,  9.4, 49.3,  0.124),
        "modified_oxide": (54.5, 49.5, -9.2, 59.3,  8.7, 50.7,  0.229),
        "phase_change":   (97.5, 65.1, -33.2, 70.7, -27.5, 64.0, -0.800),
    }
    for k, (em, gm, gb, om, ob, pm, wr) in expected_t1.items():
        chk(g_cls[k]["exp_med"] == em and g_cls[k]["pred_med"] == gm and g_cls[k]["bias_pct"] == gb, f"T1 geom {k}")
        chk(o_cls[k]["pred_med"] == om and o_cls[k]["bias_pct"] == ob, f"T1 ols {k}")
        chk(p_cls[k]["pred_med"] == pm and p_cls[k]["within_rho"] == wr, f"T1 pow/rho {k}")

    chk(abs(res["zero_neg_threshold_n15"]["lobco_r_logm"] - 0.7617) < 0.002 and abs(res["zero_neg_threshold_n15"]["lobco_rho"] - 0.6542) < 0.002 and res["zero_neg_threshold_n15"]["lobco_mre_pct"] == 13.5 and res["zero_neg_threshold_n15"]["class_median_rho"] == 0.7, "n=15 zero_neg r/rho/MRE")
    chk(abs(res["low_fmax_005_n10"]["lobco_r_logm"] - 0.8111) < 0.002 and abs(res["low_fmax_005_n10"]["lobco_rho"] - 0.4802) < 0.002 and abs(res["low_fmax_005_n10"]["glob_rho"] - 0.5046) < 0.002 and res["low_fmax_005_n10"]["class_median_rho"] == 0.8, "n=10 fmax<=0.05")
    chk(abs(res["primary_inorg45_geom"]["class_median_rho"] - 0.9429) < 0.001, "n=45 class med rho")
    chk(abs(res["pooled_7class_n52_geom"]["class_median_rho"] - 0.9643) < 0.001, "n=52 class med rho")
    chk(res["bootstrap_inorg46_row_diag"]["beta_ci95"] == [0.727, 1.842], "boot beta ci")

    # Ablations (r + MRE + metallic medians + geometric factor ablations + constant-median OOF MRE) & baselines
    chk(abs(res["ablations_inorg46_power"]["drop_R_H"]["r"] - 0.5943) < 0.002 and res["ablations_inorg46_power"]["drop_R_H"]["mre_pct"] == 22.6 and res["ablations_inorg46_power"]["drop_R_H"]["metallic_med"] == 37.6, "ablation drop R_H")
    chk(abs(res["ablations_inorg46_power"]["drop_1_over_Z"]["r"] - 0.3600) < 0.002 and res["ablations_inorg46_power"]["drop_1_over_Z"]["mre_pct"] == 30.9 and res["ablations_inorg46_power"]["drop_1_over_Z"]["metallic_med"] == 86.3, "ablation drop 1/Z")
    chk(abs(res["ablations_inorg46_power"]["drop_sigma_theta"]["r"] - 0.0277) < 0.002, "ablation drop sig")
    chk(abs(res["ablations_inorg46_power"]["geom_sig_over_Z_47"]["r"] - 0.4950) < 0.002 and res["ablations_inorg46_power"]["geom_sig_over_Z_47"]["mre_pct"] == 18.8, "geom sig/Z 47")
    chk(abs(res["ablations_inorg46_power"]["geom_sig_over_Z_46"]["r"] - 0.6328) < 0.002 and res["ablations_inorg46_power"]["geom_sig_over_Z_46"]["mre_pct"] == 19.3, "geom sig/Z 46")
    chk(res["ablations_inorg46_power"]["const_median_oof_mre_47_pct"] == 25.0 and res["ablations_inorg46_power"]["const_median_oof_mre_46_pct"] == 28.0, "const-median OOF MRE 47/46")
    chk(abs(res["baselines"]["inorg47_KG"]["raw_r"] - 0.2447) < 0.001 and abs(res["baselines"]["inorg47_KG"]["lobco_lin_r"] - 0.0391) < 0.001 and abs(res["baselines"]["inorg47_KG"]["lobco_loglog_r"] - 0.1351) < 0.001 and res["baselines"]["inorg47_KG"]["lobco_lin_mre_pct"] == 53.0 and res["baselines"]["inorg47_KG"]["lobco_loglog_mre_pct"] == 46.1, "KG baseline r/MRE")
    chk(abs(res["baselines"]["inorg47_nu"]["raw_r"] - 0.3860) < 0.001 and abs(res["baselines"]["inorg47_nu"]["lobco_lin_r"] - 0.0839) < 0.001 and abs(res["baselines"]["inorg47_nu"]["lobco_loglog_r"] - 0.2386) < 0.001 and res["baselines"]["inorg47_nu"]["lobco_lin_mre_pct"] == 45.8 and res["baselines"]["inorg47_nu"]["lobco_loglog_mre_pct"] == 40.7, "nu baseline r/MRE")
    chk(abs(res["baselines"]["inorg47_rho"]["lobco_lin_r"] - 0.0209) < 0.001 and abs(res["baselines"]["inorg47_rho"]["lobco_loglog_r"] - 0.0566) < 0.001 and res["baselines"]["inorg47_rho"]["lobco_lin_mre_pct"] == 51.8 and res["baselines"]["inorg47_rho"]["lobco_loglog_mre_pct"] == 44.4, "rho47 baseline r/MRE")
    chk(abs(res["baselines"]["full52_rho"]["lobco_lin_r"] - (-0.3763)) < 0.001 and abs(res["baselines"]["full52_rho"]["lobco_loglog_r"] - (-0.6509)) < 0.001, "rho52 baseline")
    chk(abs(res["baselines"]["inorg47_matched_1param_KG"]["lobco_r_logm"] - 0.2364) < 0.001 and res["baselines"]["inorg47_matched_1param_KG"]["lobco_mre_pct"] == 38.3, "matched 1-param KG 47")
    chk(abs(res["baselines"]["inorg47_matched_1param_nu"]["lobco_r_logm"] - 0.2442) < 0.001 and res["baselines"]["inorg47_matched_1param_nu"]["lobco_mre_pct"] == 32.9, "matched 1-param nu 47")
    chk(abs(res["baselines"]["inorg47_matched_1param_rho"]["lobco_r_logm"] - 0.2083) < 0.001 and res["baselines"]["inorg47_matched_1param_rho"]["lobco_mre_pct"] == 45.0, "matched 1-param rho 47")
    chk(ci47["delta_r_Psi_minus_KG_6cls_p2p5_p97p5"] == [-0.349, 1.083] and ci46["delta_r_Psi_minus_KG_6cls_p2p5_p97p5"] == [-0.131, 1.239], "6-class delta_r Psi vs KG")
    chk(ci47["delta_r_Psi_minus_nu_6cls_p2p5_p97p5"] == [-0.229, 1.196] and ci46["delta_r_Psi_minus_nu_6cls_p2p5_p97p5"] == [0.089, 1.381], "6-class delta_r Psi vs nu")
    chk(ci47["delta_r_Psi_minus_rho_6cls_p2p5_p97p5"] == [-0.242, 1.014] and ci46["delta_r_Psi_minus_rho_6cls_p2p5_p97p5"] == [-0.016, 1.136], "6-class delta_r Psi vs rho")

    # Exact seed=42 permutations
    chk(res["permutations_inorg46"]["pooled_exceedances"] == 0 and res["permutations_inorg46"]["within_class_exceedances"] == 1337, "perm46")
    chk(res["permutations_full52"]["pooled_exceedances"] == 0 and res["permutations_full52"]["within_class_exceedances"] == 992, "perm52")

    # Molecular sensitivity & glycerol
    ms = res["molecular_cutoff_sensitivity"]
    chk(ms["pred_135rNN_geom_med"] == 84.3 and ms["pred_135rNN_ols_med"] == 97.0 and ms["pred_135rNN_pow_med"] == 89.3, "mol 1.35rNN")
    chk(ms["pred_Z12_geom_med"] == 46.0 and ms["pred_Z12_ols_med"] == 51.5 and ms["pred_Z12_pow_med"] == 46.1, "mol Z=12")
    chk(ms["glycerol_medians_untrim_trim5"] == [3.07, 1.98] and ms["m_toluidine_gamma"] == -2.0, "mol gly & mtol")
    chk(abs(res["pooled_7class_n52_geom"]["lobco_r_logm"] - 0.7813) < 0.001 and abs(res["pooled_7class_n52_ols"]["A_full"] - 1777.4) < 0.5, "full52")

    # Voronoi, Phi_frag, RECOMPUTED external 38 oxides, Gruneisen
    v = res["voronoi_and_external38"]
    chk(abs(v["metallic_n13_r"] - (-0.8211)) < 0.001 and abs(v["nonmetallic_n33_r"] - (-0.5542)) < 0.001, "vor met/nonmet")
    chk(abs(v["all47_r"] - (-0.4121)) < 0.002 and abs(v["all47_rho"] - (-0.4408)) < 0.002, "vor all47")
    chk(v["phi_frag_metallic_rho"] == 0.715 and v["phi_frag_modox_rho"] == 0.704, "phi_frag")
    chk(abs(v["external_38_oxides_cv_vor_r_recomputed"] - 0.987114) < 1e-5 and abs(v["external_38_oxides_cv_vor_rho_recomputed"] - 0.959952) < 1e-5, "zen38 vor recomputed")
    chk(abs(v["external_38_oxides_angle_std_r"] - 0.9938) < 0.001, "zen38 angle")
    chk(abs(res["gruneisen_affine"]["nonmetallic_n34_rho"] - 0.5172) < 0.001 and abs(res["gruneisen_affine"]["nonmetallic_n32_rho"] - 0.7334) < 0.001 and abs(res["gruneisen_affine"]["metallic_n13_rho"] - 0.3407) < 0.002, "affine gruneisen")

    # Table 2 Cross-architecture (EVERY tabled metric asserted!)
    ca = res["cross_architecture"]
    chk(ca["mattersim_n"] == 13 and abs(ca["mattersim_R_H_r"] - 0.9909) < 0.001 and abs(ca["mattersim_R_H_rho"] - 0.9670) < 0.001 and abs(ca["mattersim_R_H_med_ard_pct"] - 2.91) < 0.05, "ms R_H")
    chk(abs(ca["mattersim_Z_bond_r"] - 0.9987) < 0.001 and abs(ca["mattersim_G_aff_med_ard_pct"] - 10.3) < 0.2 and abs(ca["mattersim_G_aff_max_ard_pct"] - 81.0) < 0.2, "ms Z & G_aff")
    chk(abs(ca["mattersim_LamD05_r"] - 0.9827) < 0.001 and abs(ca["mattersim_LamD05_rho"] - 0.9945) < 0.001 and abs(ca["mattersim_eta_curl_med"] - 0.00008) < 0.00002, "ms LamD & curl")
    chk(ca["chgnet_n"] == 13 and abs(ca["chgnet_Psi_r"] - 0.9760) < 0.001 and abs(ca["chgnet_Psi_rho"] - 0.9725) < 0.001 and abs(ca["chgnet_Psi_med_ard_pct"] - 7.52) < 0.05, "chgnet Psi")
    chk(abs(ca["chgnet_R_H_r"] - 0.8788) < 0.001 and abs(ca["chgnet_R_H_med_ard_pct"] - 4.54) < 0.02 and abs(ca["chgnet_eta_curl_med"] - 0.010806) < 0.0001 and ca["chgnet_eta_curl_range"] == [0.00273, 0.02129], "chgnet R_H & curl range")
    chk(abs(ca["chgnet_ang_r"] - 0.9873) < 0.001 and abs(ca["chgnet_Z_r"] - 0.9993) < 0.001 and abs(ca["chgnet_standalone_Psi_vs_m_rho"] - 0.8556) < 0.001, "chgnet ang/Z/m")
    chk(ca["orb_direct_n"] == 8 and abs(ca["orb_direct_median_complex_pct"] - 39.26) < 0.05 and ca["orb_direct_range_complex_pct"] == [29.93, 76.3] and abs(ca["orb_direct_median_eta_curl"] - 0.0356) < 0.0005 and ca["orb_direct_range_eta_curl"] == [0.0257, 0.1157], "orb direct med & range")
    chk(abs(ca["orb_cons_median_eta_curl"] - 0.0237) < 0.0005 and ca["orb_cons_range_eta_curl"] == [0.0187, 0.0424] and abs(ca["orb_cons_median_complex_pct"] - 11.02) < 0.1 and ca["orb_cons_range_complex_pct"] == [4.44, 40.0], "orb cons med & range")
    chk(abs(ca["orb_cons_vs_mace_R_H_r"] - 0.9687) < 0.001 and abs(ca["orb_cons_vs_ms_R_H_r"] - 0.9838) < 0.001 and abs(ca["orb_cons_vs_ms_LamH05_r"] - 0.9924) < 0.001 and ca["orb_cons_vs_ms_LamH05_rho"] == 1.0, "orb cons parity")

    # Classical controls + 8-IS IQRs
    cl = res["classical_14"]
    chk(cl["n_systems"] == 14 and abs(cl["BKS_SiO2_G_rel_GPa"] - 32.0) < 0.2 and abs(cl["BKS_SiO2_R_H"] - 0.2682) < 0.001 and cl["BKS_SiO2_gamma_G_low"] == -0.42 and abs(cl["BKS_SiO2_gamma_iqr"] - 22.52) < 0.1, "BKS classical")
    chk(abs(cl["EAM_Cu50Zr50_R_H"] - 0.4286) < 0.001 and cl["EAM_Cu50Zr50_gamma_G_low"] == 1.01 and cl["SW_lam21_gamma_G_low"] == 5.27 and abs(cl["SW_lam21_gamma_iqr"] - 5.31) < 0.05, "EAM & SW classical")

    # Table 3 Phase-2A (all 14 rows, CaAl2O4/GeSe2/GST modulus audit, & Wilcoxon + Holm)
    p2 = res["phase2_dynamics"]
    chk(p2["n_melts"] == 14 and p2["state_points_above_Tm"] == "22/28" and p2["all14_rc0_pct_gain"] == 74.7, "p2 counts & +74.7%")
    chk(len(p2["both_caged_ids"]) == 6 and len(p2["crossing_into_caged_ids"]) == 5 and len(p2["post_cage_ids"]) == 3, "p2 6/5/3 split")
    chk(abs(p2["all14_rc0_wilcoxon_two_sided_p"] - 0.04187) < 0.0005 and abs(p2["all14_rc0_holm_4tests_p"] - 0.1675) < 0.0005, "p2 all14 & Holm")
    chk(p2["holm_4tests_all_p"] == {"all14_r0": 0.1675, "cold11_r0": 0.2021, "both6_rc": 0.625, "both6_r0": 0.625}, "p2 all 4 Holm p-values")
    chk(abs(p2["cold11_rc0_wilcoxon_two_sided_p"] - 0.06738) < 0.0005 and abs(p2["both6_rc0_wilcoxon_two_sided_p"] - 0.5625) < 0.0005 and abs(p2["both6_clipped_wilcoxon_two_sided_p"] - 0.3125) < 0.0005, "p2 cold11 & both6")
    t3 = p2["table3_rows"]
    expected_t3 = {
        "SiO2":        (180, 6.98,  20, "B", 1.35, 1.05, 0.85, 0.47,  0.103,  0.12, 0.20, 0.470, 0.380, 0.470, 0.402, 0.94),
        "GeO2":        (180, 7.09,  20, "C", 1.35, 1.05, 3.96, 0.99,  0.136,  0.03, 0.51, 0.193, 0.259, 0.193, 0.259, 0.00),
        "BeF2":        (180, 6.65,  24, "B", 1.35, 1.05, 0.68, 0.44, -0.004,  0.28, 0.24, 0.366, 0.312, 0.366, 0.312, 0.00),
        "ZnCl2":       (180, 8.56,  30, "B", 1.20, 0.86, 0.95, 0.54, -0.031, -0.28, 0.16, 0.340, 0.365, 0.345, 0.365, 0.00),
        "GeSe2":       (180, 8.71,  31, "P", 1.35, 1.05, 6.85, 4.39,  0.147,  1.07, 1.59, 0.114, 0.179, 0.175, 0.179, 0.00),
        "B2O3":        (180, 6.56,  32, "B", 1.35, 1.05, 0.93, 0.53,  0.059, -0.62, 0.68, 0.032, 0.097, 0.032, 0.317, 4.46),
        "Pd40Ni40P20": (180, 6.61,  41, "B", 1.20, 0.86, 0.54, 0.32, -0.055,  0.19, 0.33, 0.337, 0.424, 0.337, 0.453, 0.68),
        "Na2Si2O5":    (180, 6.72,  45, "B", 1.20, 0.86, 0.78, 0.50,  0.012, -0.08, 0.28, 0.134, 0.418, 0.134, 0.496, 0.93),
        "Cu50Zr50":    (180, 7.32,  62, "C", 1.20, 0.86, 1.18, 0.58,  0.014,  0.54, 0.23, 0.249, 0.483, 0.249, 0.483, 0.00),
        "Ni80P20":     (180, 6.31,  68, "C", 1.35, 1.05, 1.16, 0.89,  0.010, -0.15, 0.31, 0.049, 0.137, 0.049, 0.277, 2.79),
        "CaAl2O4":     (182, 6.65,  73, "C", 1.20, 0.86, 2.62, 0.58,  0.013,  0.73, 0.14, 0.079, 0.254, 0.079, 0.254, 0.00),
        "CKN":         (179, 6.89,  93, "C", 1.42, 1.12, 1.42, 0.85, -0.006, -0.02, 0.23, 0.356, 0.346, 0.356, 0.413, 1.98),
        "Ge2Sb2Te5":   (180, 8.99,  90, "P", 1.35, 1.05, 4.63, 3.33,  0.108,  3.99, 3.55, 0.059, 0.042, 0.132, 0.086, 0.91),
        "GeTe":        (180, 8.74, 131, "P", 1.20, 0.86, 5.21, 3.19,  0.103, -0.03, 0.49, 0.008, 0.022, 0.072, 0.028, 0.57),
    }
    chk(len(t3) == 14, "14 table3 rows")
    for mid, (n_at, lh, m_e, reg, thi, tlo, tth, ttl, b_aff, b_rel, b_se, r0h, r0l, rch, rcl, rc1) in expected_t3.items():
        row = t3[mid]
        ok = (
            row["N"] == n_at and row["L_half"] == lh and row["m_exp"] == m_e
            and row["reg"] == reg and row["T_hi_over_Tm"] == thi and row["T_lo_over_Tm"] == tlo
            and row["t_over_tau_hi"] == tth and row["t_over_tau_lo"] == ttl
            and abs(row["beta_Gaff"] - b_aff) <= 0.002
            and abs(round(row["beta_Grel"], 2) - b_rel) <= 0.01 and abs(round(row["beta_Grel_se"], 2) - b_se) <= 0.01
            and row["r0_hi"] == r0h and row["r0_lo"] == r0l
            and row["rc_hi"] == rch and row["rc_lo"] == rcl and row["rc_star_over_r1"] == rc1
        )
        chk(ok, f"Table 3 full row parity (incl N/L/m/GST-4pt): {mid}")
    chk(abs(t3["CaAl2O4"]["beta_Grel_p"] - 0.013) < 0.002, "CaAl2O4 5-T slope p")
    chk(abs(t3["GeSe2"]["dGrel_GPa"] - 1.110) < 0.01 and abs(t3["GeSe2"]["dGaff_GPa"] - 1.022) < 0.01, "GeSe2 affine-dominated GPa")
    chk(abs(t3["Ge2Sb2Te5"]["Grel_Tmax_GPa"] - (-0.081)) < 0.005 and abs(t3["Ge2Sb2Te5"]["Grel_Thi_GPa"] - 0.253) < 0.005 and abs(t3["Ge2Sb2Te5"]["beta_Grel_p"] - 0.3782) < 0.002, "GST Tmax/Thi & 4-pt p")
    chk(res["phase2_dynamics"]["extrapolated_gt_1p8ps_of_70"] == 39, "39/70 Phase-2 state points extrapolated >1.8 ps lag")
    chk(res["phase2_dynamics"]["cold10_excl_GeO2_rc0_med_hi_to_lo"] == [0.293, 0.3555] and abs(res["phase2_dynamics"]["cold10_excl_GeO2_rc0_wilcoxon_two_sided_p"] - 0.10547) < 0.001, "B+C excl GeO2 boundary sensitivity (n=10)")

    # From-raw-235-structures & spectra regeneration checks!
    rr = res["raw_235_structure_regeneration"]
    chk(rr["n_raw_structures"] == 235 and rr["N_atoms_min"] == 179 and rr["N_atoms_max"] == 182, "235 raw structures N in [179,182]")
    chk(abs(res["ablations_inorg46_power"]["geom_R_H_only_47"]["mre_pct"] - 28.9) <= 0.1 and abs(res["ablations_inorg46_power"]["geom_R_H_only_46"]["mre_pct"] - 29.1) <= 0.1, "geom R_H only MRE 47/46")
    chk(rr["Z_bond_raw_vs_master_r"] > 0.99999 and rr["Z_bond_raw_vs_master_max_abs"] < 5e-4, "Z_bond exact value parity from 235 raw coords")
    chk(rr["sigma_theta_raw_vs_master_r"] > 0.99999 and rr["sigma_theta_raw_vs_master_max_abs_deg"] < 0.01, "sigma_theta exact value parity from 235 raw coords")
    chk(rr["f_bridge_raw_vs_csv_max_abs"] < 1e-4 and rr["sigma_Z_ge3_raw_vs_csv_max_abs_deg"] < 0.01, "f_bridge & sigma_Z>=3 exact value parity from 235 raw coords")
    chk(rr["R_H_raw_vs_master_r"] > 0.9999 and rr["R_H_raw_vs_master_max_abs"] < 0.002, "R_H exact value parity from 235 raw spectra")
    chk(abs(rr["raw_path_inorg47_lobco"]["r"] - 0.6060) < 0.001 and abs(rr["raw_path_inorg46_lobco"]["r"] - 0.7466) < 0.001, "raw-path LOBCO 47/46 exact parity")
    chk(rr["voronoi_metallic_65snaps_raw_vs_master_r"] > 0.9999, "Metallic Voronoi regenerated from 65 raw coords")
    chk(abs(rr["voronoi_metallic_raw_vs_m_r"] - (-0.8211)) < 0.002, "Metallic Voronoi r=-0.821 from raw coords")
    cs = rr["c_cut_sweep_inorg46_from_raw_coords"]
    cs47 = rr["c_cut_sweep_inorg47_from_raw_coords"]
    cs47_sz = rr["c_cut_sweep_inorg47_sigZ_from_raw_coords"]
    nc47 = rr["nested_ccut_lobco_47"]
    chk(abs(cs["1.20"]["lobco_r"] - 0.7112) < 0.002 and cs["1.20"]["class_median_rho"] == 0.9429 and cs47["1.20"]["class_median_rho"] == 0.9429 and cs47["1.20"]["mre_pct"] == 24.5, "raw c_cut 1.20 r/MRE/cls_rho")
    chk(abs(cs["1.25"]["lobco_r"] - 0.7534) < 0.002 and cs["1.25"]["class_median_rho"] == 1.0 and cs47["1.25"]["class_median_rho"] == 1.0 and cs47["1.25"]["mre_pct"] == 16.5, "raw c_cut 1.25 r/MRE/cls_rho")
    chk(abs(cs["1.28"]["lobco_r"] - 0.7466) < 0.002 and cs["1.28"]["class_median_rho"] == 1.0 and cs47["1.28"]["class_median_rho"] == 1.0 and cs47["1.28"]["mre_pct"] == 17.4, "raw c_cut 1.28 r/MRE/cls_rho")
    chk(abs(cs["1.32"]["lobco_r"] - 0.6710) < 0.002 and cs["1.32"]["class_median_rho"] == 0.8857 and cs47["1.32"]["class_median_rho"] == 0.9429 and cs47["1.32"]["mre_pct"] == 21.3, "raw c_cut 1.32 r/MRE/cls_rho")
    chk(cs47_sz["1.20"]["mre_pct"] == 18.0 and cs47_sz["1.25"]["mre_pct"] == 18.2 and cs47_sz["1.28"]["mre_pct"] == 18.8 and cs47_sz["1.32"]["mre_pct"] == 22.8, "raw c_cut sig/Z 47 MREs")
    chk(abs(nc47["Psi_by_train_mre"]["lobco_r"] - 0.5359) < 0.002 and nc47["Psi_by_train_mre"]["mre_pct"] == 18.4, "outer-fold train-MRE c_cut Psi 47")
    chk(abs(nc47["Psi_by_train_r"]["lobco_r"] - 0.5554) < 0.002 and nc47["Psi_by_train_r"]["mre_pct"] == 18.4, "outer-fold train-r c_cut Psi 47")
    chk(abs(nc47["sigZ_by_train_mre"]["lobco_r"] - 0.5317) < 0.002 and nc47["sigZ_by_train_mre"]["mre_pct"] == 18.2 and nc47["sigZ_by_train_r"]["mre_pct"] == 20.5, "outer-fold c_cut sig/Z 47")
    chk(abs(nc47["Psi_inner_lobco_mre"]["lobco_r"] - 0.5468) < 0.002 and nc47["Psi_inner_lobco_mre"]["mre_pct"] == 17.6, "inner-LOBCO nested c_cut Psi 47")
    chk(abs(nc47["sigZ_inner_lobco_mre"]["lobco_r"] - 0.5060) < 0.002 and nc47["sigZ_inner_lobco_mre"]["mre_pct"] == 20.5, "inner-LOBCO nested c_cut sig/Z 47")
    dmc = nc47["delta_mre_const_minus_model_6cls_B5000"]
    chk(dmc["Psi_1p28"]["p2p5_p97p5_pp"] == [-1.3, 49.9] and dmc["Psi_1p28"]["pct_le_zero"] == 6.5, "6-cls delta_MRE const-Psi@1.28 crosses 0")
    chk(dmc["sigZ_1p28"]["p2p5_p97p5_pp"] == [-6.5, 51.0] and dmc["sigZ_1p28"]["pct_le_zero"] == 18.9, "6-cls delta_MRE const-sigZ@1.28 crosses 0")
    chk(dmc["Psi_outer_train_ccut"]["p2p5_p97p5_pp"] == [-2.8, 49.2] and dmc["Psi_outer_train_ccut"]["pct_le_zero"] == 13.4, "6-cls delta_MRE const-Psi_ccut crosses 0")
    chk(abs(rr["bef2_as_covalent_oxide_47"]["lobco_r"] - 0.6081) < 0.002 and rr["bef2_as_covalent_oxide_47"]["class_median_rho"] == 0.8286, "BeF2->cov_ox cls_rho=0.829")
    chk(rr["single_quench_class_median_rho_47"] == [1.0, 1.0, 1.0, 0.9429, 1.0], "single-quench cls_rho (q3=0.943)")

    # Domain-guard & fail-closed fault-injection self-tests (active even under python3 -O)
    dimer_rejected = False
    try:
        geom_from_raw_coords(["O", "O"], 10.0, np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]))
    except ValueError:
        dimer_rejected = True
    chk(dimer_rejected, "domain guard rejects N_{>=2}==0 dimer")
    ring_ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ring_pos = np.column_stack([1.2 * np.cos(ring_ang), 1.2 * np.sin(ring_ang), np.zeros(6)])
    chk(geom_from_raw_coords(["O"] * 6, 20.0, ring_pos) == (2.0, 0.0, 1.0, 0.0), "domain guard pure Z=2 ring convention")
    spec_rejected = False
    try:
        rh_from_raw_evals(np.array([-1.0, 0.0]))
    except ValueError:
        spec_rejected = True
    chk(spec_rejected, "domain guard rejects empty positive spectrum")
    nan_rejected = False
    try:
        compute_dyre_lobco(np.array([float("nan"), 0.02]), np.array([20.0, 50.0]), ["a", "b"])
    except ValueError:
        nan_rejected = True
    inf_rejected = False
    try:
        compute_dyre_lobco(np.array([0.01, 0.02]), np.array([20.0, float("inf")]), ["a", "b"])
    except ValueError:
        inf_rejected = True
    one_cls_rejected = False
    try:
        compute_dyre_lobco(np.array([0.01, 0.02, 0.03]), np.array([20.0, 30.0, 40.0]), ["a", "a", "a"])
    except ValueError:
        one_cls_rejected = True
    chk(nan_rejected and inf_rejected and one_cls_rejected, "domain guard rejects NaN/inf/single-class inputs")

    # Fail-closed CSV corruption fixtures across BOTH atomic (SiO2) and molecular (Glycerol) rows (caught even under python3 -O)
    class _CorruptStore(DataStore):
        def __init__(self, base_store: DataStore, target_id: str, col: str, val: str) -> None:
            self.data_dir = base_store.data_dir
            self.bundle = base_store.bundle
            self.target_id = target_id
            self.col = col
            self.val = val
        def load_csv(self, name: str) -> list[dict[str, str]]:
            rows_c = [dict(x) for x in super().load_csv(name)]
            for r_c in rows_c:
                if r_c.get("id") == self.target_id:
                    r_c[self.col] = self.val
            return rows_c
    for tid, col_bad, val_bad, label in [("SiO2", "nu_exp", "0.9999", "CSV SiO2 nu_exp"), ("SiO2", "m_exp", "99.0", "CSV SiO2 m_exp"), ("Glycerol", "m_exp", "99.0", "CSV Glycerol m_exp")]:
        corrupt_caught = False
        try:
            main_replay(_CorruptStore(store, tid, col_bad, val_bad), run_perms=False)
        except RuntimeError:
            corrupt_caught = True
        chk(corrupt_caught, f"fail-closed {label} corruption caught even under python3 -O")

    print(f"ALL {checks} REPLAY CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional single-file JSON bundle containing all archived data files.")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--no-perms", action="store_true")
    args = parser.parse_args()
    store = DataStore(data_dir=args.data_dir, bundle_path=args.bundle)
    if args.test:
        run_tests(store)
    else:
        main_replay(store, run_perms=not args.no_perms)


if __name__ == "__main__":
    main()
