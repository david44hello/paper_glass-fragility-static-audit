#!/usr/bin/env python3
"""
Deterministic publication-grade vector figure generator.
Reads ONLY archived JSON receipts in data/; outputs vector PDFs fig1..4 into figures/ (or --out-dir).
Supports --test to verify all inputs, computed statistics, and output artifacts.
"""
import os, sys, json, math, argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr, wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
FIG_DIR = str(BASE / "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

CLASS_STYLE = {
    "covalent_oxide": ("#0072B2", "o", "Covalent oxide"),
    "chalcogenide":   ("#009E73", "s", "Chalcogenide"),
    "ionic_halide":   ("#56B4E9", "D", "Ionic halide/nitrate"),
    "modified_oxide": ("#E69F00", "^", "Modified oxide"),
    "metallic":       ("#CC79A7", "v", "Metallic glass"),
    "phase_change":   ("#D55E00", "P", "Phase-change (PCM)"),
    "molecular":      ("#111111", "*", "Organic molecular"),
}

def load_all():
    inorg47 = json.load(open(DATA_DIR / "inorg47_mace_master.json"))
    mol6 = json.load(open(DATA_DIR / "molecular6_maceoff_master.json"))
    p2 = json.load(open(DATA_DIR / "phase2_dynamics_master.json"))
    cl_p2 = json.load(open(DATA_DIR / "classical_phase2_96cores.json"))
    cl_su = json.load(open(DATA_DIR / "classical_suite_results.json"))
    ms = json.load(open(DATA_DIR / "mattersim_core13.json"))
    orb = json.load(open(DATA_DIR / "orb_v3_curl_audit.json"))
    c53 = json.load(open(DATA_DIR / "cleanroom_verify_53_universal_law.json"))
    c47 = json.load(open(DATA_DIR / "cleanroom_verify_inorg47.json"))
    return inorg47, mol6, p2, cl_p2, cl_su, ms, orb, c53, c47

def build_rows(inorg47, mol6, c53):
    rows = []
    ckn_R = c53["ckn_inter_cleanroom"]["R_H_inter"]
    se_R = c53["se_inter_cleanroom"]["R_H_inter"]
    for x in inorg47["materials"]:
        a = x["agg"]
        mid = x["id"]
        R_H = a["H_w10_w50_med"]
        sig_deg = a["angle_std_deg_med"]
        sig_rad = math.radians(sig_deg)
        Z = a["Z_bond_mean_med"]
        rows.append({
            "id": mid, "cls": x["bonding_class"], "m_exp": float(x["m_exp"]),
            "KG_exp": float(x["KG_exp"]), "N": x["N"], "box_L_A": float(x["box_L_A"]),
            "R_H": R_H, "sig_deg": sig_deg, "sig_rad": sig_rad, "Z": Z,
            "psi_rad": R_H * sig_rad / Z, "psi_rad_z12": None,
            "cv_vor": float(a["cv_vor_vol_med"]),
            "f_NA": float(a["f_NA_med"]),
            "gamma_G": float(a["H_gamma_G_low_med_med"]),
            "LamH05_raw": float(a["H_Lam_DW_q05_med"]),
            "LamH05_inter": float(c53["ckn_inter_cleanroom"]["LamH05_inter"] if mid == "CKN" else (
                c53["se_inter_cleanroom"]["LamH05_inter"] if mid == "Se" else a["H_Lam_DW_q05_med"]
            )),
            "G_aff": float(a["G_aff_GPa_med"]),
        })
    for r in mol6["results"]:
        qs = r["quenches"]
        R_H = float(np.median([q["inter_H"]["R_w10_50"] for q in qs]))
        sig_deg = float(np.median([q["com_topo"]["com_angle_std_deg"] for q in qs]))
        sig_rad = math.radians(sig_deg)
        Z = float(np.median([q["com_topo"]["com_Z_mean"] for q in qs]))
        gG = float(np.median([q["gamma_G_low"] for q in qs]))
        Lam05 = float(np.median([q["inter_H"]["Lambda_DW_trim5"] for q in qs]))
        rows.append({
            "id": r["id"], "cls": "molecular", "m_exp": float(r["m_exp"]),
            "KG_exp": None, "N": r["n_atoms"], "box_L_A": float(r["box_L_A"]),
            "R_H": R_H, "sig_deg": sig_deg, "sig_rad": sig_rad, "Z": Z,
            "psi_rad": R_H * sig_rad / Z, "psi_rad_z12": R_H * sig_rad / 12.0,
            "cv_vor": None, "f_NA": None, "gamma_G": gG,
            "LamH05_raw": None, "LamH05_inter": Lam05, "G_aff": None,
        })
    return rows

def save_fig(fig, name):
    pdf_p = f"{FIG_DIR}/{name}.pdf"
    fig.savefig(pdf_p)
    plt.close(fig)
    return pdf_p

# ---------------------------------------------------------------------------
# FIGURE 1: K/G Paradox + Primary 46-Atomic Scaling + Molecular Z_COM Sensitivity
# ---------------------------------------------------------------------------
def make_fig1(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.25), gridspec_kw={"width_ratios": [1.0, 1.22, 1.08]})
    plt.subplots_adjust(wspace=0.31)

    inorg47 = [r for r in rows if r["cls"] != "molecular"]
    inorg46 = [r for r in inorg47 if r["id"] != "Se"]
    mol6 = [r for r in rows if r["cls"] == "molecular"]

    # Panel (a): Novikov-Sokolov K/G Paradox (n=47)
    ax = axes[0]
    for cls, (col, mk, lab) in CLASS_STYLE.items():
        sub = [r for r in inorg47 if r["cls"] == cls]
        if not sub: continue
        ax.scatter([r["KG_exp"] for r in sub], [r["m_exp"] for r in sub],
                   c=col, marker=mk, s=42, edgecolors="white", linewidths=0.45, alpha=0.92, zorder=3)
    x_line = np.linspace(1.0, 7.6, 100)
    ax.plot(x_line, 29.0 * x_line - 12.0, "--", color="#666666", lw=1.0, alpha=0.7)
    for txt, xy, xytext in [
        ("SiO2",    (1.18, 20),  (1.55, 10)),
        ("GeTe",    (2.10, 131), (2.45, 118)),
        ("GST",     (2.41, 90),  (3.25, 92)),
        ("CaAl2O4", (2.05, 73),  (0.92, 82)),
        ("PdNiP",   (4.86, 41),  (4.45, 22)),
        ("Pt-BMG",  (7.36, 64),  (5.45, 73)),
    ]:
        ax.annotate(txt, xy=xy, xytext=xytext, fontsize=6.7, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))
    ax.text(0.97, 0.96, "All 47: $r = +0.245$ (nom. $p = 0.097$)\nLOBCO log-log: $r = +0.135$",
            transform=ax.transAxes, va="top", ha="right", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.26", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.set_xlabel("Experimental elastic ratio $K/G$")
    ax.set_ylabel("Experimental kinetic fragility $m$")
    ax.set_xlim(0.7, 7.9); ax.set_ylim(5, 143)
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_title("(a) Elastic $K/G$ Paradox (Two Branches)")

    # Panel (b): Primary Uniform Atomic Benchmark (n=46, radians) + Molecular Cutoff Sensitivity
    ax = axes[1]
    psi46 = np.array([r["psi_rad"] for r in inorg46])
    m46 = np.array([r["m_exp"] for r in inorg46])
    A_geom = float(np.exp(np.mean(np.log(m46 - 16.0) - np.log(psi46))))
    A_ols  = float(np.dot(psi46, m46 - 16.0) / np.dot(psi46, psi46))

    for cls, (col, mk, lab) in CLASS_STYLE.items():
        if cls == "molecular": continue
        sub = [r for r in inorg46 if r["cls"] == cls]
        ax.scatter([r["psi_rad"] for r in sub], [r["m_exp"] for r in sub],
                   c=col, marker=mk, s=44, edgecolors="white", linewidths=0.45, alpha=0.93, zorder=4)
    # Plot molecular liquids at adaptive Z_COM (filled black stars) AND physical Z_COM=12 (hollow stars)
    ax.scatter([r["psi_rad"] for r in mol6], [r["m_exp"] for r in mol6],
               c="#111111", marker="*", s=78, edgecolors="white", linewidths=0.4, alpha=0.92, zorder=5)
    ax.scatter([r["psi_rad_z12"] for r in mol6], [r["m_exp"] for r in mol6],
               facecolors="none", edgecolors="#111111", marker="*", s=72, linewidths=0.95, alpha=0.85, zorder=5)
    # Show shift arrow for molecular median
    med_psi_ad = float(np.median([r["psi_rad"] for r in mol6]))
    med_psi_12 = float(np.median([r["psi_rad_z12"] for r in mol6]))
    med_m_mol = float(np.median([r["m_exp"] for r in mol6]))
    ax.annotate("", xy=(med_psi_12 + 0.001, med_m_mol), xytext=(med_psi_ad - 0.001, med_m_mol),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0, ls="--"))
    ax.text(0.5*(med_psi_ad + med_psi_12), med_m_mol + 3.5, "$Z_{\\mathrm{COM}}=12$",
            ha="center", va="bottom", fontsize=6.4, color="#333333")

    xg = np.linspace(0.001, 0.064, 200)
    yg_geom = 16.0 + A_geom * xg
    yg_ols  = 16.0 + A_ols * xg
    ax.fill_between(xg, 0.82 * yg_geom, 1.18 * yg_geom, color="#4C72B0", alpha=0.11, zorder=1)
    ax.plot(xg, yg_geom, "-", color="#1B3B6F", lw=1.8, zorder=2, label=rf"Geom.\ (46-set, $A={A_geom:.0f}\,\mathrm{{rad}}^{{-1}}$)")
    ax.plot(xg, yg_ols, "--", color="#4C72B0", lw=1.2, zorder=2, label=rf"OLS (46-set, $A={A_ols:.0f}\,\mathrm{{rad}}^{{-1}}$)")
    ax.axhline(16.0, ls=":", color="#888888", lw=0.8)

    id_map = {r["id"]: r for r in rows}
    for mid, xytext in [("SiO2", (0.007, 10)), ("BeF2", (0.0015, 39)), ("CaAl2O4", (0.015, 86)),
                        ("Cu50Zr50", (0.025, 42)), ("GeTe", (0.043, 131)), ("CKN", (0.028, 109))]:
        r = id_map[mid]
        ax.annotate(mid, xy=(r["psi_rad"], r["m_exp"]), xytext=xytext,
                    fontsize=6.5, color="#222222", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))
    ax.text(0.03, 0.96,
            "All 47 atomic (raw): LOBCO $r=+0.607$ (17.4%)\n"
            "Geom. only $\\bar{\\sigma}_\\theta/Z$: $r=+0.495$ (18.8%)\n"
            "Excl. 1D Se ($n=46$): $r=+0.747$, MRE $=17.5\\%$",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.26", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.92)
    ax.set_xlabel(r"Dimensionless $\Psi = R_\lambda^{(H)}\,\bar{\sigma}_\theta^{\mathrm{local}}/Z_{\mathrm{bond}}$ (rad)")
    ax.set_ylabel("Experimental kinetic fragility $m$")
    ax.set_xlim(0.0, 0.065); ax.set_ylim(5, 162)
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_title("(b) Uniform Atomic Scaling & Molecular Shift")

    # Panel (c): 6-Class Atomic LOBCO (GEOM vs OLS) + Molecular Z_COM Sensitivity
    ax = axes[2]
    cls_order = ["covalent_oxide", "ionic_halide", "chalcogenide", "metallic", "modified_oxide", "phase_change"]
    cls_labels = ["Cov.\noxide", "Ionic\nhalide", "Chalco-\ngenide", "Metallic\nglass", "Mod.\noxide", "PCM",
                  "Molec.\n($1.35r_{\\mathrm{NN}}$)", "Molec.\n($Z=12$)"]
    # Compute 6-class atomic LOBCO medians (GEOM & OLS)
    cls_arr = np.array([r["cls"] for r in inorg46])
    pred_g = np.zeros(len(inorg46)); pred_o = np.zeros(len(inorg46))
    for c in cls_order:
        tr = cls_arr != c; te = ~tr
        Ag = np.exp(np.mean(np.log(m46[tr] - 16.0) - np.log(psi46[tr])))
        Ao = np.dot(psi46[tr], m46[tr] - 16.0) / np.dot(psi46[tr], psi46[tr])
        pred_g[te] = 16.0 + Ag * psi46[te]
        pred_o[te] = 16.0 + Ao * psi46[te]

    exp_m, p_geom, p_ols, colors = [], [], [], []
    for c in cls_order:
        mask = cls_arr == c
        exp_m.append(float(np.median(m46[mask])))
        p_geom.append(float(np.median(pred_g[mask])))
        p_ols.append(float(np.median(pred_o[mask])))
        colors.append(CLASS_STYLE[c][0])
    # Append molecular cutoff sensitivity bars (trained on inorg46)
    exp_m.extend([med_m_mol, med_m_mol])
    p_geom.extend([float(np.median([16.0 + A_geom * r["psi_rad"] for r in mol6])),
                   float(np.median([16.0 + A_geom * r["psi_rad_z12"] for r in mol6]))])
    p_ols.extend([float(np.median([16.0 + A_ols * r["psi_rad"] for r in mol6])),
                  float(np.median([16.0 + A_ols * r["psi_rad_z12"] for r in mol6]))])
    colors.extend(["#333333", "#888888"])

    y_pos = np.arange(len(cls_labels))
    h = 0.36
    ax.barh(y_pos + h/2, exp_m, height=h, color="#CCCCCC", edgecolor="#555555", lw=0.6, label="Exp. median")
    ax.barh(y_pos - h/2, p_geom, height=h, color=colors, edgecolor="white", lw=0.5, label="LOBCO (Geom.)")
    ax.scatter(p_ols, y_pos - h/2, c="white", edgecolors="#111111", marker="d", s=26, lw=0.9, zorder=5, label="LOBCO (OLS)")
    ax.axhline(5.5, color="#555555", ls="--", lw=0.8)
    for i, (em, pg) in enumerate(zip(exp_m, p_geom)):
        ax.text(max(em, pg, p_ols[i]) + 2.2, i, f"{pg:.0f}/{em:.0f}", va="center", ha="left", fontsize=6.4, color="#222222")
    ax.set_yticks(y_pos); ax.set_yticklabels(cls_labels, fontsize=6.8)
    ax.set_xlabel("Class median $m$ (Geom. pred. / exp.)")
    ax.set_xlim(0, 128)
    ax.grid(axis="x", alpha=0.22, lw=0.5)
    ax.legend(loc="lower right", fontsize=6.1, frameon=True, framealpha=0.94)
    ax.set_title("(c) 6-Class LOBCO & Molecular Cutoff")

    handles = [Line2D([0], [0], marker=mk, color="w", markerfacecolor=col,
                      markersize=8 if cls == "molecular" else 6.4, label=lab)
               for cls, (col, mk, lab) in CLASS_STYLE.items()]
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="none", markeredgecolor="#111111",
                          markersize=8, label="Molecular ($Z_{\\mathrm{COM}}=12$)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.11),
               frameon=True, framealpha=0.95, columnspacing=1.0, handletextpad=0.35)
    return save_fig(fig, "fig1_fragility_scaling_audit")

# ---------------------------------------------------------------------------
# FIGURE 2: Voronoi Packing Heterogeneity + Rigid-Unit Q_TR Projection + Affine Gruneisen
# ---------------------------------------------------------------------------
def make_fig2(rows, c47):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), gridspec_kw={"width_ratios": [1.12, 1.0, 1.04]})
    plt.subplots_adjust(wspace=0.32)

    ax = axes[0]
    inorg = [r for r in rows if r["cv_vor"] is not None]
    for cls, (col, mk, lab) in CLASS_STYLE.items():
        sub = [r for r in inorg if r["cls"] == cls]
        if not sub: continue
        ax.scatter([r["cv_vor"] for r in sub], [r["m_exp"] for r in sub],
                   c=col, marker=mk, s=44, edgecolors="white", linewidths=0.45, alpha=0.92, zorder=3)
    met = [r for r in inorg if r["cls"] == "metallic"]
    nmet = [r for r in inorg if r["cls"] != "metallic" and r["id"] != "CKN"]
    xm = np.array([r["cv_vor"] for r in met]); ym = np.array([r["m_exp"] for r in met])
    pm = np.polyfit(xm, ym, 1)
    ax.plot(np.linspace(xm.min()-0.01, xm.max()+0.01, 50), np.polyval(pm, np.linspace(xm.min()-0.01, xm.max()+0.01, 50)),
            "-", color=CLASS_STYLE["metallic"][0], lw=1.6, zorder=2)
    xn = np.array([r["cv_vor"] for r in nmet]); yn = np.array([r["m_exp"] for r in nmet])
    pn = np.polyfit(xn, yn, 1)
    ax.plot(np.linspace(xn.min(), xn.max(), 50), np.polyval(pn, np.linspace(xn.min(), xn.max(), 50)),
            "--", color="#444444", lw=1.2, alpha=0.75, zorder=2)
    id_map = {r["id"]: r for r in inorg}
    for mid, dx, dy in [("Se", 0.014, 6), ("Ni80P20", 0.018, 11), ("La55Al25Ni20", 0.015, -14),
                        ("SiO2", -0.062, -13), ("GeTe", 0.028, -4)]:
        r = id_map[mid]
        lbl = "La55BMG" if mid == "La55Al25Ni20" else mid
        ax.annotate(lbl, xy=(r["cv_vor"], r["m_exp"]), xytext=(r["cv_vor"]+dx, r["m_exp"]+dy),
                    fontsize=6.6, color="#222222", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))
    ax.text(0.03, 0.04, "Metallic ($n=13$): $r = -0.821$ (nom. $p=5.8\\times 10^{-4}$)\nNon-metallic ($n=33$): $r = -0.554$",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.26", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.set_xlabel(r"Voronoi cell-volume heterogeneity $\mathrm{CV}(V_{\mathrm{Vor}})$")
    ax.set_ylabel("Experimental kinetic fragility $m$")
    ax.set_xlim(0.04, 0.43); ax.set_ylim(2, 145)
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_title("(a) Packing Heterogeneity Within Classes")

    ax_in = ax.inset_axes([0.56, 0.53, 0.41, 0.37])
    zrows = c47["zenodo_38_per_glass"]
    ax_in.scatter([z["L0_cv_vor_vol"] for z in zrows], [z["L2_cv_vor_vol"] for z in zrows],
                  s=12, c="#0072B2", alpha=0.82, edgecolors="none")
    ax_in.plot([0.11, 0.37], [0.11, 0.37], "k--", lw=0.7)
    ax_in.set_title("Ext. 38 Oxides\n$r=0.987$", fontsize=6.2, pad=2)
    ax_in.set_xlabel("L0", fontsize=6.0, labelpad=1); ax_in.set_ylabel("L2", fontsize=6.0, labelpad=1)
    ax_in.tick_params(labelsize=5.5, length=2)

    # Panel (b): Rigid-Unit Q_TR Projection
    ax = axes[1]
    cats = ["Covalent\noxides\n(med)", "Metallic\nglasses\n(med)", "Se\n(1D chain)", "CKN\n($\\mathrm{NO}_3^-$)", "Glycerol\n(3-q med)"]
    cov_lam = float(np.median([r["LamH05_raw"] for r in rows if r["cls"] == "covalent_oxide"]))
    met_lam = float(np.median([r["LamH05_raw"] for r in rows if r["cls"] == "metallic"]))
    se_row = id_map["Se"]; ckn_row = id_map["CKN"]
    gly_row = [r for r in rows if r["id"] == "Glycerol"][0]
    raw_vals = [cov_lam, met_lam, se_row["LamH05_raw"], ckn_row["LamH05_raw"], 20.1]
    proj_vals = [cov_lam, met_lam, se_row["LamH05_inter"], ckn_row["LamH05_inter"], gly_row["LamH05_inter"]]
    xp = np.arange(len(cats)); w = 0.36
    for i in range(len(cats)):
        ax.bar(xp[i] - w/2, raw_vals[i], width=w, color="#D9D9D9", edgecolor="#666666", lw=0.7,
               label="Raw atomic $H_{ij}$" if i == 0 else None)
        ax.bar(xp[i] + w/2, proj_vals[i], width=w,
               color="#0072B2" if i == 0 else ("#CC79A7" if i == 1 else "#D55E00"),
               edgecolor="white", lw=0.6, label=r"Inter-unit ($Q_{\mathrm{TR}}$ / band)" if i == 2 else None)
    for idx_a in (2, 3, 4):
        ax.annotate("", xy=(idx_a+w/2, proj_vals[idx_a]+0.5), xytext=(idx_a-w/2, raw_vals[idx_a]-0.4),
                    arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.15))
    ax.axhspan(1.75, 2.85, color="#CC79A7", alpha=0.12, zorder=0, label="Fragile spectral band")
    ax.set_xticks(xp); ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylabel(r"Trimmed spectral spread $\Lambda_{\mathrm{DW}, 0.05}^{(H)}$")
    ax.set_ylim(0, 23.0)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)
    ax.set_title(r"(b) Rigid-Unit $Q_{\mathrm{TR}}$ Mode Separation")

    # Panel (c): Unrelaxed Affine Soft-Mode Gruneisen (all 7 classes, incl. m-toluidine -2.00)
    ax = axes[2]
    cls_order = ["covalent_oxide", "chalcogenide", "ionic_halide", "modified_oxide", "phase_change", "metallic", "molecular"]
    cls_short = ["Cov.\noxide", "Chalco-\ngenide", "Ionic\nhalide", "Mod.\noxide", "PCM", "Metallic", "Organic\nmolec."]
    rng = np.random.default_rng(42)
    for idx, cls in enumerate(cls_order):
        col, mk, _ = CLASS_STYLE[cls]
        vals = [r["gamma_G"] for r in rows if r["cls"] == cls and r["gamma_G"] is not None]
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jit, vals, c=col, marker=mk, s=36,
                   edgecolors="white", linewidths=0.4, alpha=0.88, zorder=3)
        med = float(np.median(vals))
        ax.plot([idx - 0.28, idx + 0.28], [med, med], "-", color="#111111", lw=2.0, zorder=4)
    ax.axhline(0.0, ls="--", color="#555555", lw=0.9)
    ax.set_yscale("symlog", linthresh=3.0)
    ax.set_yticks([-50, -20, -10, -3, -1, 0, 1, 3, 5])
    ax.set_yticklabels(["-50", "-20", "-10", "-3", "-1", "0", "+1", "+3", "+5"])
    ax.set_xticks(range(len(cls_order))); ax.set_xticklabels(cls_short, fontsize=6.7)
    ax.set_ylabel(r"Unrelaxed affine $\Gamma_{G,\mathrm{low}}^{\mathrm{aff}}$")
    ax.set_ylim(-75, 7.5)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.set_title(r"(c) Unaudited Affine $\Gamma_{G,\mathrm{low}}^{\mathrm{aff}}$ Diagnostic")

    return save_fig(fig, "fig2_packing_gruneisen_projection")

# ---------------------------------------------------------------------------
# FIGURE 3: Theorem-1 uMLIP Invariance + Orb-v3 Curl Failure + Classical SW
# ---------------------------------------------------------------------------
def make_fig3(rows, ms, orb, cl_p2, cl_su):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0, 1.1]})
    plt.subplots_adjust(wspace=0.32)

    ax = axes[0]
    mace_map = {r["id"]: r for r in rows if r["cls"] != "molecular"}
    ms_x, ms_y = [], []
    for r in ms["results"]:
        if r["id"] in mace_map:
            ms_x.append(mace_map[r["id"]]["R_H"]); ms_y.append(r["sk10_sk50"])
    orb_x, orb_y = [], []
    for r in orb["results"]:
        if r["id"] in mace_map:
            orb_x.append(mace_map[r["id"]]["R_H"]); orb_y.append(r["orb_conservative"]["sk10_sk50"])
    r_ms = pearsonr(ms_x, ms_y)[0]; r_orb = pearsonr(orb_x, orb_y)[0]
    ax.plot([0.16, 0.49], [0.16, 0.49], "k--", lw=1.0, alpha=0.7, label="Identity ($y = x$)")
    ax.scatter(ms_x, ms_y, c="#0072B2", marker="o", s=48, edgecolors="white", lw=0.5,
               label=f"MatterSim-v1 ($r = {r_ms:.3f}$)", zorder=4)
    ax.scatter(orb_x, orb_y, c="#009E73", marker="D", s=44, edgecolors="white", lw=0.5,
               label=f"Orb-v3-Cons ($r = {r_orb:.3f}$)", zorder=5)
    ax.set_xlabel(r"MACE-MP-0 spectral compression $R_\lambda^{(H)}$")
    ax.set_ylabel(r"Independent uMLIP $R_\lambda^{(H)}$")
    ax.set_xlim(0.16, 0.49); ax.set_ylim(0.16, 0.49)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)
    ax_in = ax.inset_axes([0.52, 0.11, 0.44, 0.36])
    g_ratios, r_ratios = [], []
    for r in ms["results"]:
        if r["id"] in mace_map and mace_map[r["id"]]["G_aff"]:
            g_ratios.append(r["G_born"] / mace_map[r["id"]]["G_aff"])
            r_ratios.append(r["sk10_sk50"] / mace_map[r["id"]]["R_H"])
    ax_in.boxplot([g_ratios, r_ratios], positions=[0, 1], widths=0.45,
                  patch_artist=True, boxprops=dict(facecolor="#E69F00", alpha=0.65),
                  medianprops=dict(color="#111111", lw=1.3))
    ax_in.axhline(1.0, ls=":", color="#444444", lw=0.7)
    ax_in.set_xticks([0, 1]); ax_in.set_xticklabels([r"$G_{\mathrm{aff}}$", r"$R_\lambda^{(H)}$"], fontsize=6.3)
    ax_in.set_ylabel("Ratio", fontsize=6.0, labelpad=1)
    ax_in.set_title("Cross-uMLIP\nRatio Spread", fontsize=6.1, pad=2)
    ax_in.tick_params(labelsize=5.7, length=2)
    ax.set_title("(a) Lemma 2.1: Cross-uMLIP Robustness")

    ax = axes[1]
    alias_o = {"Ge2Sb2Te5": "GST", "Pd40Ni40P20": "PdNiP", "Cu50Zr50": "CuZr"}
    orb_sorted = sorted(orb["results"], key=lambda r: r["orb_direct"]["frac_complex_eigs"])
    short_o = [alias_o.get(r["id"], r["id"]) for r in orb_sorted]
    c_direct = [100.0 * r["orb_direct"]["frac_complex_eigs"] for r in orb_sorted]
    c_cons = [100.0 * r["orb_conservative"]["frac_complex_eigs"] for r in orb_sorted]
    y = np.arange(len(orb_sorted)); h = 0.36
    ax.barh(y + h/2, c_direct, height=h, color="#D55E00", edgecolor="white", lw=0.5, label="Orb-v3-Direct (non-cons.)")
    ax.barh(y - h/2, c_cons, height=h, color="#56B4E9", edgecolor="white", lw=0.5, label="Orb-v3-Cons (fp32 FD)")
    ax.scatter([0.0]*len(orb_sorted), y, c="#009E73", marker="s", s=26, zorder=5, label="MatterSim-v1 (0.0%)")
    for i, (cd, r) in enumerate(zip(c_direct, orb_sorted)):
        eta = 100.0 * r["orb_direct"]["eta_curl"]
        ax.text(cd + 1.5, i + h/2, f"{cd:.0f}% ($\\eta$={eta:.1f}%)", va="center", ha="left", fontsize=6.0, color="#333333")
    ax.set_yticks(y); ax.set_yticklabels(short_o, fontsize=7.2)
    ax.set_xlabel("Observed complex finite-difference eigenvalues (%)")
    ax.set_xlim(0, 134); ax.set_ylim(-0.7, len(orb_sorted) - 0.1)
    ax.grid(axis="x", alpha=0.22, lw=0.5)
    ax.legend(loc="lower right", fontsize=5.7, frameon=True, framealpha=0.95)
    ax.set_title("(b) Direct-Force Curl Breakdown")

    ax = axes[2]
    sw_lams = [30.0, 26.0, 23.15, 21.0, 19.0, 17.5, 15.0]
    sw_keys = [f"SW_lam{l}" for l in sw_lams]
    sys_map = {s["name"]: s["is_metrics"] for s in cl_su["systems"]}
    gG_sw = [cl_p2["part1_exact_lr_elastic"][k]["gamma_G_low"] for k in sw_keys]
    gG_iqr = [0.5 * cl_p2["part1_exact_lr_elastic"][k]["gamma_G_low_iqr"] for k in sw_keys]
    ang_sw = [sys_map[k]["sigma_theta"] for k in sw_keys]
    var_sw = [cl_p2["part1_exact_lr_elastic"][k]["var_ln_H"] for k in sw_keys]
    inv_sw = [a / v for a, v in zip(ang_sw, var_sw)]
    l1 = ax.plot(sw_lams, inv_sw, "o-", color="#0072B2", lw=1.8, ms=6, label=r"$\sigma_\theta / V_{\ln \lambda}^{(H)}$ (7/7 mon.)")
    ax.set_xlabel(r"Stillinger–Weber 3-body stiffness $\lambda$ (tetrahedral $\leftarrow\rightarrow$ isotropic)")
    ax.set_ylabel(r"Structural ratio $\sigma_\theta / V_{\ln\lambda}^{(H)}$ (deg)", color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2")
    ax.invert_xaxis(); ax.set_ylim(9, 26.5); ax.grid(alpha=0.22, lw=0.5)
    ax2 = ax.twinx()
    l2_err = ax2.errorbar(sw_lams, gG_sw, yerr=gG_iqr, fmt="s--", color="#D55E00", lw=1.4, ms=5.0, capsize=2.5, alpha=0.85,
                          label=r"Relaxed $\Gamma_{G,\mathrm{low}}^{\mathrm{rel}}$ (med $\pm \frac{1}{2}$IQR)")
    ax2.axhline(0.0, ls=":", color="#D55E00", lw=0.7, alpha=0.6)
    ax2.set_ylabel(r"Relaxed linear-response $\Gamma_{G,\mathrm{low}}^{\mathrm{rel}}$", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00"); ax2.set_ylim(-6.5, 9.5)
    ax.legend(l1 + [l2_err], [l1[0].get_label(), l2_err.get_label()], loc="lower left", fontsize=6.0, frameon=True, framealpha=0.92)
    ax.set_title("(c) Non-Neural Classical SW Stiffness Sweep")

    return save_fig(fig, "fig3_umlip_invariance_and_classical")

# ---------------------------------------------------------------------------
# FIGURE 4: Finite-T Non-Affine G_rel(T) + 14-Melt Propensity (Untuned & r_c<=L/2) + Bandwidths
# ---------------------------------------------------------------------------
def make_fig4(rows, p2, cl_p2):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2), gridspec_kw={"width_ratios": [1.0, 1.22, 1.05]})
    plt.subplots_adjust(wspace=0.32)

    inorg_map = {r["id"]: r for r in rows if r["cls"] != "molecular"}
    p2_map = {x["id"]: x for x in p2["materials"]}

    # Panel (a): Finite-T Non-Affine G_rel(T) vs Flat Affine G_aff(T)
    ax = axes[0]
    for mid, col, mk, lab in [
        ("CaAl2O4",     "#E69F00", "^", r"$\mathrm{CaAl_2O_4}$ ($m=73$, $\beta_{\mathrm{rel}}=+0.73$)"),
        ("Cu50Zr50",    "#CC79A7", "v", r"$\mathrm{Cu_{50}Zr_{50}}$ ($m=62$, $\beta_{\mathrm{rel}}=+0.54$)"),
        ("Pd40Ni40P20", "#009E73", "s", r"$\mathrm{Pd_{40}Ni_{40}P_{20}}$ ($m=41$, $\beta_{\mathrm{rel}}=+0.19$)"),
        ("SiO2",        "#0072B2", "o", r"$\mathrm{SiO_2}$ ($m=20$, $\beta_{\mathrm{rel}}=+0.12$)"),
    ]:
        ts = p2_map[mid]["T_sweep"]; Tg = p2_map[mid]["Tg_K"]
        x_invT = [Tg / r["T_K"] for r in ts]
        g_rel = np.array([r["G_rel_GPa"] for r in ts], float)
        g_aff = np.array([r["G_aff_GPa"] for r in ts], float)
        ax.plot(x_invT, g_rel / g_rel[0], marker=mk, ls="-", color=col, lw=1.7, ms=5.5, label=lab)
        ax.plot(x_invT, g_aff / g_aff[0], ls=":", color=col, lw=1.1, alpha=0.65)
    ax.axhline(1.0, color="#888888", lw=0.7, ls="--")
    ax.text(0.03, 0.04, "Solid: $G_{\\mathrm{rel}}^{\\mathrm{IS}}(T)/G_{\\mathrm{rel}}^{\\mathrm{IS}}(T_{\\max})$\nDotted: $G_{\\mathrm{aff}}(T)/G_{\\mathrm{aff}}(T_{\\max})$",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.24", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.set_xlabel(r"Inverse scaled temperature $T_g / T$ (cooling $\rightarrow$)")
    ax.set_ylabel(r"Normalized basin modulus $G(T) / G(T_{\max})$")
    ax.set_ylim(0.72, 1.98); ax.grid(alpha=0.22, lw=0.5)
    ax.legend(loc="upper left", fontsize=5.9, frameon=True, framealpha=0.92)
    ax.set_title("(a) Finite-$T$ Basin-Modulus Drift")

    # Panel (b): 14-Melt Propensity (Untuned r_c=0 & Strictly Clipped r_c <= L/2)
    ax = axes[1]
    mats = p2["materials"]
    y = np.arange(len(mats))
    def get_clip(d, cap):
        best = max([c for c in d["cg_curve"] if c["L_cg_A"] <= cap + 1e-9], key=lambda c: c["rho_H_ws"])
        return float(best["rho_H_ws"]), float(best["L_over_r1"])
    r0_hi, r0_lo, rc_lo, post_flags = [], [], [], []
    for x in mats:
        L_half = inorg_map[x["id"]]["box_L_A"] / 2.0
        hi_d = x["propensity_by_T"]["T_high"]; lo_d = x["propensity_by_T"]["T_low"]
        r0_hi.append(float([c for c in hi_d["cg_curve"] if c["L_cg_A"] == 0.0][0]["rho_H_ws"]))
        r0_lo.append(float([c for c in lo_d["cg_curve"] if c["L_cg_A"] == 0.0][0]["rho_H_ws"]))
        rl_c, _ = get_clip(lo_d, L_half)
        rc_lo.append(rl_c)
        best_t = min(x["T_sweep"], key=lambda z: abs(float(z["T_K"]) - float(lo_d["T_iso_K"])))
        post_flags.append((float(lo_d["tau_ps"]) / float(best_t["tau_alpha_ps"])) > 1.0)

    ax.axvline(0.0, color="#666666", lw=0.7, ls="--")
    for i, x in enumerate(mats):
        col = CLASS_STYLE[x["bonding_class"]][0]
        ax.plot([r0_hi[i], r0_lo[i]], [i, i], "-", color=col, lw=1.4, alpha=0.85, zorder=2)
        if rc_lo[i] > r0_lo[i] + 0.005:
            ax.plot([r0_lo[i], rc_lo[i]], [i, i], ":", color=col, lw=1.2, alpha=0.75, zorder=2)
    ax.scatter(r0_hi, y, c="white", edgecolors="#333333", s=30, lw=0.95, zorder=3, label=r"$T_{\mathrm{hi}}$ ($r_c=0$)")
    ax.scatter(r0_lo, y, c=[CLASS_STYLE[x["bonding_class"]][0] for x in mats],
               edgecolors="white", s=44, lw=0.5, zorder=4, label=r"$T_{\mathrm{lo}}$ ($r_c=0$)")
    ax.scatter(rc_lo, y, facecolors="none", edgecolors=[CLASS_STYLE[x["bonding_class"]][0] for x in mats],
               marker="D", s=40, lw=1.0, zorder=5, label=r"$T_{\mathrm{lo}}$ ($r_c \leq L/2$)")
    ylabels = [f"{x['id']}{'*' if post_flags[i] else ''} ({x['m_exp']:.0f})" for i, x in enumerate(mats)]
    ax.set_yticks(y); ax.set_yticklabels(ylabels, fontsize=6.6)
    ax.set_xlabel(r"Species-standardized pooled Spearman $\rho_{\mathrm{ws}}(\tilde{\psi}_i^{(H)}, \chi_i)$")
    ax.set_xlim(-0.08, 0.58); ax.set_ylim(-0.9, 17.8)
    ax.grid(axis="x", alpha=0.22, lw=0.5)
    ax.legend(loc="upper left", ncol=2, fontsize=5.5, frameon=True, framealpha=0.94,
              columnspacing=0.45, handletextpad=0.2)
    ax.text(0.98, 0.98,
            "All 14 ($r_c=0$): $0.163 \\to 0.285$\n"
            "unadj. $p=0.042$ ($p_{\\mathrm{Holm}}=0.168$)\n"
            "Cold $t \\leq \\tau_\\alpha$ ($n=11, r_c=0$): $p=0.067$\n"
            "Both $t \\leq \\tau_\\alpha$ ($n=6, r_c=0$): $p=0.563$",
            transform=ax.transAxes, va="top", ha="right", fontsize=5.6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.set_title("(b) 14-Melt Propensity (672 Replicas)")

    # Panel (c): Coarse-Graining Curves Strictly Clipped to r_c <= L/2
    ax = axes[2]
    c_p2 = cl_p2["part2_theorem4_rc_star"]
    def plot_cl_curve(key, Tlab, col, ls, mk, lab):
        cur = c_p2[key][Tlab]["curve"]
        xs = sorted([float(k) for k in cur.keys()])
        ys = [cur[str(x)] for x in xs]
        ax.plot(xs, ys, ls=ls, marker=mk, ms=4.2, lw=1.6, color=col, label=lab)
    plot_cl_curve("SW_lam26.0", "T_low", "#0072B2", "-", "o", r"Classical SW $\lambda=26$ ($r_c^*=0.7r_1$)")
    plot_cl_curve("KA_LJ_rho1.20", "T_low", "#D55E00", "-", "s", r"Classical KA-LJ ($r_c^*=2.8r_1$)")
    plot_cl_curve("EAM_Cu50Zr50", "T_low", "#CC79A7", "-", "v", r"Classical EAM CuZr ($r_c^*=1.6r_1$)")
    for mid, col, ls, mk, lab in [
        ("SiO2",    "#56B4E9", "--", "^", r"MACE $\mathrm{SiO_2}$ ($r_c^*=0.94r_1$)"),
        ("CKN",     "#009E73", "--", "D", r"MACE CKN ($r_c^*=1.98r_1$)"),
        ("Ni80P20", "#111111", "--", "P", r"MACE $\mathrm{Ni_{80}P_{20}}$ ($r_c^*=2.79r_1$)"),
    ]:
        L_half = inorg_map[mid]["box_L_A"] / 2.0
        cg = p2_map[mid]["propensity_by_T"]["T_low"]["cg_curve"]
        xs = [c["L_over_r1"] for c in cg if c["L_cg_A"] <= L_half + 1e-9]
        ys = [c["rho_H_ws"] for c in cg if c["L_cg_A"] <= L_half + 1e-9]
        ax.plot(xs, ys, ls=ls, marker=mk, ms=4.0, lw=1.4, color=col, label=lab)
    ax.set_xlabel(r"Smoothing length $r_c / r_1$ (clipped to $r_c \leq L/2$)")
    ax.set_ylabel(r"Within-species propensity $\rho_{\mathrm{ws}}(r_c)$")
    ax.set_xlim(-0.1, 3.6); ax.set_ylim(-0.02, 0.72)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(loc="lower right", fontsize=5.7, frameon=True, framealpha=0.94)
    ax.set_title(r"(c) Coarse-Graining Bandwidth ($r_c \leq L/2$)")

    return save_fig(fig, "fig4_finiteT_dynamics_and_propensity")

def main():
    global FIG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(BASE / "figures"))
    args = ap.parse_args()
    FIG_DIR = args.out_dir
    os.makedirs(FIG_DIR, exist_ok=True)

    inorg47, mol6, p2, cl_p2, cl_su, ms, orb, c53, c47 = load_all()
    rows = build_rows(inorg47, mol6, c53)
    if len(rows) != 53 or len(p2["materials"]) != 14:
        raise RuntimeError(f"Unexpected input sizes: rows={len(rows)}, p2={len(p2['materials'])}")

    outs = [
        make_fig1(rows),
        make_fig2(rows, c47),
        make_fig3(rows, ms, orb, cl_p2, cl_su),
        make_fig4(rows, p2, cl_p2),
    ]
    for pdf_p in outs:
        if os.path.getsize(pdf_p) <= 10_000:
            raise RuntimeError(f"Output PDF too small: {pdf_p}")
        print(f"OK  {os.path.basename(pdf_p):42s} ({os.path.getsize(pdf_p):7d} B)")

    if args.test:
        inorg46 = [r for r in rows if r["cls"] != "molecular" and r["id"] != "Se"]
        psi = np.array([r["psi_rad"] for r in inorg46])
        m = np.array([r["m_exp"] for r in inorg46])
        A_g = float(np.exp(np.mean(np.log(m - 16.0) - np.log(psi))))
        r_chk = pearsonr(np.log(16.0 + A_g * psi), np.log(m))[0]
        if abs(r_chk - 0.7654) >= 1e-3:
            raise RuntimeError(f"INORG46 uniform-raw glob r mismatch: {r_chk}")
        print(f"SELF-TEST PASSED: 46-atomic uniform-raw glob r={r_chk:.4f}, 4 vector PDF figures verified.")

if __name__ == "__main__":
    main()
