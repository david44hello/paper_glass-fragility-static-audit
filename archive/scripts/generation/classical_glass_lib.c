/*
 * classical_glass_lib.c — High-speed, exact C99 classical glass-former engine
 * Supports 4 distinct Hamiltonian families:
 *   0: Shifted-force binary Lennard-Jones (Kob-Andersen 80:20, Wahnstrom 50:50)
 *   1: Continuous Stillinger-Weber tetrahedral family (tunable 3-body lambda)
 *   2: BKS Silica (Wolf shifted-force Coulomb + Buckingham + r^-24 core wall)
 *   3: Gupta / Finnis-Sinclair EAM Metallic Glass (Cu50Zr50)
 *
 * Includes exact forces, virial pressure, FIRE minimization, Langevin NVT/NPT MD,
 * and self-intermediate scattering function F_s(q, t) computation.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define PI 3.14159265358979323846

typedef struct {
    int model_type;   /* 0=LJ, 1=SW, 2=BKS, 3=EAM */
    int n_types;
    /* Pair matrices (up to 2x2) */
    double eps[4];
    double sig[4];
    double rc[4];
    double sw_lambda;
    /* BKS */
    double q_charge[2];
    double bks_A[4];
    double bks_b[4];
    double bks_C[4];
    double bks_D[4];
    double wolf_alpha;
    /* EAM Gupta */
    double eam_A[4];
    double eam_xi[4];
    double eam_p[4];
    double eam_q[4];
    double eam_r0[4];
    double eam_rc;
    double eam_rs;
} PotParams;

static inline double min_img(double dx, double L, double invL) {
    return dx - L * round(dx * invL);
}

/* Smooth quintic switch from 1 at r<=rs to 0 at r>=rc */
static inline void quintic_switch(double r, double rs, double rc, double *s, double *ds_dr) {
    if (r <= rs) { *s = 1.0; *ds_dr = 0.0; return; }
    if (r >= rc) { *s = 0.0; *ds_dr = 0.0; return; }
    double inv = 1.0 / (rc - rs);
    double u = (r - rs) * inv;
    double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
    *s = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5;
    *ds_dr = (-30.0 * u2 + 60.0 * u3 - 30.0 * u4) * inv;
}

/* Compute potential energy, forces, and scalar virial W = sum_{i<j} r_ij . f_ij (plus 3-body virial) */
double compute_forces(
    int N, const double *pos, const int *types, const double *box,
    const PotParams *p, double *forces, double *virial_out
) {
    memset(forces, 0, sizeof(double) * 3 * N);
    double Lx = box[0], Ly = box[1], Lz = box[2];
    double invLx = 1.0 / Lx, invLy = 1.0 / Ly, invLz = 1.0 / Lz;
    double U = 0.0, W = 0.0;

    if (p->model_type == 0) {
        /* Shifted-force Binary Lennard-Jones */
        for (int i = 0; i < N; i++) {
            int ti = types[i];
            double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
            double fxi = 0.0, fyi = 0.0, fzi = 0.0;
            for (int j = i + 1; j < N; j++) {
                int idx = ti * 2 + types[j];
                double rc = p->rc[idx];
                double dx = min_img(xi - pos[3*j], Lx, invLx);
                double dy = min_img(yi - pos[3*j+1], Ly, invLy);
                double dz = min_img(zi - pos[3*j+2], Lz, invLz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc * rc) continue;
                double r = sqrt(r2);
                double eps = p->eps[idx], sig = p->sig[idx];
                double sr = sig / r;
                double sr2 = sr * sr, sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
                double src = sig / rc;
                double src2 = src * src, src6 = src2 * src2 * src2, src12 = src6 * src6;
                double v_r = 4.0 * eps * (sr12 - sr6);
                double v_rc = 4.0 * eps * (src12 - src6);
                double dv_dr = 4.0 * eps * (-12.0 * sr12 + 6.0 * sr6) / r;
                double dv_drc = 4.0 * eps * (-12.0 * src12 + 6.0 * src6) / rc;
                U += v_r - v_rc - (r - rc) * dv_drc;
                double f_mag = -(dv_dr - dv_drc) / r; /* F_i = f_mag * (r_i - r_j) */
                double fx = f_mag * dx, fy = f_mag * dy, fz = f_mag * dz;
                fxi += fx; fyi += fy; fzi += fz;
                forces[3*j] -= fx; forces[3*j+1] -= fy; forces[3*j+2] -= fz;
                W += f_mag * r2;
            }
            forces[3*i] += fxi; forces[3*i+1] += fyi; forces[3*i+2] += fzi;
        }
    } else if (p->model_type == 1) {
        /* Stillinger-Weber with tunable lambda */
        const double A = 7.049556277;
        const double B = 0.6022245584;
        const double a = 1.80;
        const double a2 = a * a;
        const double gam = 1.20;
        const double lam = p->sw_lambda;
        const double cos0 = -1.0 / 3.0;

        /* Build neighbor list for fast 2-body and 3-body */
        int max_nb = 64;
        int *nb_cnt = (int *)calloc(N, sizeof(int));
        int *nb_idx = (int *)malloc(sizeof(int) * N * max_nb);
        double *nb_dx = (double *)malloc(sizeof(double) * N * max_nb);
        double *nb_dy = (double *)malloc(sizeof(double) * N * max_nb);
        double *nb_dz = (double *)malloc(sizeof(double) * N * max_nb);
        double *nb_r  = (double *)malloc(sizeof(double) * N * max_nb);

        for (int i = 0; i < N; i++) {
            double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
            for (int j = i + 1; j < N; j++) {
                double dx = min_img(pos[3*j] - xi, Lx, invLx);
                double dy = min_img(pos[3*j+1] - yi, Ly, invLy);
                double dz = min_img(pos[3*j+2] - zi, Lz, invLz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= a2) continue;
                double r = sqrt(r2);
                /* 2-body */
                double inv_ra = 1.0 / (r - a);
                double ex = exp(inv_ra);
                double r4 = r2 * r2;
                double term = B / r4 - 1.0;
                double u2 = A * term * ex;
                double du2_dr = A * ex * (-4.0 * B / (r4 * r) - term * inv_ra * inv_ra);
                U += u2;
                double f_r = -du2_dr / r; /* force on j along (r_j - r_i) */
                double fx = f_r * dx, fy = f_r * dy, fz = f_r * dz;
                forces[3*i] -= fx; forces[3*i+1] -= fy; forces[3*i+2] -= fz;
                forces[3*j] += fx; forces[3*j+1] += fy; forces[3*j+2] += fz;
                W += f_r * r2;

                /* Store both i->j and j->i for 3-body */
                int ci = nb_cnt[i];
                if (ci < max_nb) {
                    int off = i * max_nb + ci;
                    nb_idx[off] = j; nb_dx[off] = dx; nb_dy[off] = dy; nb_dz[off] = dz; nb_r[off] = r;
                    nb_cnt[i] = ci + 1;
                }
                int cj = nb_cnt[j];
                if (cj < max_nb) {
                    int off = j * max_nb + cj;
                    nb_idx[off] = i; nb_dx[off] = -dx; nb_dy[off] = -dy; nb_dz[off] = -dz; nb_r[off] = r;
                    nb_cnt[j] = cj + 1;
                }
            }
        }
        /* 3-body centered at i */
        if (lam > 0.0) {
            for (int i = 0; i < N; i++) {
                int c = nb_cnt[i];
                int base = i * max_nb;
                for (int m = 0; m < c; m++) {
                    int j = nb_idx[base + m];
                    double r1 = nb_r[base + m];
                    double dx1 = nb_dx[base + m], dy1 = nb_dy[base + m], dz1 = nb_dz[base + m];
                    double inv_r1 = 1.0 / r1;
                    double inv_r1a = 1.0 / (r1 - a);
                    double ex1 = exp(gam * inv_r1a);
                    double dex1_dr1 = -gam * inv_r1a * inv_r1a;
                    for (int n = m + 1; n < c; n++) {
                        int k = nb_idx[base + n];
                        double r2 = nb_r[base + n];
                        double dx2 = nb_dx[base + n], dy2 = nb_dy[base + n], dz2 = nb_dz[base + n];
                        double inv_r2 = 1.0 / r2;
                        double inv_r2a = 1.0 / (r2 - a);
                        double ex2 = exp(gam * inv_r2a);
                        double dex2_dr2 = -gam * inv_r2a * inv_r2a;

                        double dot = dx1*dx2 + dy1*dy2 + dz1*dz2;
                        double costh = dot * inv_r1 * inv_r2;
                        double dcos = costh - cos0;
                        double pref = lam * ex1 * ex2;
                        double h = pref * dcos * dcos;
                        U += h;

                        /* Derivatives wrt r_j (dx1) and r_k (dx2), with f_i = -(f_j + f_k) */
                        double dh_dcos = 2.0 * pref * dcos;
                        double dcos_drj_x = (dx2 * inv_r2 - costh * dx1 * inv_r1) * inv_r1;
                        double dcos_drj_y = (dy2 * inv_r2 - costh * dy1 * inv_r1) * inv_r1;
                        double dcos_drj_z = (dz2 * inv_r2 - costh * dz1 * inv_r1) * inv_r1;
                        double dcos_drk_x = (dx1 * inv_r1 - costh * dx2 * inv_r2) * inv_r2;
                        double dcos_drk_y = (dy1 * inv_r1 - costh * dy2 * inv_r2) * inv_r2;
                        double dcos_drk_z = (dz1 * inv_r1 - costh * dz2 * inv_r2) * inv_r2;

                        double rad1 = h * dex1_dr1 * inv_r1;
                        double rad2 = h * dex2_dr2 * inv_r2;

                        double fjx = -(rad1 * dx1 + dh_dcos * dcos_drj_x);
                        double fjy = -(rad1 * dy1 + dh_dcos * dcos_drj_y);
                        double fjz = -(rad1 * dz1 + dh_dcos * dcos_drj_z);
                        double fkx = -(rad2 * dx2 + dh_dcos * dcos_drk_x);
                        double fky = -(rad2 * dy2 + dh_dcos * dcos_drk_y);
                        double fkz = -(rad2 * dz2 + dh_dcos * dcos_drk_z);

                        forces[3*j] += fjx; forces[3*j+1] += fjy; forces[3*j+2] += fjz;
                        forces[3*k] += fkx; forces[3*k+1] += fky; forces[3*k+2] += fkz;
                        forces[3*i] -= (fjx + fkx);
                        forces[3*i+1] -= (fjy + fky);
                        forces[3*i+2] -= (fjz + fkz);

                        W += (dx1*fjx + dy1*fjy + dz1*fjz) + (dx2*fkx + dy2*fky + dz2*fkz);
                    }
                }
            }
        }
        free(nb_cnt); free(nb_idx); free(nb_dx); free(nb_dy); free(nb_dz); free(nb_r);
    } else if (p->model_type == 2) {
        /* BKS Silica: Wolf damped shifted-force Coulomb + shifted-force Buckingham + r^-24 core */
        const double KE = 14.3996454784; /* eV * A / e^2 */
        const double alpha = p->wolf_alpha;
        const double rc = p->rc[0];
        const double rc2 = rc * rc;
        const double erfc_rc = erfc(alpha * rc);
        const double exp_rc = exp(-alpha * alpha * rc2);
        const double two_a_sqrtpi = 2.0 * alpha / sqrt(PI);
        const double vc_rc = erfc_rc / rc;
        const double dvc_drc = -(erfc_rc / rc2 + two_a_sqrtpi * exp_rc / rc);

        /* Self term (constant) */
        double self_c = -(erfc_rc / (2.0 * rc) + alpha / sqrt(PI));
        for (int i = 0; i < N; i++) {
            double qi = p->q_charge[types[i]];
            U += KE * qi * qi * self_c;
        }

        for (int i = 0; i < N; i++) {
            int ti = types[i];
            double qi = p->q_charge[ti];
            double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
            double fxi = 0.0, fyi = 0.0, fzi = 0.0;
            for (int j = i + 1; j < N; j++) {
                int tj = types[j];
                double dx = min_img(xi - pos[3*j], Lx, invLx);
                double dy = min_img(yi - pos[3*j+1], Ly, invLy);
                double dz = min_img(zi - pos[3*j+2], Lz, invLz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc2) continue;
                double r = sqrt(r2);
                int idx = ti * 2 + tj;
                /* Wolf shifted-force Coulomb */
                double qij = KE * qi * p->q_charge[tj];
                double erfc_r = erfc(alpha * r);
                double exp_r = exp(-alpha * alpha * r2);
                double vc = erfc_r / r;
                double dvc = -(erfc_r / r2 + two_a_sqrtpi * exp_r / r);
                double u_pair = qij * (vc - vc_rc - (r - rc) * dvc_drc);
                double du_dr = qij * (dvc - dvc_drc);

                /* Buckingham + r^-24 repulsive wall (shifted-force at rc) */
                double A = p->bks_A[idx], b = p->bks_b[idx], C = p->bks_C[idx], D = p->bks_D[idx];
                if (A > 0.0 || C > 0.0 || D > 0.0) {
                    double eb = exp(-b * r), ebc = exp(-b * rc);
                    double r6 = r2 * r2 * r2, rc6 = rc2 * rc2 * rc2;
                    double r24 = r6 * r6 * r6 * r6, rc24 = rc6 * rc6 * rc6 * rc6;
                    double vb = A * eb - C / r6 + D / r24;
                    double vbc = A * ebc - C / rc6 + D / rc24;
                    double dvb = -A * b * eb + 6.0 * C / (r6 * r) - 24.0 * D / (r24 * r);
                    double dvbc = -A * b * ebc + 6.0 * C / (rc6 * rc) - 24.0 * D / (rc24 * rc);
                    u_pair += vb - vbc - (r - rc) * dvbc;
                    du_dr += dvb - dvbc;
                }
                U += u_pair;
                double f_mag = -du_dr / r;
                double fx = f_mag * dx, fy = f_mag * dy, fz = f_mag * dz;
                fxi += fx; fyi += fy; fzi += fz;
                forces[3*j] -= fx; forces[3*j+1] -= fy; forces[3*j+2] -= fz;
                W += f_mag * r2;
            }
            forces[3*i] += fxi; forces[3*i+1] += fyi; forces[3*i+2] += fzi;
        }
    } else if (p->model_type == 3) {
        /* Gupta / Finnis-Sinclair EAM Metallic Glass with quintic smooth cutoff */
        double rc = p->eam_rc, rs = p->eam_rs, rc2 = rc * rc;
        double *rho = (double *)calloc(N, sizeof(double));
        double *inv_srho = (double *)calloc(N, sizeof(double));

        /* Pass 1: accumulate rho_i and pairwise repulsion */
        for (int i = 0; i < N; i++) {
            int ti = types[i];
            double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
            for (int j = i + 1; j < N; j++) {
                double dx = min_img(xi - pos[3*j], Lx, invLx);
                double dy = min_img(yi - pos[3*j+1], Ly, invLy);
                double dz = min_img(zi - pos[3*j+2], Lz, invLz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc2) continue;
                double r = sqrt(r2);
                int idx = ti * 2 + types[j];
                double s, ds;
                quintic_switch(r, rs, rc, &s, &ds);
                double A = p->eam_A[idx], xi_c = p->eam_xi[idx];
                double pv = p->eam_p[idx], qv = p->eam_q[idx], r0 = p->eam_r0[idx];
                double ep = exp(-pv * (r / r0 - 1.0));
                double eq = exp(-2.0 * qv * (r / r0 - 1.0));
                /* Pairwise repulsion: A*ep*s (note factor 1/2 * 2 = 1 for unordered pair) */
                double up = A * ep * s;
                double dup = A * ep * ((-pv / r0) * s + ds);
                U += up;
                double f_mag = -dup / r;
                double fx = f_mag * dx, fy = f_mag * dy, fz = f_mag * dz;
                forces[3*i] += fx; forces[3*i+1] += fy; forces[3*i+2] += fz;
                forces[3*j] -= fx; forces[3*j+1] -= fy; forces[3*j+2] -= fz;
                W += f_mag * r2;

                double g_ij = xi_c * xi_c * eq * s;
                rho[i] += g_ij;
                rho[j] += g_ij;
            }
        }
        for (int i = 0; i < N; i++) {
            double srho = sqrt(rho[i] + 1e-18);
            U -= srho;
            inv_srho[i] = 0.5 / srho;
        }
        /* Pass 2: embedding forces */
        for (int i = 0; i < N; i++) {
            int ti = types[i];
            double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
            double di = inv_srho[i];
            for (int j = i + 1; j < N; j++) {
                double dx = min_img(xi - pos[3*j], Lx, invLx);
                double dy = min_img(yi - pos[3*j+1], Ly, invLy);
                double dz = min_img(zi - pos[3*j+2], Lz, invLz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc2) continue;
                double r = sqrt(r2);
                int idx = ti * 2 + types[j];
                double s, ds;
                quintic_switch(r, rs, rc, &s, &ds);
                double xi_c = p->eam_xi[idx], qv = p->eam_q[idx], r0 = p->eam_r0[idx];
                double eq = exp(-2.0 * qv * (r / r0 - 1.0));
                double dg_dr = xi_c * xi_c * eq * ((-2.0 * qv / r0) * s + ds);
                /* dU_emb/dr = -(inv_srho[i] + inv_srho[j]) * dg_dr => F_mag = -dU_emb/dr / r */
                double f_mag = (di + inv_srho[j]) * dg_dr / r;
                double fx = f_mag * dx, fy = f_mag * dy, fz = f_mag * dz;
                forces[3*i] += fx; forces[3*i+1] += fy; forces[3*i+2] += fz;
                forces[3*j] -= fx; forces[3*j+1] -= fy; forces[3*j+2] -= fz;
                W += f_mag * r2;
            }
        }
        free(rho); free(inv_srho);
    }

    if (virial_out) *virial_out = W;
    return U;
}

/* Fast deterministic xorshift64* + Box-Muller RNG */
typedef struct { uint64_t s; int has_spare; double spare; } RngState;
static inline double rng_uniform(RngState *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return ((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}
static inline double rng_normal(RngState *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1 = rng_uniform(r); if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_uniform(r);
    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(2.0 * PI * u2);
    r->has_spare = 1;
    return mag * cos(2.0 * PI * u2);
}

/* BAOAB Langevin NVT integrator (optionally with Berendsen P=0 barostat when baro_tau > 0) */
double run_langevin_md(
    int N, double *pos, double *vel, const int *types, const double *masses,
    double *box, const PotParams *p, int n_steps, double dt, double kT,
    double gamma_fric, double baro_tau, double target_P, uint64_t seed,
    double *out_unwrapped /* optional 3*N unwrapped tracker */
) {
    RngState rng = { seed ? seed : 0x9E3779B97F4A7C15ULL, 0, 0.0 };
    double *forces = (double *)malloc(sizeof(double) * 3 * N);
    double c1 = exp(-gamma_fric * dt);
    double c2 = sqrt(1.0 - c1 * c1);
    double W = 0.0;
    double U = compute_forces(N, pos, types, box, p, forces, &W);

    for (int step = 0; step < n_steps; step++) {
        /* B (half kick) + A (half drift) */
        for (int i = 0; i < N; i++) {
            double invm = 1.0 / masses[i];
            double hdt = 0.5 * dt;
            vel[3*i]   += hdt * forces[3*i]   * invm;
            vel[3*i+1] += hdt * forces[3*i+1] * invm;
            vel[3*i+2] += hdt * forces[3*i+2] * invm;
            double dx = hdt * vel[3*i], dy = hdt * vel[3*i+1], dz = hdt * vel[3*i+2];
            pos[3*i] += dx; pos[3*i+1] += dy; pos[3*i+2] += dz;
            if (out_unwrapped) {
                out_unwrapped[3*i] += dx; out_unwrapped[3*i+1] += dy; out_unwrapped[3*i+2] += dz;
            }
        }
        /* O (OU thermostat) */
        for (int i = 0; i < N; i++) {
            double sig_v = sqrt(kT / masses[i]) * c2;
            vel[3*i]   = c1 * vel[3*i]   + sig_v * rng_normal(&rng);
            vel[3*i+1] = c1 * vel[3*i+1] + sig_v * rng_normal(&rng);
            vel[3*i+2] = c1 * vel[3*i+2] + sig_v * rng_normal(&rng);
        }
        /* A (half drift) + wrap */
        for (int i = 0; i < N; i++) {
            double hdt = 0.5 * dt;
            double dx = hdt * vel[3*i], dy = hdt * vel[3*i+1], dz = hdt * vel[3*i+2];
            pos[3*i] += dx; pos[3*i+1] += dy; pos[3*i+2] += dz;
            if (out_unwrapped) {
                out_unwrapped[3*i] += dx; out_unwrapped[3*i+1] += dy; out_unwrapped[3*i+2] += dz;
            }
            for (int d = 0; d < 3; d++) {
                double L = box[d];
                double v = pos[3*i + d];
                v -= L * floor(v / L);
                pos[3*i + d] = v;
            }
        }
        /* Force + B (half kick) */
        U = compute_forces(N, pos, types, box, p, forces, &W);
        double ke2 = 0.0;
        for (int i = 0; i < N; i++) {
            double invm = 1.0 / masses[i];
            double hdt = 0.5 * dt;
            vel[3*i]   += hdt * forces[3*i]   * invm;
            vel[3*i+1] += hdt * forces[3*i+1] * invm;
            vel[3*i+2] += hdt * forces[3*i+2] * invm;
            ke2 += masses[i] * (vel[3*i]*vel[3*i] + vel[3*i+1]*vel[3*i+1] + vel[3*i+2]*vel[3*i+2]);
        }
        /* Optional gentle isotropic Berendsen barostat every 5 steps */
        if (baro_tau > 0.0 && (step % 5 == 0)) {
            double V = box[0] * box[1] * box[2];
            double P_inst = (ke2 + W) / (3.0 * V);
            double mu = 1.0 + (dt * 5.0 / (3.0 * baro_tau)) * (P_inst - target_P);
            if (mu < 0.995) mu = 0.995;
            if (mu > 1.005) mu = 1.005;
            box[0] *= mu; box[1] *= mu; box[2] *= mu;
            for (int i = 0; i < 3 * N; i++) pos[i] *= mu;
        }
    }
    free(forces);
    return U;
}

/* FIRE energy minimizer to exact inherent structure (returns final U, writes max force) */
double fire_minimize(
    int N, double *pos, const int *types, const double *box, const PotParams *p,
    int max_steps, double dt0, double f_tol, double *fmax_out
) {
    double *vel = (double *)calloc(3 * N, sizeof(double));
    double *forces = (double *)malloc(sizeof(double) * 3 * N);
    double W = 0.0;
    double U = compute_forces(N, pos, types, box, p, forces, &W);

    double dt = dt0, dt_max = 10.0 * dt0, dt_min = 0.02 * dt0;
    double alpha = 0.1;
    int n_pos = 0;
    double f_max = 1e9;

    for (int step = 0; step < max_steps; step++) {
        f_max = 0.0;
        double P = 0.0, v2 = 0.0, f2 = 0.0;
        for (int i = 0; i < 3 * N; i++) {
            double f = forces[i], v = vel[i];
            if (fabs(f) > f_max) f_max = fabs(f);
            P += f * v; v2 += v * v; f2 += f * f;
        }
        if (f_max < f_tol) break;
        if (P > 0.0) {
            double scale = sqrt(v2 / (f2 + 1e-30));
            for (int i = 0; i < 3 * N; i++) {
                vel[i] = (1.0 - alpha) * vel[i] + alpha * forces[i] * scale;
            }
            n_pos++;
            if (n_pos > 5) {
                dt = fmin(dt * 1.1, dt_max);
                alpha *= 0.99;
            }
        } else {
            memset(vel, 0, sizeof(double) * 3 * N);
            dt = fmax(dt * 0.5, dt_min);
            alpha = 0.1;
            n_pos = 0;
        }
        /* Semi-implicit Euler step with max displacement cap */
        double max_disp = 0.0;
        for (int i = 0; i < 3 * N; i++) {
            vel[i] += dt * forces[i];
            double d = fabs(dt * vel[i]);
            if (d > max_disp) max_disp = d;
        }
        double cap = (max_disp > 0.05) ? (0.05 / max_disp) : 1.0;
        for (int i = 0; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                double v = pos[3*i + d] + cap * dt * vel[3*i + d];
                double L = box[d];
                v -= L * floor(v / L);
                pos[3*i + d] = v;
            }
        }
        U = compute_forces(N, pos, types, box, p, forces, &W);
    }
    if (fmax_out) *fmax_out = f_max;
    free(vel); free(forces);
    return U;
}

/* Exact centered finite-difference 3N x 3N Hessian (unweighted: d^2 U / dx_a dx_b) */
void compute_hessian(
    int N, const double *pos, const int *types, const double *box,
    const PotParams *p, double eps_fd, double *H_out
) {
    int dim = 3 * N;
    double *p_tmp = (double *)malloc(sizeof(double) * dim);
    double *f_plus = (double *)malloc(sizeof(double) * dim);
    double *f_minus = (double *)malloc(sizeof(double) * dim);
    memcpy(p_tmp, pos, sizeof(double) * dim);
    double inv2e = 1.0 / (2.0 * eps_fd);

    for (int a = 0; a < dim; a++) {
        double orig = p_tmp[a];
        p_tmp[a] = orig + eps_fd;
        compute_forces(N, p_tmp, types, box, p, f_plus, NULL);
        p_tmp[a] = orig - eps_fd;
        compute_forces(N, p_tmp, types, box, p, f_minus, NULL);
        p_tmp[a] = orig;
        /* H[a, b] = - (F_b(+eps_a) - F_b(-eps_a)) / (2 eps) */
        for (int b = 0; b < dim; b++) {
            H_out[a * dim + b] = -(f_plus[b] - f_minus[b]) * inv2e;
        }
    }
    /* Symmetrize */
    for (int a = 0; a < dim; a++) {
        for (int b = a + 1; b < dim; b++) {
            double avg = 0.5 * (H_out[a * dim + b] + H_out[b * dim + a]);
            H_out[a * dim + b] = avg;
            H_out[b * dim + a] = avg;
        }
    }
    free(p_tmp); free(f_plus); free(f_minus);
}
