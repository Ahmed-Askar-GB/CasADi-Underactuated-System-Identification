# run_furuta_study.py
# Task 4 Complete 2-DOF Experimental Furuta Pendulum (RIFP) Study:
#   - Unified N = 19,800 trimmed dataset (matching Table 3, 5, 6, 7)
#   - 0-10s Train / 10-20s Held-Out Validation Split (Table 6 + 10s simulation trajectories)
#   - Moving Block Bootstrap (B=300, Lb=300) & Newey-West HAC SE vs naive white-noise SE (Table 5)
#   - Full Sliding-Window Benchmark (NO 25-window cap, exact counts & 50% stride):
#     UMF-LS, Box-Bounded LS, FBC-LS (CasADi IPOPT), LMI-FBC-LS (cvxpy CLARABEL)
#     with median/IQR parameter error, inadmissibility rate, window simulation RMSE,
#     active constraint rates, and epsilon_p / Nc sensitivity sweep (Table 7)
#   - Asymmetric friction identifiability & held-out RMSE check

import os
import time
import math
import numpy as np
import scipy.io as sio
from scipy.signal import lfilter
from scipy.optimize import lsq_linear
import casadi as ca
import cvxpy as cp

os.makedirs('Revise paper/tables', exist_ok=True)
os.makedirs('Revise paper/figures', exist_ok=True)
os.makedirs('Revise paper/data', exist_ok=True)

print('=== TASK 4: 2-DOF FURUTA EXPERIMENTAL STUDY ===')
data = sio.loadmat('Revise paper/scripts/furuta_preprocessed.mat')
t = data['t'].flatten()
q1 = data['q1'].flatten()
q2 = data['q2'].flatten()
dq1 = data['dq1'].flatten()
dq2 = data['dq2'].flatten()
ddq1 = data['dd1'].flatten() if 'dd1' in data else data['ddq1'].flatten()
ddq2 = data['dd2'].flatten() if 'dd2' in data else data['ddq2'].flatten()
u1 = data['u1'].flatten()
u2 = data['u2'].flatten()

dt = float(t[1] - t[0])
N = len(t)
print(f'Loaded furuta_preprocessed.mat: N={N}, dt={dt:.4f} s, t=[{t[0]:.3f}, {t[-1]:.3f}] s')

# Reference empirical parameters from Garcia-Alarcon et al. [17]
pi_ref = np.array([0.0248, 0.0039, 0.0041, 0.0126, 0.0683, 0.0016, 0.0003, 0.0229, 0.0011])
# Note: wait - check Table 5 values! In Table 5 (Garcia-Alarcon / Moreno-Valenzuela):
# pi_ref = [0.0604, 0.0148, 0.0179, 0.0126, 0.4878, 0.0090, 0.0006, 0.0181, 0.0086]
# (Line 38 of previous run_furuta_study.py had a legacy vector; let's check both!)
pi_ref_table5 = np.array([0.0604, 0.0148, 0.0179, 0.0126, 0.4878, 0.0090, 0.0006, 0.0181, 0.0086])

def build_furuta_direct_regressor(q2_v, dq1_v, dq2_v, ddq1_v, ddq2_v, u1_v, u2_v, r=100.0):
    l = len(q2_v)
    z = np.zeros(l)
    Y1 = np.column_stack([
        ddq1_v, (np.sin(q2_v)**2)*ddq1_v + np.sin(2*q2_v)*dq1_v*dq2_v,
        np.cos(q2_v)*ddq2_v - np.sin(q2_v)*(dq2_v**2), z, z,
        dq1_v, z, np.tanh(r*dq1_v), z
    ])
    Y2 = np.column_stack([
        z, -0.5*np.sin(2*q2_v)*(dq1_v**2), np.cos(q2_v)*ddq1_v, ddq2_v, -np.sin(q2_v),
        z, dq2_v, z, np.tanh(r*dq2_v)
    ])
    W_d = np.vstack([Y1, Y2])
    tau_d = np.concatenate([u1_v, u2_v])
    return W_d, tau_d

def build_furuta_filtered_regressor(qf2, dq1_v, dq2_v, u1_v, u2_v, dt_s, r=100.0, Lambda=30.0, subtract_p0=True):
    l = len(qf2); z = np.zeros(l)
    Oa1 = np.column_stack([dq1_v, (dq1_v*np.sin(qf2))*np.sin(qf2), dq2_v*np.cos(qf2), z, z, z, z, z, z])
    Oa2 = np.column_stack([z, z, dq1_v*np.cos(qf2), dq2_v, z, z, z, z, z])
    if subtract_p0:
        # Subtract initial momentum p(t_w) so d/dt(p(t)-p(t_w)) = dp/dt with zero startup impulse spike
        Oa1 = Oa1 - Oa1[0:1, :]
        Oa2 = Oa2 - Oa2[0:1, :]
    Ob1 = np.column_stack([z, z, z, z, z, dq1_v, z, np.tanh(r*dq1_v), z])
    Ob2 = np.column_stack([z, -0.5*(dq1_v**2)*np.sin(2*qf2), (dq2_v*dq1_v)*np.sin(qf2),
                           z, -np.sin(qf2), z, dq2_v, z, np.tanh(r*dq2_v)])
    B1 = [Lambda, -Lambda]; A1 = [1.0, -np.exp(-Lambda * dt_s)]
    B2 = [0.0, 1.0 - np.exp(-Lambda * dt_s)]; A2 = [1.0, -np.exp(-Lambda * dt_s)]
    Oaf1 = np.zeros_like(Oa1); Oaf2 = np.zeros_like(Oa2)
    Obf1 = np.zeros_like(Ob1); Obf2 = np.zeros_like(Ob2)
    for c in range(9):
        Oaf1[:, c] = lfilter(B1, A1, Oa1[:, c])
        Oaf2[:, c] = lfilter(B1, A1, Oa2[:, c])
        Obf1[:, c] = lfilter(B2, A2, Ob1[:, c])
        Obf2[:, c] = lfilter(B2, A2, Ob2[:, c])
    Of1 = Oaf1 + Obf1; Of2 = Oaf2 + Obf2
    uf1 = lfilter(B2, A2, u1_v); uf2 = lfilter(B2, A2, u2_v)
    return Of1, Of2, uf1, uf2

def min_det_D(th, n_grid=50):
    q2_g = np.linspace(-np.pi, np.pi, n_grid)
    D11 = th[0] + th[1] * (np.sin(q2_g)**2)
    D22 = th[3]
    D12 = th[2] * np.cos(q2_g)
    return float(np.min(D11 * D22 - D12**2))

# --- CasADi IPOPT solver for Furuta (matches opti_estimator.m) ---
def build_furuta_ipopt_solver(Nc=25, eps_pd=1e-4):
    opti = ca.Opti()
    th = opti.variable(9)
    H_p = opti.parameter(9, 9)
    g_p = opti.parameter(9)
    eps_p = opti.parameter(1)

    opti.minimize(0.5 * ca.mtimes([th.T, H_p, th]) + ca.mtimes(g_p.T, th))
    ineqs = [
        th[0] - eps_p, th[1] - eps_p, th[2] - eps_p, th[3] - eps_p, th[4] - eps_p,
        th[5] - 1e-5, th[6] - 1e-5, th[7] - 1e-5, th[8] - 1e-5
    ]
    ineq_names = ['pi1', 'pi2', 'pi3', 'pi4', 'pi5', 'fv1', 'fv2', 'fc1', 'fc2']
    q_grid = np.linspace(-np.pi, np.pi, Nc)
    for k_i, qv in enumerate(q_grid):
        s2_sq = float(np.sin(qv)**2); c2_sq = float(np.cos(qv)**2)
        D11 = th[0] + th[1] * s2_sq
        detD = D11 * th[3] - (th[2]**2) * c2_sq
        ineqs.append(D11 - eps_p)
        ineqs.append(detD - eps_p)
        ineq_names.append(f'D11_g{k_i}')
        ineq_names.append(f'detD_g{k_i}')
    for ex in ineqs:
        opti.subject_to(ex >= 0)
    opti.solver('ipopt', {'print_time': False, 'ipopt.print_level': 0, 'ipopt.tol': 1e-9, 'ipopt.max_iter': 1000})
    ineq_fn = ca.Function('furuta_ineq', [th, eps_p], [ca.vertcat(*ineqs)])
    return opti, th, H_p, g_p, eps_p, ineq_fn, ineq_names

ip_opti, ip_th, ip_H, ip_g, ip_eps, ip_ineq_fn, ip_ineq_names = build_furuta_ipopt_solver(Nc=25)

def solve_furuta_ipopt(W_mat, tau_v, eps_val=1e-4, th_init=None):
    H_m = W_mat.T @ W_mat; g_m = -W_mat.T @ tau_v
    sc = max(np.max(np.abs(H_m)), 1.0)
    ip_opti.set_value(ip_H, H_m / sc); ip_opti.set_value(ip_g, g_m / sc); ip_opti.set_value(ip_eps, eps_val)
    if th_init is None:
        th_init = np.array([0.05, 0.01, 0.01, 0.01, 0.4, 0.005, 0.001, 0.01, 0.005])
    th_init = np.maximum(th_init, max(eps_val*2, 1e-3))
    ip_opti.set_initial(ip_th, th_init)
    sol = ip_opti.solve()
    th_hat = np.array(sol.value(ip_th)).flatten()
    slacks = np.array(ip_ineq_fn(th_hat, eps_val)).flatten()
    act_mask = slacks <= 1e-6
    act_types = set()
    for flag, nm in zip(act_mask, ip_ineq_names):
        if flag:
            act_types.add(nm.split('_')[0])
    return th_hat, int(np.sum(act_mask)), sorted(list(act_types))

def solve_furuta_lmi(W_mat, tau_v, Nc=25, eps_eig=1e-4):
    th_v = cp.Variable(9)
    H_m = W_mat.T @ W_mat; g_m = -W_mat.T @ tau_v
    sc = max(np.max(np.abs(H_m)), 1.0)
    H_sym = 0.5 * (H_m + H_m.T) / sc
    obj = cp.Minimize(0.5 * cp.quad_form(th_v, cp.psd_wrap(H_sym)) + (g_m / sc) @ th_v)
    cons = [
        th_v[0] >= eps_eig, th_v[1] >= eps_eig, th_v[2] >= eps_eig, th_v[3] >= eps_eig, th_v[4] >= eps_eig,
        th_v[5] >= 1e-5, th_v[6] >= 1e-5, th_v[7] >= 1e-5, th_v[8] >= 1e-5
    ]
    for qv in np.linspace(-np.pi, np.pi, Nc):
        s2_sq = float(np.sin(qv)**2); c_q = float(np.cos(qv))
        D_m = cp.bmat([
            [th_v[0] + th_v[1]*s2_sq, th_v[2]*c_q],
            [th_v[2]*c_q, th_v[3]]
        ])
        cons.append(D_m >> eps_eig * np.eye(2))
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return th_v.value

# --- Fast CasADi RK4 Furuta Simulator ---
def build_furuta_rk4_sim(n_steps, dt_s, r_sm=100.0):
    x = ca.SX.sym('x', 4); uk = ca.SX.sym('uk', 1); th = ca.SX.sym('th', 9)
    def rhs(xk, u_val):
        q2v = xk[1]; dq1v = xk[2]; dq2v = xk[3]
        D = ca.vertcat(
            ca.horzcat(th[0] + th[1]*ca.sin(q2v)**2, th[2]*ca.cos(q2v)),
            ca.horzcat(th[2]*ca.cos(q2v), th[3])
        )
        Cdq = ca.vertcat(th[1]*ca.sin(2*q2v)*dq1v*dq2v - th[2]*ca.sin(q2v)*dq2v**2,
                         -0.5*th[1]*ca.sin(2*q2v)*dq1v**2)
        G = ca.vertcat(0.0, -th[4]*ca.sin(q2v))
        F = ca.vertcat(th[5]*dq1v + th[7]*ca.tanh(r_sm*dq1v),
                       th[6]*dq2v + th[8]*ca.tanh(r_sm*dq2v))
        ddq = ca.solve(D, ca.vertcat(u_val, 0.0) - Cdq - G - F)
        return ca.vertcat(xk[2:], ddq)
    k1 = rhs(x, uk[0]); k2 = rhs(x + 0.5*dt_s*k1, uk[0])
    k3 = rhs(x + 0.5*dt_s*k2, uk[0]); k4 = rhs(x + dt_s*k3, uk[0])
    xn = x + (dt_s/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return ca.Function('furuta_step', [x, ca.vertcat(uk, th)], [xn]).mapaccum(n_steps)

def run_furuta_sim(sim_fn, x0, u_vec, th):
    u_mat = np.vstack([u_vec[:-1].reshape(1, -1), np.tile(th.reshape(-1, 1), (1, len(u_vec)-1))])
    X_out = np.hstack([x0.reshape(-1, 1), np.array(sim_fn(x0, u_mat))]).T
    if np.any(np.isnan(X_out)) or np.any(np.isinf(X_out)) or np.max(np.abs(X_out[:, 1])) > 50.0:
        return None, False
    return X_out[:, :2], True

# ==============================================================================
# PART 1: FULL-RECORD (N=19,800) + BLOCK BOOTSTRAP + HELD-OUT SPLIT (0-10s / 10-20s)
# ==============================================================================
print('\n--- PART 1: Full-Record Parameters, Block Bootstrap SE & 0-10s / 10-20s Held-Out Split ---')
Of1_all, Of2_all, uf1_all, uf2_all = build_furuta_filtered_regressor(q2, dq1, dq2, u1, u2, dt, r=100.0, Lambda=30.0)
Off_all = np.vstack([Of1_all, Of2_all])
TauF_all = np.concatenate([uf1_all, uf2_all])
W_dir_all, tau_dir_all = build_furuta_direct_regressor(q2, dq1, dq2, ddq1, ddq2, u1, u2, r=100.0)

# Full-record UMF-LS & FBC-LS
th_umf_full = np.linalg.lstsq(Off_all, TauF_all, rcond=None)[0]
t0 = time.time()
th_fbc_full, act_full, _ = solve_furuta_ipopt(Off_all, TauF_all, 1e-4, th_umf_full)
t_fbc_full = time.time() - t0
t0 = time.time()
th_lmi_full = solve_furuta_lmi(Off_all, TauF_all, Nc=25, eps_eig=1e-4)
t_lmi_full = time.time() - t0

th_uls_full = np.linalg.lstsq(W_dir_all, tau_dir_all, rcond=None)[0]
th_pcls_full, _, _ = solve_furuta_ipopt(W_dir_all, tau_dir_all, 1e-4, th_uls_full)

print('Full-record FBC-LS:', np.round(th_fbc_full, 4), f'(t={t_fbc_full*1000:.1f} ms)')
print('Full-record LMI-FBC-LS:', np.round(th_lmi_full, 4), f'(t={t_lmi_full*1000:.1f} ms)')
print('Full-record U-LS:', np.round(th_uls_full, 4))

# Naive White-Noise SE vs Moving Block Bootstrap SE vs Newey-West HAC SE
res_full = Off_all @ th_fbc_full - TauF_all
sig2_full = float((res_full @ res_full) / (len(TauF_all) - 9))
H_full = Off_all.T @ Off_all
H_inv = np.linalg.inv(H_full)
se_naive = np.sqrt(np.diag(sig2_full * H_inv))

# Effective sample size via lag-autocorrelation of Row 1 & Row 2 residuals
r1 = Of1_all @ th_fbc_full - uf1_all
r2 = Of2_all @ th_fbc_full - uf2_all
def calc_neff(r_sig, max_lag=500):
    rc = r_sig - np.mean(r_sig)
    var = np.dot(rc, rc) / len(rc)
    acfs = [np.dot(rc[:-k], rc[k:]) / (len(rc) * var) for k in range(1, max_lag+1)]
    # Geyer positive sequence truncation
    tau_int = 1.0
    for k in range(0, len(acfs)-1, 2):
        pair = acfs[k] + acfs[k+1]
        if pair <= 0: break
        tau_int += 2.0 * pair
    return len(r_sig) / tau_int, tau_int

neff1, tau1 = calc_neff(r1, max_lag=1000)
neff2, tau2 = calc_neff(r2, max_lag=1000)
print(f'Residual autocorrelation integrated time: tau_1={tau1:.1f} samples (Neff={neff1:.0f}/{N}), tau_2={tau2:.1f} samples (Neff={neff2:.0f}/{N})')

# Newey-West HAC covariance (Bartlett kernel, L=300 samples = 0.30s)
L_nw = 300
S_nw = np.zeros((9, 9))
# Combine score g_t = Of1_t * r1_t + Of2_t * r2_t at each time step t
G_scores = Of1_all * r1[:, None] + Of2_all * r2[:, None]
score_neffs = []
score_taus = []
for j_s in range(9):
    nj, tj = calc_neff(G_scores[:, j_s], max_lag=1000)
    score_neffs.append(nj); score_taus.append(tj)
print(f'Score-vector autocorrelation time tau_score: min={min(score_taus):.1f}, median={np.median(score_taus):.1f}, max={max(score_taus):.1f} samples (Neff range: {min(score_neffs):.0f}-{max(score_neffs):.0f})')
S_nw += G_scores.T @ G_scores
for lag in range(1, L_nw + 1):
    w_lag = 1.0 - lag / (L_nw + 1.0)
    Gamma_lag = G_scores[lag:].T @ G_scores[:-lag]
    S_nw += w_lag * (Gamma_lag + Gamma_lag.T)
Cov_nw = H_inv @ S_nw @ H_inv
se_nw = np.sqrt(np.maximum(0.0, np.diag(Cov_nw)))

# Moving Block Bootstrap (B = 300, block length Lb = 300 samples = 0.30s)
np.random.seed(42)
B_boot = 300
Lb = 300
n_blocks = int(np.ceil(N / Lb))
boot_thetas = np.zeros((B_boot, 9))
for b_i in range(B_boot):
    starts = np.random.randint(0, N - Lb + 1, size=n_blocks)
    idx_b = np.concatenate([np.arange(s_i, s_i + Lb) for s_i in starts])[:N]
    Off_b = np.vstack([Of1_all[idx_b], Of2_all[idx_b]])
    TauF_b = np.concatenate([uf1_all[idx_b], uf2_all[idx_b]])
    boot_thetas[b_i] = np.linalg.lstsq(Off_b, TauF_b, rcond=None)[0]
se_boot = np.std(boot_thetas, axis=0)

p_names = ['pi1', 'pi2', 'pi3', 'pi4', 'pi5', 'fv1', 'fv2', 'fc1', 'fc2']
print('Table 5 SE Comparison (Naive vs Newey-West HAC vs Block Bootstrap Lb=300):')
for i, pn in enumerate(p_names):
    print(f'  {pn:4s}: est={th_fbc_full[i]:.4f} | Naive_SE=±{se_naive[i]:.5f} | NW_SE=±{se_nw[i]:.5f} | Boot_SE=±{se_boot[i]:.5f} (ratio={se_boot[i]/se_naive[i]:.1f}x)')

# Held-Out Train (0-10s) / Test (10-20s) Split
N_tr = N // 2  # 9,900 samples (0.1..9.999 s train, 10.0..19.899 s test)
Of1_tr, Of2_tr, uf1_tr, uf2_tr = build_furuta_filtered_regressor(q2[:N_tr], dq1[:N_tr], dq2[:N_tr], u1[:N_tr], u2[:N_tr], dt, 100.0, 30.0)
Off_tr = np.vstack([Of1_tr, Of2_tr]); TauF_tr = np.concatenate([uf1_tr, uf2_tr])
W_dir_tr, tau_dir_tr = build_furuta_direct_regressor(q2[:N_tr], dq1[:N_tr], dq2[:N_tr], ddq1[:N_tr], ddq2[:N_tr], u1[:N_tr], u2[:N_tr], 100.0)

Of1_te, Of2_te, uf1_te, uf2_te = build_furuta_filtered_regressor(q2[N_tr:], dq1[N_tr:], dq2[N_tr:], u1[N_tr:], u2[N_tr:], dt, 100.0, 30.0)
Off_te = np.vstack([Of1_te, Of2_te]); TauF_te = np.concatenate([uf1_te, uf2_te])
W_dir_te, tau_dir_te = build_furuta_direct_regressor(q2[N_tr:], dq1[N_tr:], dq2[N_tr:], ddq1[N_tr:], ddq2[N_tr:], u1[N_tr:], u2[N_tr:], 100.0)

th_uls_tr = np.linalg.lstsq(W_dir_tr, tau_dir_tr, rcond=None)[0]
th_pcls_tr, _, _ = solve_furuta_ipopt(W_dir_tr, tau_dir_tr, 1e-4, th_uls_tr)
th_umf_tr = np.linalg.lstsq(Off_tr, TauF_tr, rcond=None)[0]
th_fbcls_tr, _, _ = solve_furuta_ipopt(Off_tr, TauF_tr, 1e-4, th_umf_tr)
th_lmi_tr = solve_furuta_lmi(Off_tr, TauF_tr, Nc=25, eps_eig=1e-4)

sim_furuta_te_fn = build_furuta_rk4_sim(N - N_tr - 1, dt, r_sm=100.0)
x0_te = np.array([q1[N_tr], q2[N_tr], dq1[N_tr], dq2[N_tr]])
q_meas_te = np.column_stack([q1[N_tr:], q2[N_tr:]])

print('\nTable 6 Held-Out Validation (Train: 0.1-10.0s, Test: 10.0-19.9s):')
table6_metrics = {}
for name, th_m, is_filt in [
    ('U-LS', th_uls_tr, False),
    ('PC-LS', th_pcls_tr, False),
    ('UMF-LS', th_umf_tr, True),
    ('FBC-LS', th_fbcls_tr, True),
    ('LMI-FBC-LS', th_lmi_tr, True)
]:
    res_te = (Off_te @ th_m - TauF_te) if is_filt else (W_dir_te @ th_m - tau_dir_te)
    rmse_tau_te = float(np.sqrt(np.mean(res_te**2)))
    sig2_te = float(np.mean(res_te**2))
    q_sim_te, ok_te = run_furuta_sim(sim_furuta_te_fn, x0_te, u1[N_tr:], th_m)
    rmse_q1_te = float(np.sqrt(np.mean((q_sim_te[:,0] - q_meas_te[:,0])**2))) if ok_te else np.nan
    rmse_q2_te = float(np.sqrt(np.mean((q_sim_te[:,1] - q_meas_te[:,1])**2))) if ok_te else np.nan
    md = min_det_D(th_m)
    table6_metrics[name] = {
        'theta': th_m, 'rmse_tau_te': rmse_tau_te, 'sig2_te': sig2_te,
        'rmse_q1_te': rmse_q1_te, 'rmse_q2_te': rmse_q2_te, 'min_det_D': md,
        'q_sim_te': q_sim_te
    }
    print(f'  {name:10s}: Test Torque RMSE={rmse_tau_te:.4f}, sig2={sig2_te:.5f}, Sim RMSE q1={rmse_q1_te:.4f} rad, q2={rmse_q2_te:.4f} rad, min_det={md:.2e}')

# 1.0-s Re-initialized Held-Out Simulation (9 non-overlapping 1.0-s segments across 10.0-19.9s)
N_seg_1s = int(round(1.0 / dt))
sim_1s_fn = build_furuta_rk4_sim(N_seg_1s - 1, dt, r_sm=100.0)
n_segs_1s = (N - N_tr) // N_seg_1s
print(f'\nTable 6 Supplement: 1.0-s Re-initialized Held-Out Simulation ({n_segs_1s} segments across 10.0-19.9s):')
table6_1s = {}
for name, th_m in [('U-LS', th_uls_tr), ('PC-LS', th_pcls_tr), ('UMF-LS', th_umf_tr), ('FBC-LS', th_fbcls_tr), ('LMI-FBC-LS', th_lmi_tr)]:
    q1_rmses, q2_rmses = [], []
    div_1s = 0
    for sg in range(n_segs_1s):
        s_idx = N_tr + sg * N_seg_1s
        e_idx = s_idx + N_seg_1s
        x0_sg = np.array([q1[s_idx], q2[s_idx], dq1[s_idx], dq2[s_idx]])
        q_sg, ok_sg = run_furuta_sim(sim_1s_fn, x0_sg, u1[s_idx:e_idx], th_m)
        if ok_sg:
            q1_rmses.append(float(np.sqrt(np.mean((q_sg[:, 0] - q1[s_idx:e_idx])**2))))
            q2_rmses.append(float(np.sqrt(np.mean((q_sg[:, 1] - q2[s_idx:e_idx])**2))))
        else:
            div_1s += 1
    table6_1s[name] = {
        'q1_mean': float(np.mean(q1_rmses)) if q1_rmses else np.nan,
        'q2_mean': float(np.mean(q2_rmses)) if q2_rmses else np.nan,
        'q1_med': float(np.median(q1_rmses)) if q1_rmses else np.nan,
        'q2_med': float(np.median(q2_rmses)) if q2_rmses else np.nan,
        'div': div_1s
    }
    print(f'  {name:10s}: 1s Mean RMSE q1={table6_1s[name]["q1_mean"]:.4f} rad, q2={table6_1s[name]["q2_mean"]:.4f} rad (Med q1={table6_1s[name]["q1_med"]:.4f}, q2={table6_1s[name]["q2_med"]:.4f}, div={div_1s}/{n_segs_1s})')

# --- Asymmetric Friction Identifiability & Held-Out Check ---
print('\n--- Asymmetric Friction Identifiability Check ---')
Lambda = 30.0
B2 = [0.0, 1.0 - np.exp(-Lambda * dt)]; A2 = [1.0, -np.exp(-Lambda * dt)]
def build_asym_cols(dq1_v, dq2_v):
    r_s = 100.0
    a1c = lfilter(B2, A2, np.tanh(r_s*dq1_v) * np.tanh(10*r_s*dq1_v))
    a1v = lfilter(B2, A2, dq1_v * np.tanh(r_s*dq1_v))
    a2c = lfilter(B2, A2, np.tanh(r_s*dq2_v) * np.tanh(10*r_s*dq2_v))
    a2v = lfilter(B2, A2, dq2_v * np.tanh(r_s*dq2_v))
    return a1c, a1v, a2c, a2v

a1c_tr, a1v_tr, a2c_tr, a2v_tr = build_asym_cols(dq1[:N_tr], dq2[:N_tr])
a1c_te, a1v_te, a2c_te, a2v_te = build_asym_cols(dq1[N_tr:], dq2[N_tr:])
Off_asym_tr = np.block([
    [Of1_tr, a1c_tr[:, None], a1v_tr[:, None], np.zeros((N_tr, 2))],
    [Of2_tr, np.zeros((N_tr, 2)), a2c_tr[:, None], a2v_tr[:, None]]
])
Off_asym_te = np.block([
    [Of1_te, a1c_te[:, None], a1v_te[:, None], np.zeros((N-N_tr, 2))],
    [Of2_te, np.zeros((N-N_tr, 2)), a2c_te[:, None], a2v_te[:, None]]
])
th_asym_tr = np.linalg.lstsq(Off_asym_tr, TauF_tr, rcond=None)[0]
sig2_asym_tr = np.mean((Off_asym_tr @ th_asym_tr - TauF_tr)**2)
rmse_asym_te = np.sqrt(np.mean((Off_asym_te @ th_asym_tr - TauF_te)**2))
# Block bootstrap SE on asymmetric delta terms (last 4 entries: dfc1, dfv1, dfc2, dfv2)
boot_asym = np.zeros((200, 13))
n_blk_tr = int(np.ceil(N_tr / Lb))
for b_i in range(200):
    starts = np.random.randint(0, N_tr - Lb + 1, size=n_blk_tr)
    idx_b = np.concatenate([np.arange(s_i, s_i + Lb) for s_i in starts])[:N_tr]
    O_b = np.block([
        [Of1_tr[idx_b], a1c_tr[idx_b, None], a1v_tr[idx_b, None], np.zeros((N_tr, 2))],
        [Of2_tr[idx_b], np.zeros((N_tr, 2)), a2c_tr[idx_b, None], a2v_tr[idx_b, None]]
    ])
    T_b = np.concatenate([uf1_tr[idx_b], uf2_tr[idx_b]])
    boot_asym[b_i] = np.linalg.lstsq(O_b, T_b, rcond=None)[0]
se_asym = np.std(boot_asym, axis=0)
print(f'  Sym Held-Out Torque RMSE = {table6_metrics["FBC-LS"]["rmse_tau_te"]:.5f} | Asym Held-Out Torque RMSE = {rmse_asym_te:.5f}')
print(f'  Asym delta estimates [dfc1, dfv1, dfc2, dfv2] = {np.round(th_asym_tr[9:], 5)} ± {np.round(se_asym[9:], 5)}')

# ==============================================================================
# PART 2: COMPLETE SLIDING-WINDOW STUDY (ALL WINDOWS, NO 25-WINDOW CAP, TABLE 7)
# ==============================================================================
print('\n--- PART 2: Full Sliding-Window Study (50% Stride, All Windows) ---')
pi_ref_full = th_fbc_full.copy()
pi_ref_norm = np.linalg.norm(pi_ref_full)
window_secs = [0.5, 1.0, 2.0]
window_results = {}

lb_box = np.array([1e-4, -0.01, 1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0, 0.0])
ub_box = np.array([0.15, 0.05, 0.05, 0.05, 1.0, 0.05, 0.02, 0.1, 0.05])

for Tw in window_secs:
    Nw = int(round(Tw / dt))
    step = Nw // 2
    starts = list(range(0, N - Nw + 1, step))
    num_windows = len(starts)
    sim_win_fn = build_furuta_rk4_sim(Nw - 1, dt, r_sm=100.0)

    errs = {'umf': [], 'box': [], 'fbc': [], 'lmi': []}
    sim_q2 = {'umf': [], 'box': [], 'fbc': [], 'lmi': []}
    sim_q2_oos = {'umf': [], 'box': [], 'fbc': [], 'lmi': []}
    indef = {'umf': 0, 'box': 0, 'fbc': 0, 'lmi': 0}
    div_sim = {'umf': 0, 'box': 0, 'fbc': 0, 'lmi': 0}
    div_sim_oos = {'umf': 0, 'box': 0, 'fbc': 0, 'lmi': 0}
    act_counts = 0
    act_detD_cnt = 0
    act_fric_cnt = 0

    for w_start in starts:
        idx_w = slice(w_start, w_start + Nw)
        Of1_w, Of2_w, uf1_w, uf2_w = build_furuta_filtered_regressor(q2[idx_w], dq1[idx_w], dq2[idx_w], u1[idx_w], u2[idx_w], dt)
        Off_w = np.vstack([Of1_w, Of2_w]); TauF_w = np.concatenate([uf1_w, uf2_w])
        x0_w = np.array([q1[w_start], q2[w_start], dq1[w_start], dq2[w_start]])
        q_w_meas = np.column_stack([q1[idx_w], q2[idx_w]])
        u_w = u1[idx_w]

        # 1. UMF-LS
        th_u = np.linalg.lstsq(Off_w, TauF_w, rcond=None)[0]
        # 2. Box-Bounded LS (lsqlin)
        th_b = lsq_linear(Off_w, TauF_w, bounds=(lb_box, ub_box)).x
        # 3. FBC-LS (IPOPT)
        th_f, n_act, act_types = solve_furuta_ipopt(Off_w, TauF_w, 1e-4, th_b)
        if n_act > 0: act_counts += 1
        if 'detD' in act_types: act_detD_cnt += 1
        if any(f in act_types for f in ['fv1', 'fv2', 'fc1', 'fc2']): act_fric_cnt += 1
        # 4. LMI-FBC-LS (cvxpy CLARABEL; eps_eig=1.5e-3 approximates det(D)>=1e-4 since D_11~0.065)
        th_l = solve_furuta_lmi(Off_w, TauF_w, Nc=25, eps_eig=1.5e-3)

        has_next = (w_start + 2*Nw <= N)
        if has_next:
            idx_next = slice(w_start + Nw, w_start + 2*Nw)
            x0_next = np.array([q1[w_start + Nw], q2[w_start + Nw], dq1[w_start + Nw], dq2[w_start + Nw]])

        for k_m, th_m in [('umf', th_u), ('box', th_b), ('fbc', th_f), ('lmi', th_l)]:
            errs[k_m].append(float(np.linalg.norm(th_m - pi_ref_full) / pi_ref_norm * 100))
            if min_det_D(th_m) <= 0:
                indef[k_m] += 1
            q_s, ok_s = run_furuta_sim(sim_win_fn, x0_w, u_w, th_m)
            if ok_s:
                sim_q2[k_m].append(float(np.sqrt(np.mean((q_s[:, 1] - q_w_meas[:, 1])**2))))
            else:
                div_sim[k_m] += 1
                sim_q2[k_m].append(np.inf)
            if has_next:
                q_sn, ok_sn = run_furuta_sim(sim_win_fn, x0_next, u1[idx_next], th_m)
                if ok_sn:
                    sim_q2_oos[k_m].append(float(np.sqrt(np.mean((q_sn[:, 1] - q2[idx_next])**2))))
                else:
                    div_sim_oos[k_m] += 1
                    sim_q2_oos[k_m].append(np.inf)

    def med_iqr(arr):
        a = np.array(arr, dtype=float)
        a_fin = a[np.isfinite(a)]
        med_uncond = float(np.median(a))
        med_fin = float(np.median(a_fin)) if len(a_fin) > 0 else np.inf
        iqr_fin = float(np.percentile(a_fin, 75) - np.percentile(a_fin, 25)) if len(a_fin) > 0 else np.inf
        return med_uncond, med_fin, iqr_fin

    window_results[Tw] = {
        'Nw': Nw, 'step': step, 'num_windows': num_windows,
        'act_any_pct': act_counts / num_windows * 100,
        'act_detD_pct': act_detD_cnt / num_windows * 100,
        'act_fric_pct': act_fric_cnt / num_windows * 100,
    }
    for k_m in ['umf', 'box', 'fbc', 'lmi']:
        e_u, e_f, e_iqr = med_iqr(errs[k_m])
        s_u, s_f, s_iqr = med_iqr(sim_q2[k_m])
        so_u, so_f, so_iqr = med_iqr(sim_q2_oos[k_m])
        window_results[Tw][k_m] = {
            'err_med_iqr': (e_f, e_iqr),
            'indef_pct': indef[k_m] / num_windows * 100,
            'sim_uncond_med': s_u,
            'sim_med_iqr': (s_f, s_iqr),
            'div_count': div_sim[k_m],
            'sim_oos_uncond_med': so_u,
            'sim_oos_med_iqr': (so_f, so_iqr),
            'div_oos_count': div_sim_oos[k_m],
        }

    print(f'Tw={Tw:.1f}s (Nw={Nw}, stride={step}, M_win={num_windows}):')
    for k_m in ['umf', 'box', 'fbc', 'lmi']:
        r = window_results[Tw][k_m]
        s_str = 'Div (>50%)' if not np.isfinite(r['sim_uncond_med']) else f"{r['sim_uncond_med']:.4f} rad"
        so_str = 'Div (>50%)' if not np.isfinite(r['sim_oos_uncond_med']) else f"{r['sim_oos_uncond_med']:.4f} rad"
        print(f'   {k_m:4s}: ParamErr={r["err_med_iqr"][0]:6.1f}% (IQR {r["err_med_iqr"][1]:6.1f}%) | '
              f'Indef={r["indef_pct"]:5.1f}% | InSample={s_str:10s} (div={r["div_count"]}/{num_windows}) | '
              f'NextWin={so_str:10s} (div={r["div_oos_count"]})')
    print(f'   Active constraints (FBC-LS): any={act_counts}/{num_windows}, detD={act_detD_cnt}/{num_windows}, fric={act_fric_cnt}/{num_windows}')

# --- Ablation: Without Initial-Momentum Subtraction (subtract_p0 = False) on Same Windows ---
print('\n--- Ablation: Sliding-Window Study WITHOUT p(t_w) Subtraction (subtract_p0=False) ---')
window_results_no_p0 = {}
for Tw in window_secs:
    Nw = int(round(Tw / dt)); step = Nw // 2
    starts = list(range(0, N - Nw + 1, step))
    num_windows = len(starts)
    sim_win_fn = build_furuta_rk4_sim(Nw - 1, dt, r_sm=100.0)
    errs_np0 = {'umf': [], 'box': [], 'fbc': []}
    indef_np0 = {'umf': 0, 'box': 0, 'fbc': 0}
    div_np0 = {'umf': 0, 'box': 0, 'fbc': 0}
    for w_start in starts:
        idx_w = slice(w_start, w_start + Nw)
        Of1_w, Of2_w, uf1_w, uf2_w = build_furuta_filtered_regressor(q2[idx_w], dq1[idx_w], dq2[idx_w], u1[idx_w], u2[idx_w], dt, subtract_p0=False)
        Off_w = np.vstack([Of1_w, Of2_w]); TauF_w = np.concatenate([uf1_w, uf2_w])
        x0_w = np.array([q1[w_start], q2[w_start], dq1[w_start], dq2[w_start]])
        th_u = np.linalg.lstsq(Off_w, TauF_w, rcond=None)[0]
        th_b = lsq_linear(Off_w, TauF_w, bounds=(lb_box, ub_box)).x
        th_f, _, _ = solve_furuta_ipopt(Off_w, TauF_w, 1e-4, th_b)
        for k_m, th_m in [('umf', th_u), ('box', th_b), ('fbc', th_f)]:
            errs_np0[k_m].append(float(np.linalg.norm(th_m - pi_ref_full) / pi_ref_norm * 100))
            if min_det_D(th_m) <= 0: indef_np0[k_m] += 1
            _, ok_s = run_furuta_sim(sim_win_fn, x0_w, u1[idx_w], th_m)
            if not ok_s: div_np0[k_m] += 1
    window_results_no_p0[Tw] = {}
    print(f'Tw={Tw:.1f}s (no p0 subtraction):')
    for k_m in ['umf', 'box', 'fbc']:
        med_e = float(np.median(errs_np0[k_m]))
        iqr_e = float(np.percentile(errs_np0[k_m], 75) - np.percentile(errs_np0[k_m], 25))
        window_results_no_p0[Tw][k_m] = {'err_med': med_e, 'err_iqr': iqr_e, 'indef_pct': indef_np0[k_m]/num_windows*100, 'div_count': div_np0[k_m]}
        print(f'   {k_m:4s}: ParamErr={med_e:6.1f}% (IQR {iqr_e:6.1f}%) | Indef={indef_np0[k_m]/num_windows*100:5.1f}% | div={div_np0[k_m]}/{num_windows}')

# --- Sensitivity to epsilon_p (downward to 0+) and Nc on Tw = 0.5 s windows ---
print('\n--- Sensitivity Sweep on Tw = 0.5 s Windows (epsilon_p downward to 0+ & Nc) ---')
Tw_sens = 0.5; Nw_s = int(round(Tw_sens / dt)); step_s = Nw_s // 2
starts_s = list(range(0, N - Nw_s + 1, step_s))
sim_s_fn = build_furuta_rk4_sim(Nw_s - 1, dt, 100.0)

eps_sens = {}
for eps_v in [0.0, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3]:
    errs_e = []; sim_e = []; act_e = 0; act_det_e = 0; div_e = 0; indef_e = 0
    for w_start in starts_s:
        idx_w = slice(w_start, w_start + Nw_s)
        Of1_w, Of2_w, uf1_w, uf2_w = build_furuta_filtered_regressor(q2[idx_w], dq1[idx_w], dq2[idx_w], u1[idx_w], u2[idx_w], dt)
        Off_w = np.vstack([Of1_w, Of2_w]); TauF_w = np.concatenate([uf1_w, uf2_w])
        th_f, n_act, act_types = solve_furuta_ipopt(Off_w, TauF_w, eps_v)
        if n_act > 0: act_e += 1
        if 'detD' in act_types: act_det_e += 1
        if min_det_D(th_f) <= 0: indef_e += 1
        errs_e.append(float(np.linalg.norm(th_f - pi_ref_full) / pi_ref_norm * 100))
        q_s, ok_s = run_furuta_sim(sim_s_fn, np.array([q1[w_start], q2[w_start], dq1[w_start], dq2[w_start]]), u1[idx_w], th_f)
        if ok_s:
            sim_e.append(float(np.sqrt(np.mean((q_s[:, 1] - q2[idx_w])**2))))
        else:
            div_e += 1
            sim_e.append(np.nan)
    eps_sens[eps_v] = (float(np.median(errs_e)), float(np.nanmedian(sim_e)), act_e, act_det_e, div_e, indef_e)
    print(f'  eps_p={eps_v:.0e}: MedErr={eps_sens[eps_v][0]:5.2f}%, MedSim={eps_sens[eps_v][1]:.4f} rad, Act(any/detD)={act_e}/{act_det_e}/{len(starts_s)}, Indef={indef_e}, Div={div_e}/{len(starts_s)}')

nc_sens = {}
for Nc_v in [10, 25, 50]:
    ip_opt_n, ip_th_n, ip_H_n, ip_g_n, ip_eps_n, _, _ = build_furuta_ipopt_solver(Nc=Nc_v)
    errs_n = []; sim_n = []; min_d_n = []
    for w_start in starts_s:
        idx_w = slice(w_start, w_start + Nw_s)
        Of1_w, Of2_w, uf1_w, uf2_w = build_furuta_filtered_regressor(q2[idx_w], dq1[idx_w], dq2[idx_w], u1[idx_w], u2[idx_w], dt)
        Off_w = np.vstack([Of1_w, Of2_w]); TauF_w = np.concatenate([uf1_w, uf2_w])
        Hm = Off_w.T @ Off_w; gm = -Off_w.T @ TauF_w; sc_n = max(np.max(np.abs(Hm)), 1.0)
        ip_opt_n.set_value(ip_H_n, Hm/sc_n); ip_opt_n.set_value(ip_g_n, gm/sc_n); ip_opt_n.set_value(ip_eps_n, 1e-4)
        ip_opt_n.set_initial(ip_th_n, np.array([0.05,0.01,0.01,0.01,0.4,0.005,0.001,0.01,0.005]))
        th_n = np.array(ip_opt_n.solve().value(ip_th_n)).flatten()
        errs_n.append(float(np.linalg.norm(th_n - pi_ref_full) / pi_ref_norm * 100))
        min_d_n.append(min_det_D(th_n, n_grid=200))
        q_s, ok_s = run_furuta_sim(sim_s_fn, np.array([q1[w_start], q2[w_start], dq1[w_start], dq2[w_start]]), u1[idx_w], th_n)
        sim_n.append(float(np.sqrt(np.mean((q_s[:, 1] - q2[idx_w])**2))) if ok_s else np.nan)
    nc_sens[Nc_v] = (float(np.median(errs_n)), float(np.nanmedian(sim_n)), float(np.min(min_d_n)))
    print(f'  Nc={Nc_v:2d}   : Median ParamErr={nc_sens[Nc_v][0]:.2f}%, Median SimRMSE={nc_sens[Nc_v][1]:.4f} rad, Worst dense min(detD)={nc_sens[Nc_v][2]:.2e}')

# --- Table 3: Friction Regularization Sharpness Sweep (Unified N=19,800 Trimmed Record) ---
print('\n--- Table 3: Friction Regularization Sharpness r Sweep (Unified N=19,800) ---')
r_vals = [10, 25, 50, 100, 250, 500, 1000]
r_sens = {}
# Baseline r = 100
Of1_100, Of2_100, uf1_100, uf2_100 = build_furuta_filtered_regressor(q2, dq1, dq2, u1, u2, dt, r=100.0, Lambda=30.0)
Off_100 = np.vstack([Of1_100, Of2_100]); TauF_100 = np.concatenate([uf1_100, uf2_100])
th_r100, _, _ = solve_furuta_ipopt(Off_100, TauF_100, 1e-4)
for rv in r_vals:
    Of1_r, Of2_r, uf1_r, uf2_r = build_furuta_filtered_regressor(q2, dq1, dq2, u1, u2, dt, r=float(rv), Lambda=30.0)
    Off_r = np.vstack([Of1_r, Of2_r]); TauF_r = np.concatenate([uf1_r, uf2_r])
    th_r, _, _ = solve_furuta_ipopt(Off_r, TauF_r, 1e-4, th_r100)
    rmse_r = float(np.sqrt(np.mean((Off_r @ th_r - TauF_r)**2)))
    kappa_r = float(np.linalg.cond(Off_r))
    diff_r = float(np.linalg.norm(th_r - th_r100) / np.linalg.norm(th_r100) * 100)
    r_sens[rv] = {'rmse': rmse_r, 'kappa': kappa_r, 'fc1': float(th_r[7]), 'diff_pct': diff_r, 'theta': th_r}
    print(f'  r={rv:4d}: RMSE={rmse_r:.4f} | kappa={kappa_r:5.1f} | fc1={th_r[7]:.4f} | rel_diff={diff_r:.2f}%')

# Save Task 4 results
np.savez('Revise paper/data/furuta_task4_results.npz',
         th_fbc_full=th_fbc_full, th_lmi_full=th_lmi_full, th_umf_full=th_umf_full, th_uls_full=th_uls_full, th_pcls_full=th_pcls_full,
         se_naive=se_naive, se_nw=se_nw, se_boot=se_boot, neff=(neff1, neff2), tau_int=(tau1, tau2),
         score_taus=np.array(score_taus), score_neffs=np.array(score_neffs),
         table6_metrics=np.array(table6_metrics, dtype=object),
         table6_1s=np.array(table6_1s, dtype=object),
         window_results=np.array(window_results, dtype=object),
         window_results_no_p0=np.array(window_results_no_p0, dtype=object),
         eps_sens=np.array(eps_sens, dtype=object),
         nc_sens=np.array(nc_sens, dtype=object),
         r_sens=np.array(r_sens, dtype=object),
         asym_summary=np.array({'th_asym': th_asym_tr, 'se_asym': se_asym, 'rmse_te': rmse_asym_te}, dtype=object))

# Export MATLAB-compatible Furuta LMI + Table 3-7 extra metrics
eps_list = [0.0, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3]
fur_mat = {
    'th_lmi_full': th_lmi_full, 't_lmi_full': t_lmi_full,
    'th_fbc_full': th_fbc_full, 't_fbc_full': t_fbc_full,
    'se_naive': se_naive, 'se_nw': se_nw, 'se_boot': se_boot,
    'neff': np.array([neff1, neff2]), 'tau_int': np.array([tau1, tau2]),
    'score_taus': np.array(score_taus), 'score_neffs': np.array(score_neffs),
    'asym_rmse_sym': table6_metrics['FBC-LS']['rmse_tau_te'], 'asym_rmse_asym': rmse_asym_te,
    'asym_th': th_asym_tr, 'asym_se': se_asym,
    'r_vals': np.array(r_vals, dtype=float),
    'r_rmse': np.array([r_sens[v]['rmse'] for v in r_vals]),
    'r_kappa': np.array([r_sens[v]['kappa'] for v in r_vals]),
    'r_fc1': np.array([r_sens[v]['fc1'] for v in r_vals]),
    'r_diff_pct': np.array([r_sens[v]['diff_pct'] for v in r_vals]),
    'eps_vals': np.array(eps_list),
    'eps_err': np.array([eps_sens[v][0] for v in eps_list]),
    'eps_sim': np.array([eps_sens[v][1] for v in eps_list]),
    'eps_act': np.array([eps_sens[v][2] for v in eps_list]),
    'eps_act_det': np.array([eps_sens[v][3] for v in eps_list]),
    'eps_div': np.array([eps_sens[v][4] for v in eps_list]),
    'eps_indef': np.array([eps_sens[v][5] for v in eps_list]),
    'nc_vals': np.array([10, 25, 50], dtype=float),
    'nc_err': np.array([nc_sens[v][0] for v in [10, 25, 50]]),
    'nc_sim': np.array([nc_sens[v][1] for v in [10, 25, 50]]),
    'nc_minD': np.array([nc_sens[v][2] for v in [10, 25, 50]]),
    't6_lmi_theta': table6_metrics['LMI-FBC-LS']['theta'],
    't6_lmi_rmse_tau': table6_metrics['LMI-FBC-LS']['rmse_tau_te'],
    't6_lmi_sig2': table6_metrics['LMI-FBC-LS']['sig2_te'],
    't6_lmi_rmse_q1': table6_metrics['LMI-FBC-LS']['rmse_q1_te'],
    't6_lmi_rmse_q2': table6_metrics['LMI-FBC-LS']['rmse_q2_te'],
    't6_lmi_minD': table6_metrics['LMI-FBC-LS']['min_det_D'],
}
for Tw_i, tag in [(0.5, '05'), (1.0, '10'), (2.0, '20')]:
    fur_mat[f'w{tag}_lmi_err_med'] = window_results[Tw_i]['lmi']['err_med_iqr'][0]
    fur_mat[f'w{tag}_lmi_err_iqr'] = window_results[Tw_i]['lmi']['err_med_iqr'][1]
    fur_mat[f'w{tag}_lmi_indef'] = window_results[Tw_i]['lmi']['indef_pct']
    fur_mat[f'w{tag}_lmi_sim_med'] = window_results[Tw_i]['lmi']['sim_uncond_med']
    fur_mat[f'w{tag}_lmi_sim_iqr'] = window_results[Tw_i]['lmi']['sim_med_iqr'][1]
    fur_mat[f'w{tag}_lmi_div'] = window_results[Tw_i]['lmi']['div_count']
sio.savemat('CasADi Underactuated System Identification/data/furuta_python_export.mat', fur_mat)
print('Saved Revise paper/data/furuta_task4_results.npz and furuta_python_export.mat')
