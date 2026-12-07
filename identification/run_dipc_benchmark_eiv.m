% run_dipc_benchmark_eiv.m
% Task 3 DIPC EIV Benchmark (MATLAB + CasADi):
%   1. Uniform-grid (Ts = 0.001 s, T = 20.0 s, N = 20,001) multi-waypoint quintic data (OC1 & OC2).
%   2. Nuttall FIR (fc = 0.035 cycles/sample = 35 Hz @ 1 kHz, N_trim = 50), consistent filtering on q and F1.
%   3. Automated constraint & minor extraction via extract_constraints.m (14 graph constraints + 4 A_struct).
%   4. Evaluates: Base-OLS, true acceleration-free UMF-LS (Tustin, Lambda = 30 rad/s),
%      PC-LS (CasADi IPOPT), FBC-LS (CasADi IPOPT), iterative open-loop IDIM-IV (Janot et al. 2014),
%      and Constrained-IV (PC-IV via CasADi IPOPT).
%   5. Reports 6 minimal base-parameter Bias (+/- MC SE), RMS-Spread, active constraints split by
%      type (bounds vs minors), admissibility (pure PD vs bounded PD), and 14-constraint / sign-only ablations.

clc; clear; close all;
fprintf('========================================================================\n');
fprintf('  DIPC BENCHMARK: EIV, MOMENTUM FILTERING, ITERATIVE IDIM-IV & PC-IV    \n');
fprintf('========================================================================\n\n');

casadi_dir = 'C:\Users\Cloud Tech\OneDrive\Documents\MATLAB\casadi';
if exist(casadi_dir, 'dir')
    addpath(casadi_dir);
end
repo_root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(repo_root, 'core'), ...
        fullfile(repo_root, 'models'), ...
        fullfile(repo_root, 'identification'), ...
        fullfile(repo_root, 'data'));

import casadi.*

% Load clean simulation data (uniform Ts = 0.001 s, T = 20.0 s, N = 20,001, ode5 multi-waypoint quintic)
s = load(fullfile(repo_root, 'data', 'sim_clean.mat'));
t = s.t(:);
dt = t(2) - t(1);
N = length(t);

d1_true = s.d1(:); dd1_true = s.dd1(:); ddd1_true = s.ddd1(:);
s2_true = s.s2(:); ds2_true = s.ds2(:); dds2_true = s.dds2(:);
s3_true = s.s3(:); ds3_true = s.ds3(:); dds3_true = s.dds3(:);
F1_clean = s.F1s(:);

% Physical parameters
m1 = 5.4; m2 = 1.35; m3 = 1.35;
a2 = 0.5; a3 = 0.5; lc2 = a2/2; lc3 = a3/2;
I2zz = 0.0284063; I3zz = 0.0284063;
g = -9.80665;

coff1 = [m1+m2+m3; -(a2*m3+lc2*m2); -lc3*m3; -lc3*m3; a2*m3+lc2*m2; lc3*m3; 2*lc3*m3; lc3*m3];
coff2 = [-(lc2*m2+a2*m3); -lc3*m3; I2zz+I3zz+a2^2*m3+lc2^2*m2+lc3^2*m3; 2*a2*lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; -a2*lc3*m3; -2*a2*lc3*m3; g*lc2*m2+a2*g*m3; g*lc3*m3];
coff3 = [-lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; g*lc3*m3];
theta_gt = [coff1; coff2; coff3];
to_base6 = @(th) [th(1); -th(2); -th(3); th(11); th(20); th(14)];
b6_gt = to_base6(theta_gt);
norm_b6 = norm(b6_gt);

% Automated constraint & minor extraction via extract_constraints.m (14 graph + 4 A_struct = 18 -> p_eff = 6)
sample_configs = [0, 0; pi/4, pi/4; pi/2, 0; -pi/3, pi/6; pi, 0; pi+pi/4, -pi/4];
sample_configs_3d = [zeros(size(sample_configs, 1), 1), sample_configs];

q_sx = SX.sym('q', 3); dq_sx = SX.sym('dq', 3); th_sx = SX.sym('th', 24);
s2s = q_sx(2); s3s = q_sx(3); ds2s = dq_sx(2); ds3s = dq_sx(3);
x1s = th_sx(1:8); x2s = th_sx(9:18); x3s = th_sx(19:24);
D_sx = SX.zeros(3, 3);
D_sx(1,1) = x1s(1);
D_sx(1,2) = x1s(2)*cos(s2s) + x1s(3)*cos(s2s+s3s);
D_sx(1,3) = x1s(4)*cos(s2s+s3s);
D_sx(2,1) = x2s(1)*cos(s2s) + x2s(2)*cos(s2s+s3s);
D_sx(2,2) = x2s(3) + x2s(4)*cos(s3s);
D_sx(2,3) = x2s(5) + x2s(6)*cos(s3s);
D_sx(3,1) = x3s(1)*cos(s2s+s3s);
D_sx(3,2) = x3s(2) + x3s(3)*cos(s3s);
D_sx(3,3) = x3s(4);

C_sx = SX.zeros(3, 3);
C_sx(1,2) = x1s(5)*sin(s2s)*ds2s + x1s(6)*sin(s2s+s3s)*ds2s + 0.5*x1s(7)*sin(s2s+s3s)*ds3s;
C_sx(1,3) = 0.5*x1s(7)*sin(s2s+s3s)*ds2s + x1s(8)*sin(s2s+s3s)*ds3s;
C_sx(2,2) = 0.5*x2s(8)*sin(s3s)*ds3s;
C_sx(2,3) = x2s(7)*sin(s3s)*ds3s + 0.5*x2s(8)*sin(s3s)*ds2s;
C_sx(3,2) = x3s(5)*sin(s3s)*ds2s;

G_sx = [0; x2s(9)*sin(s2s) + x2s(10)*sin(s2s+s3s); x3s(6)*sin(s2s+s3s)];
Ddot_sx = reshape(jtimes(D_sx(:), q_sx, dq_sx), 3, 3);
N_sx = Ddot_sx - 2*C_sx;

A_struct = zeros(4, 24);
A_struct(1, 12) = 1;  A_struct(1, 14) = -2;  % x2(4) == 2*x2(6)
A_struct(2, 22) = 1;  A_struct(2, 20) = -1;  % x3(4) == x3(2)
A_struct(3, 2)  = g;  A_struct(3, 17) = 1;   % g*x1(2) + x2(9) == 0
A_struct(4, 3)  = g;  A_struct(4, 18) = 1;   % g*x1(3) + x2(10) == 0

cstr = extract_constraints(D_sx, N_sx, th_sx, q_sx, dq_sx, sample_configs_3d, G_sx, struct('A_struct', A_struct, 'scale_diag', [1.0, 0.25, 0.25]));
cstr_14 = extract_constraints(D_sx, N_sx, th_sx, q_sx, dq_sx, sample_configs_3d, G_sx, struct('scale_diag', [1.0, 0.25, 0.25]));
A_eq = cstr.A_eq;
Z = cstr.Z; % 24 x 6
fprintf('Extracted constraints: rank(A_eq)=%d (p_eff=%d), graph-only rank=%d (p_eff=%d), ||A_eq*theta_gt||_inf=%.2e\n', ...
    size(A_eq, 1), cstr.p_eff, size(cstr_14.A_eq, 1), cstr_14.p_eff, norm(A_eq * theta_gt, inf));

% Filter design (Nuttall windowed FIR: fc = 0.035 cycles/sample = 35 Hz @ 1000 Hz)
N_filt = 30;
fc = 0.035;
k = (0:N_filt)';
w = 0.355768 - 0.487396*cos(2*pi*k/N_filt) + 0.144232*cos(4*pi*k/N_filt) - 0.012604*cos(6*pi*k/N_filt);
m_idx = k - N_filt/2;
h = 2*fc * ones(size(m_idx));
idx_nz = (m_idx ~= 0);
h(idx_nz) = sin(2*pi*fc*m_idx(idx_nz)) ./ (pi*m_idx(idx_nz));
b_fir = (h .* w)';
b_fir = b_fir / sum(b_fir);

% Tustin momentum filters (Lambda = 30 rad/s)
Lambda = 30;
c_t = Lambda * dt;
den_iir = [1, -(2 - c_t)/(2 + c_t)];
B1_iir = [2*Lambda/(2 + c_t), -2*Lambda/(2 + c_t)];
B2_iir = [c_t/(2 + c_t), c_t/(2 + c_t)];

trim = 50;
valid = (trim+1):(N-trim);
N_val = length(valid);
idx_blk_val = [valid, N + valid, 2*N + valid];

traj_configs = [s2_true(1:20:end), s3_true(1:20:end)]; % 1,001 points spanning 20.0 s

% Build reusable CasADi RK4 mapaccum simulator for iterative IDIM-IV
x_sx = SX.sym('x', 6); F_pair_sx = SX.sym('Fp', 2); th_sx = SX.sym('th', 24);
[xn_sx, a1_sx] = rk4_step_sx(x_sx, F_pair_sx(1), F_pair_sx(2), th_sx, dt);
sim_fn = Function('sim_step', {x_sx, [F_pair_sx; th_sx]}, {xn_sx, a1_sx}).mapaccum(N - 1);
[~, a_end_sx] = rk4_step_sx(x_sx, F_pair_sx(1), F_pair_sx(2), th_sx, dt);
accel_end_fn = Function('accel_end', {x_sx, F_pair_sx(1), th_sx}, {a_end_sx});
x0_oc1 = [d1_true(1); s2_true(1); s3_true(1); dd1_true(1); ds2_true(1); ds3_true(1)];

noise_levels = [0, 1e-4, 5e-4, 1e-3, 2e-3];
M_mc = 50;
sigma_F = 0.05;
K_iv = 4;

opt_dipc = struct('system_type', 'dipc', 'A_eq', A_eq, 'sample_configs', sample_configs, ...
    'minors_fns', {cstr.minors_fns}, 'minor_eps', [1.0, 0.01, 0.001], 'sign_only_bounds', false);

dipc_results = struct();
dipc_results.t = t;
dipc_results.d1_true = d1_true; dipc_results.s2_true = s2_true; dipc_results.s3_true = s3_true;
dipc_results.F1_clean = F1_clean;
dipc_results.b6_gt = b6_gt; dipc_results.theta_gt = theta_gt;
dipc_results.noise_levels = noise_levels;
dipc_results.M_mc = M_mc;
dipc_results.mc = repmat(struct(), length(noise_levels), 1);

fprintf('Running Monte Carlo Evaluation (%d trials per noise level)...\n\n', M_mc);

for n_idx = 1:length(noise_levels)
    sig_q = noise_levels(n_idx);
    th_ols_all  = zeros(6, M_mc); th_umf_all  = zeros(6, M_mc);
    th_pc_all   = zeros(6, M_mc); th_fbc_all  = zeros(6, M_mc);
    th_iv_all   = zeros(6, M_mc); th_pciv_all = zeros(6, M_mc);
    th_ols_24 = zeros(24, M_mc); th_umf_24 = zeros(24, M_mc);
    th_pc_24  = zeros(24, M_mc); th_fbc_24 = zeros(24, M_mc);
    th_iv_24  = zeros(24, M_mc); th_pciv_24= zeros(24, M_mc);
    adm_ols = 0; adm_umf = 0; adm_pc = 0; adm_fbc = 0; adm_iv = 0; adm_pciv = 0;
    adm_pd_ols = 0; adm_pd_umf = 0; adm_pd_pc = 0; adm_pd_fbc = 0; adm_pd_iv = 0; adm_pd_pciv = 0;
    adm_mrg_iv = 0; adm_mrg_pciv = 0;
    act_pc = 0; act_fbc = 0; act_pciv = 0;
    act_pc_b = 0; act_pc_m = 0; act_fbc_b = 0; act_fbc_m = 0; act_pciv_b = 0; act_pciv_m = 0;
    cov_pred_cur = zeros(6, M_mc);

    for rep = 1:M_mc
        rng(1000*n_idx + rep);
        d1_n = d1_true + sig_q * randn(N, 1);
        s2_n = s2_true + sig_q * randn(N, 1);
        s3_n = s3_true + sig_q * randn(N, 1);
        sig_f_curr = sigma_F * (sig_q > 0);
        F1_n = F1_clean + sig_f_curr * randn(N, 1);

        [d1_f2, dd1_f2, ddd1_f2] = differentiate_signal_2nd(d1_n, dt, b_fir);
        [s2_f2, ds2_f2, dds2_f2] = differentiate_signal_2nd(s2_n, dt, b_fir);
        [s3_f2, ds3_f2, dds3_f2] = differentiate_signal_2nd(s3_n, dt, b_fir);
        F1_f3 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n)));

        W_n = build_W_dipc(d1_f2(valid), dd1_f2(valid), ddd1_f2(valid), ...
                           s2_f2(valid), ds2_f2(valid), dds2_f2(valid), ...
                           s3_f2(valid), ds3_f2(valid), dds3_f2(valid));
        W_base = W_n * Z;
        Gamma_n = [F1_f3(valid); zeros(N_val, 1); zeros(N_val, 1)];

        [d1_f1, dd1_f1] = differentiate_signal_1st(d1_n, dt, b_fir);
        [s2_f1, ds2_f1] = differentiate_signal_1st(s2_n, dt, b_fir);
        [s3_f1, ds3_f1] = differentiate_signal_1st(s3_n, dt, b_fir);
        F1_f2 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n));

        [Oa, Ob] = build_Om_ab_dipc(dd1_f1, s2_f1, ds2_f1, s3_f1, ds3_f1);
        Oaf = zeros(size(Oa)); Obf = zeros(size(Ob));
        for c = 1:24
            Oaf(:, c) = filter(B1_iir, den_iir, Oa(:, c));
            Obf(:, c) = filter(B2_iir, den_iir, Ob(:, c));
        end
        Of_val = Oaf(idx_blk_val, :) + Obf(idx_blk_val, :);
        F1_iir = filter(B2_iir, den_iir, F1_f2);
        TauF_val = [F1_iir(valid); zeros(N_val, 1); zeros(N_val, 1)];

        % 1. Base-OLS
        beta_ols = (W_base' * W_base) \ (W_base' * Gamma_n);
        th_ols = Z * beta_ols;

        % 2. True UMF-LS
        Of_base = Of_val * Z;
        beta_umf = (Of_base' * Of_base) \ (Of_base' * TauF_val);
        th_umf = Z * beta_umf;

        % 3. PC-LS (Direct + Physics Constraints via CasADi IPOPT)
        res_pc = opti_estimator(W_n, Gamma_n, [], opt_dipc);
        th_pc = res_pc.Theta;
        if res_pc.n_active_ineq > 0, act_pc = act_pc + 1; end
        if res_pc.n_active_bounds > 0, act_pc_b = act_pc_b + 1; end
        if res_pc.n_active_minors > 0, act_pc_m = act_pc_m + 1; end

        % 4. FBC-LS (Filtered + Physics Constraints via CasADi IPOPT)
        res_fbc = opti_estimator(Of_val, TauF_val, [], opt_dipc);
        th_fbc = res_fbc.Theta;
        if res_fbc.n_active_ineq > 0, act_fbc = act_fbc + 1; end
        if res_fbc.n_active_bounds > 0, act_fbc_b = act_fbc_b + 1; end
        if res_fbc.n_active_minors > 0, act_fbc_m = act_fbc_m + 1; end

        % Asymptotic white-noise SE on FBC-LS
        cov_pred_cur(:, rep) = to_base6_abs(res_fbc.se);

        % 5. Iterative Open-Loop IDIM-IV
        if check_phys_dipc(th_umf, sample_configs, [1e-3, 1e-4, 1e-5])
            th_curr = th_umf;
        else
            th_curr = th_fbc;
        end
        th_iv = th_curr;
        for iv_k = 1:K_iv
            [X_s, A_s, ok_s] = run_ol_sim_ca(sim_fn, accel_end_fn, x0_oc1, F1_f3, th_curr);
            if ~ok_s, break; end
            W_sim = build_W_dipc(X_s(valid,1), X_s(valid,4), A_s(valid,1), ...
                                 X_s(valid,2), X_s(valid,5), A_s(valid,2), ...
                                 X_s(valid,3), X_s(valid,6), A_s(valid,3));
            Z_inst = W_sim * Z;
            b_iv = (Z_inst' * W_base) \ (Z_inst' * Gamma_n);
            th_new = Z * b_iv;
            if norm(th_new - th_curr) / max(norm(th_curr), 1e-12) < 1e-4
                th_iv = th_new; break;
            end
            th_curr = th_new; th_iv = th_new;
        end

        % 6. Constrained-IV (PC-IV: feasibility check + CasADi IPOPT fallback)
        th_curr_c = th_fbc;
        th_pciv = th_curr_c;
        act_c = 0; act_cb = 0; act_cm = 0;
        for iv_k = 1:K_iv
            [X_s, A_s, ok_s] = run_ol_sim_ca(sim_fn, accel_end_fn, x0_oc1, F1_f3, th_curr_c);
            if ~ok_s, break; end
            W_sim = build_W_dipc(X_s(valid,1), X_s(valid,4), A_s(valid,1), ...
                                 X_s(valid,2), X_s(valid,5), A_s(valid,2), ...
                                 X_s(valid,3), X_s(valid,6), A_s(valid,3));
            Z_inst = W_sim * Z;
            b_unc = (Z_inst' * W_base) \ (Z_inst' * Gamma_n);
            th_unc = Z * b_unc;
            if check_phys_dipc(th_unc, sample_configs, [1.0 + 1e-7, 0.01 + 1e-7, 0.001 + 1e-7], true)
                th_new = th_unc;
                act_c = 0; act_cb = 0; act_cm = 0;
            else
                opt_iv = opt_dipc;
                opt_iv.Z_inst = Z_inst;
                opt_iv.Theta_init = th_curr_c;
                res_iv = opti_estimator(W_n, Gamma_n, [], opt_iv);
                th_new = res_iv.Theta;
                act_c = res_iv.n_active_ineq;
                act_cb = res_iv.n_active_bounds;
                act_cm = res_iv.n_active_minors;
            end
            if norm(th_new - th_curr_c) / max(norm(th_curr_c), 1e-12) < 1e-4
                th_pciv = th_new; break;
            end
            th_curr_c = th_new; th_pciv = th_new;
        end
        if act_c > 0, act_pciv = act_pciv + 1; end
        if act_cb > 0, act_pciv_b = act_pciv_b + 1; end
        if act_cm > 0, act_pciv_m = act_pciv_m + 1; end

        th_ols_all(:, rep) = to_base6(th_ols);   th_ols_24(:, rep) = th_ols;
        th_umf_all(:, rep) = to_base6(th_umf);   th_umf_24(:, rep) = th_umf;
        th_pc_all(:, rep)  = to_base6(th_pc);    th_pc_24(:, rep)  = th_pc;
        th_fbc_all(:, rep) = to_base6(th_fbc);   th_fbc_24(:, rep) = th_fbc;
        th_iv_all(:, rep)  = to_base6(th_iv);    th_iv_24(:, rep)  = th_iv;
        th_pciv_all(:, rep)= to_base6(th_pciv);  th_pciv_24(:, rep)= th_pciv;

        adm_ols  = adm_ols  + check_phys_dipc(th_ols,  sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm_umf  = adm_umf  + check_phys_dipc(th_umf,  sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm_pc   = adm_pc   + check_phys_dipc(th_pc,   sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm_fbc  = adm_fbc  + check_phys_dipc(th_fbc,  sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm_iv   = adm_iv   + check_phys_dipc(th_iv,   sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm_pciv = adm_pciv + check_phys_dipc(th_pciv, sample_configs, [1e-6, 1e-6, 1e-6], true);

        adm_pd_ols  = adm_pd_ols  + check_phys_dipc(th_ols,  sample_configs, [1e-6, 1e-6, 1e-6], false);
        adm_pd_umf  = adm_pd_umf  + check_phys_dipc(th_umf,  sample_configs, [1e-6, 1e-6, 1e-6], false);
        adm_pd_pc   = adm_pd_pc   + check_phys_dipc(th_pc,   sample_configs, [1e-6, 1e-6, 1e-6], false);
        adm_pd_fbc  = adm_pd_fbc  + check_phys_dipc(th_fbc,  sample_configs, [1e-6, 1e-6, 1e-6], false);
        adm_pd_iv   = adm_pd_iv   + check_phys_dipc(th_iv,   sample_configs, [1e-6, 1e-6, 1e-6], false);
        adm_pd_pciv = adm_pd_pciv + check_phys_dipc(th_pciv, sample_configs, [1e-6, 1e-6, 1e-6], false);

        adm_mrg_iv   = adm_mrg_iv   + check_phys_dipc(th_iv,   sample_configs, [1.0, 0.01, 0.001], true);
        adm_mrg_pciv = adm_mrg_pciv + check_phys_dipc(th_pciv, sample_configs, [1.0, 0.01, 0.001], true);
    end

    fprintf('--- sigma_q = %.1e rad ---\n', sig_q);
    [b_ols, s_ols, st_ols]     = print_stats('Base-OLS', th_ols_all,  b6_gt, norm_b6, adm_ols,  M_mc);
    [b_umf, s_umf, st_umf]     = print_stats('UMF-LS',   th_umf_all,  b6_gt, norm_b6, adm_umf,  M_mc);
    [b_pc, s_pc, st_pc]        = print_stats('PC-LS',    th_pc_all,   b6_gt, norm_b6, adm_pc,   M_mc);
    [b_fbc, s_fbc, st_fbc]     = print_stats('FBC-LS',   th_fbc_all,  b6_gt, norm_b6, adm_fbc,  M_mc);
    [b_iv, s_iv, st_iv]        = print_stats('IDIM-IV',  th_iv_all,   b6_gt, norm_b6, adm_iv,   M_mc);
    [b_pciv, s_pciv, st_pciv]  = print_stats('PC-IV',    th_pciv_all, b6_gt, norm_b6, adm_pciv, M_mc);
    fprintf('  Active [any (bounds/minors)]: PC-LS=%d (%d/%d), FBC-LS=%d (%d/%d), PC-IV=%d (%d/%d)\n', ...
        act_pc, act_pc_b, act_pc_m, act_fbc, act_fbc_b, act_fbc_m, act_pciv, act_pciv_b, act_pciv_m);
    fprintf('  Admiss pure-PD (D>0): OLS=%d, UMF=%d, PC=%d, FBC=%d, IV=%d, PC-IV=%d\n', ...
        adm_pd_ols, adm_pd_umf, adm_pd_pc, adm_pd_fbc, adm_pd_iv, adm_pd_pciv);

    dipc_results.mc(n_idx).sigma_q = sig_q;
    dipc_results.mc(n_idx).ols   = merge_stat(struct('bias6', b_ols,  'spread6', s_ols,  'admiss', adm_ols,  'admiss_pd', adm_pd_ols), st_ols);
    dipc_results.mc(n_idx).umf   = merge_stat(struct('bias6', b_umf,  'spread6', s_umf,  'admiss', adm_umf,  'admiss_pd', adm_pd_umf), st_umf);
    dipc_results.mc(n_idx).pcls  = merge_stat(struct('bias6', b_pc,   'spread6', s_pc,   'admiss', adm_pc,   'admiss_pd', adm_pd_pc,  'active', act_pc,   'active_bounds', act_pc_b,   'active_minors', act_pc_m), st_pc);
    dipc_results.mc(n_idx).fbcls = merge_stat(struct('bias6', b_fbc,  'spread6', s_fbc,  'admiss', adm_fbc,  'admiss_pd', adm_pd_fbc, 'active', act_fbc,  'active_bounds', act_fbc_b,  'active_minors', act_fbc_m), st_fbc);
    dipc_results.mc(n_idx).iv    = merge_stat(struct('bias6', b_iv,   'spread6', s_iv,   'admiss', adm_iv,   'admiss_pd', adm_pd_iv,  'admiss_margins', adm_mrg_iv), st_iv);
    dipc_results.mc(n_idx).pciv  = merge_stat(struct('bias6', b_pciv, 'spread6', s_pciv, 'admiss', adm_pciv, 'admiss_pd', adm_pd_pciv,'active', act_pciv, 'active_bounds', act_pciv_b, 'active_minors', act_pciv_m, 'admiss_margins', adm_mrg_pciv), st_pciv);

    if abs(sig_q - 1e-3) < 1e-9
        dipc_results.mc_1e3_ols   = th_ols_all;
        dipc_results.mc_1e3_umf   = th_umf_all;
        dipc_results.mc_1e3_pcls  = th_pc_all;
        dipc_results.mc_1e3_fbcls = th_fbc_all;
        dipc_results.mc_1e3_iv    = th_iv_all;
        dipc_results.mc_1e3_pciv  = th_pciv_all;
        dipc_results.cov_pred_1e3 = mean(cov_pred_cur, 2);
        rep_ols = th_ols_24(:,1); rep_pc = th_pc_24(:,1); rep_fbc = th_fbc_24(:,1);
        rep_iv  = th_iv_24(:,1);  rep_pciv = th_pciv_24(:,1);
    end
end

% 20.0s Cross-Condition Simulation Evaluation (OC1 & OC2) on sigma_q = 1e-3 representative
s2_dat = load(fullfile(repo_root, 'data', 'sim_clean_oc2.mat'));
dipc_results.t2 = s2_dat.t(:);
dipc_results.d1_2 = s2_dat.d1(:); dipc_results.s2_2 = s2_dat.s2(:); dipc_results.s3_2 = s2_dat.s3(:);
dipc_results.F1_2 = s2_dat.F1s(:);
x0_oc2 = [s2_dat.d1(1); s2_dat.s2(1); s2_dat.s3(1); s2_dat.dd1(1); s2_dat.ds2(1); s2_dat.ds3(1)];

rep_names = {'ols', 'pcls', 'fbcls', 'iv', 'pciv'};
rep_ths   = {rep_ols, rep_pc, rep_fbc, rep_iv, rep_pciv};
for cn = 1:2
    if cn == 1
        cname = 'OC1'; x0c = x0_oc1; Fc = F1_clean; qgt = [d1_true, s2_true, s3_true];
    else
        cname = 'OC2'; x0c = x0_oc2; Fc = dipc_results.F1_2; qgt = [dipc_results.d1_2, dipc_results.s2_2, dipc_results.s3_2];
    end
    for mi = 1:length(rep_names)
        [Xs, ~, ok] = run_ol_sim_ca(sim_fn, accel_end_fn, x0c, Fc, rep_ths{mi});
        if ok
            dipc_results.sim_eval.(cname).(rep_names{mi}) = struct('ok', true, 'q', Xs(:,1:3), ...
                'rmse', sqrt(mean((Xs(:,1:3) - qgt).^2, 1)));
        else
            dipc_results.sim_eval.(cname).(rep_names{mi}) = struct('ok', false, 'q', [], 'rmse', [NaN NaN NaN]);
        end
    end
end

% --- Ablation A: 14-Constraint Graph-Only (p_eff = 10, no A_struct) ---
fprintf('\n=== Ablation A: 14-Constraint Graph-Only (p_eff = 10, no A_struct) ===\n');
Z14 = cstr_14.Z;
opt_dipc_14 = struct('system_type', 'dipc', 'A_eq', cstr_14.A_eq, 'sample_configs', sample_configs, ...
    'minors_fns', {cstr_14.minors_fns}, 'minor_eps', [1.0, 0.01, 0.001], 'sign_only_bounds', false);
ab14_sigs = [0, 1e-3, 2e-3];
ab14_res = repmat(struct(), length(ab14_sigs), 1);
for ai = 1:length(ab14_sigs)
    sig_q = ab14_sigs(ai);
    n_idx_orig = find(abs(noise_levels - sig_q) < 1e-12, 1);
    th14_ols = zeros(6, M_mc); th14_umf = zeros(6, M_mc); th14_pc = zeros(6, M_mc); th14_fbc = zeros(6, M_mc);
    adm14_ols = 0; adm14_umf = 0; adm14_pc = 0; adm14_fbc = 0;
    for rep = 1:M_mc
        rng(1000*n_idx_orig + rep);
        d1_n = d1_true + sig_q * randn(N, 1);
        s2_n = s2_true + sig_q * randn(N, 1);
        s3_n = s3_true + sig_q * randn(N, 1);
        F1_n = F1_clean + sigma_F * (sig_q > 0) * randn(N, 1);
        [d1_f2, dd1_f2, ddd1_f2] = differentiate_signal_2nd(d1_n, dt, b_fir);
        [s2_f2, ds2_f2, dds2_f2] = differentiate_signal_2nd(s2_n, dt, b_fir);
        [s3_f2, ds3_f2, dds3_f2] = differentiate_signal_2nd(s3_n, dt, b_fir);
        F1_f3 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n)));
        W_n = build_W_dipc(d1_f2(valid), dd1_f2(valid), ddd1_f2(valid), s2_f2(valid), ds2_f2(valid), dds2_f2(valid), s3_f2(valid), ds3_f2(valid), dds3_f2(valid));
        Gamma_n = [F1_f3(valid); zeros(N_val, 1); zeros(N_val, 1)];
        [d1_f1, dd1_f1] = differentiate_signal_1st(d1_n, dt, b_fir);
        [s2_f1, ds2_f1] = differentiate_signal_1st(s2_n, dt, b_fir);
        [s3_f1, ds3_f1] = differentiate_signal_1st(s3_n, dt, b_fir);
        F1_f2 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n));
        [Oa, Ob] = build_Om_ab_dipc(dd1_f1, s2_f1, ds2_f1, s3_f1, ds3_f1);
        Oaf = zeros(size(Oa)); Obf = zeros(size(Ob));
        for c = 1:24, Oaf(:,c) = filter(B1_iir, den_iir, Oa(:,c)); Obf(:,c) = filter(B2_iir, den_iir, Ob(:,c)); end
        Of_val = Oaf(idx_blk_val, :) + Obf(idx_blk_val, :);
        F1_iir = filter(B2_iir, den_iir, F1_f2);
        TauF_val = [F1_iir(valid); zeros(N_val, 1); zeros(N_val, 1)];
        th_o = Z14 * ((W_n*Z14)'*(W_n*Z14) \ ((W_n*Z14)'*Gamma_n));
        th_u = Z14 * ((Of_val*Z14)'*(Of_val*Z14) \ ((Of_val*Z14)'*TauF_val));
        th_p = opti_estimator(W_n, Gamma_n, [], opt_dipc_14).Theta;
        th_f = opti_estimator(Of_val, TauF_val, [], opt_dipc_14).Theta;
        th14_ols(:,rep) = to_base6(th_o); th14_umf(:,rep) = to_base6(th_u);
        th14_pc(:,rep)  = to_base6(th_p); th14_fbc(:,rep) = to_base6(th_f);
        adm14_ols = adm14_ols + check_phys_dipc(th_o, sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm14_umf = adm14_umf + check_phys_dipc(th_u, sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm14_pc  = adm14_pc  + check_phys_dipc(th_p, sample_configs, [1e-6, 1e-6, 1e-6], true);
        adm14_fbc = adm14_fbc + check_phys_dipc(th_f, sample_configs, [1e-6, 1e-6, 1e-6], true);
    end
    fprintf('--- 14-Constraint (p_eff=10) sigma_q = %.1e rad ---\n', sig_q);
    [b14_o, s14_o, st14_o] = print_stats('Base-OLS(14)', th14_ols, b6_gt, norm_b6, adm14_ols, M_mc);
    [b14_u, s14_u, st14_u] = print_stats('UMF-LS(14)',   th14_umf, b6_gt, norm_b6, adm14_umf, M_mc);
    [b14_p, s14_p, st14_p] = print_stats('PC-LS(14)',    th14_pc,  b6_gt, norm_b6, adm14_pc,  M_mc);
    [b14_f, s14_f, st14_f] = print_stats('FBC-LS(14)',   th14_fbc, b6_gt, norm_b6, adm14_fbc, M_mc);
    ab14_res(ai).sigma_q = sig_q;
    ab14_res(ai).ols = merge_stat(struct('bias6',b14_o,'spread6',s14_o,'admiss',adm14_ols), st14_o);
    ab14_res(ai).umf = merge_stat(struct('bias6',b14_u,'spread6',s14_u,'admiss',adm14_umf), st14_u);
    ab14_res(ai).pcls = merge_stat(struct('bias6',b14_p,'spread6',s14_p,'admiss',adm14_pc), st14_p);
    ab14_res(ai).fbcls = merge_stat(struct('bias6',b14_f,'spread6',s14_f,'admiss',adm14_fbc), st14_f);
end
dipc_results.ablation_14c = ab14_res;

% --- Ablation B: Sign-Only Bounds (>=0 / <=0, eps=1e-6, no magnitude priors) ---
fprintf('\n=== Ablation B: Sign-Only Bounds (no magnitude priors, eps=1e-6) ===\n');
opt_dipc_sign = struct('system_type', 'dipc', 'A_eq', A_eq, 'sample_configs', sample_configs, ...
    'minors_fns', {cstr.minors_fns}, 'minor_eps', [1e-6, 1e-6, 1e-6], 'sign_only_bounds', true);
absign_sigs = [1e-3, 2e-3];
absign_res = repmat(struct(), length(absign_sigs), 1);
for ai = 1:length(absign_sigs)
    sig_q = absign_sigs(ai);
    n_idx_orig = find(abs(noise_levels - sig_q) < 1e-12, 1);
    ths_pc = zeros(6, M_mc); ths_fbc = zeros(6, M_mc); ths_pciv = zeros(6, M_mc);
    adms_pc = 0; adms_fbc = 0; adms_pciv = 0;
    acts_pc = 0; acts_fbc = 0; acts_pciv = 0;
    for rep = 1:M_mc
        rng(1000*n_idx_orig + rep);
        d1_n = d1_true + sig_q * randn(N, 1);
        s2_n = s2_true + sig_q * randn(N, 1);
        s3_n = s3_true + sig_q * randn(N, 1);
        F1_n = F1_clean + sigma_F * (sig_q > 0) * randn(N, 1);
        [d1_f2, dd1_f2, ddd1_f2] = differentiate_signal_2nd(d1_n, dt, b_fir);
        [s2_f2, ds2_f2, dds2_f2] = differentiate_signal_2nd(s2_n, dt, b_fir);
        [s3_f2, ds3_f2, dds3_f2] = differentiate_signal_2nd(s3_n, dt, b_fir);
        F1_f3 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n)));
        W_n = build_W_dipc(d1_f2(valid), dd1_f2(valid), ddd1_f2(valid), s2_f2(valid), ds2_f2(valid), dds2_f2(valid), s3_f2(valid), ds3_f2(valid), dds3_f2(valid));
        W_base = W_n * Z;
        Gamma_n = [F1_f3(valid); zeros(N_val, 1); zeros(N_val, 1)];
        [d1_f1, dd1_f1] = differentiate_signal_1st(d1_n, dt, b_fir);
        [s2_f1, ds2_f1] = differentiate_signal_1st(s2_n, dt, b_fir);
        [s3_f1, ds3_f1] = differentiate_signal_1st(s3_n, dt, b_fir);
        F1_f2 = zero_phase_filt(b_fir, 1, zero_phase_filt(b_fir, 1, F1_n));
        [Oa, Ob] = build_Om_ab_dipc(dd1_f1, s2_f1, ds2_f1, s3_f1, ds3_f1);
        Oaf = zeros(size(Oa)); Obf = zeros(size(Ob));
        for c = 1:24, Oaf(:,c) = filter(B1_iir, den_iir, Oa(:,c)); Obf(:,c) = filter(B2_iir, den_iir, Ob(:,c)); end
        Of_val = Oaf(idx_blk_val, :) + Obf(idx_blk_val, :);
        F1_iir = filter(B2_iir, den_iir, F1_f2);
        TauF_val = [F1_iir(valid); zeros(N_val, 1); zeros(N_val, 1)];
        rp = opti_estimator(W_n, Gamma_n, [], opt_dipc_sign);
        rf = opti_estimator(Of_val, TauF_val, [], opt_dipc_sign);
        th_p = rp.Theta; th_f = rf.Theta;
        if rp.n_active_ineq > 0, acts_pc = acts_pc + 1; end
        if rf.n_active_ineq > 0, acts_fbc = acts_fbc + 1; end
        th_curr_c = th_f; th_pciv = th_curr_c; act_c = 0;
        for iv_k = 1:K_iv
            [X_s, A_s, ok_s] = run_ol_sim_ca(sim_fn, accel_end_fn, x0_oc1, F1_f3, th_curr_c);
            if ~ok_s, break; end
            W_sim = build_W_dipc(X_s(valid,1), X_s(valid,4), A_s(valid,1), X_s(valid,2), X_s(valid,5), A_s(valid,2), X_s(valid,3), X_s(valid,6), A_s(valid,3));
            Z_inst = W_sim * Z;
            th_unc = Z * ((Z_inst' * W_base) \ (Z_inst' * Gamma_n));
            if check_phys_dipc(th_unc, sample_configs, [1e-6, 1e-6, 1e-6], false) && ...
               th_unc(1) >= 0 && th_unc(11) >= 0 && th_unc(22) >= 0 && th_unc(17) <= 0 && th_unc(18) <= 0 && th_unc(24) <= 0
                th_new = th_unc; act_c = 0;
            else
                opt_iv = opt_dipc_sign; opt_iv.Z_inst = Z_inst; opt_iv.Theta_init = th_curr_c;
                riv = opti_estimator(W_n, Gamma_n, [], opt_iv);
                th_new = riv.Theta; act_c = riv.n_active_ineq;
            end
            if norm(th_new - th_curr_c) / max(norm(th_curr_c), 1e-12) < 1e-4, th_pciv = th_new; break; end
            th_curr_c = th_new; th_pciv = th_new;
        end
        if act_c > 0, acts_pciv = acts_pciv + 1; end
        ths_pc(:,rep) = to_base6(th_p); ths_fbc(:,rep) = to_base6(th_f); ths_pciv(:,rep) = to_base6(th_pciv);
        adms_pc   = adms_pc   + check_phys_dipc(th_p,    sample_configs, [1e-6, 1e-6, 1e-6], false);
        adms_fbc  = adms_fbc  + check_phys_dipc(th_f,    sample_configs, [1e-6, 1e-6, 1e-6], false);
        adms_pciv = adms_pciv + check_phys_dipc(th_pciv, sample_configs, [1e-6, 1e-6, 1e-6], false);
    end
    fprintf('--- Sign-Only sigma_q = %.1e rad ---\n', sig_q);
    [bs_p, ss_p, sts_p]   = print_stats('PC-LS(sign)',  ths_pc,   b6_gt, norm_b6, adms_pc,   M_mc);
    [bs_f, ss_f, sts_f]   = print_stats('FBC-LS(sign)', ths_fbc,  b6_gt, norm_b6, adms_fbc,  M_mc);
    [bs_i, ss_i, sts_i]   = print_stats('PC-IV(sign)',  ths_pciv, b6_gt, norm_b6, adms_pciv, M_mc);
    absign_res(ai).sigma_q = sig_q;
    absign_res(ai).pcls  = merge_stat(struct('bias6',bs_p,'spread6',ss_p,'admiss_pd',adms_pc,'active',acts_pc), sts_p);
    absign_res(ai).fbcls = merge_stat(struct('bias6',bs_f,'spread6',ss_f,'admiss_pd',adms_fbc,'active',acts_fbc), sts_f);
    absign_res(ai).pciv  = merge_stat(struct('bias6',bs_i,'spread6',ss_i,'admiss_pd',adms_pciv,'active',acts_pciv), sts_i);
end
dipc_results.ablation_sign_only = absign_res;

% Attach Python CLARABEL LMI export if available
py_exp = fullfile(repo_root, 'data', 'dipc_python_export.mat');
if exist(py_exp, 'file')
    dipc_results.python_export = load(py_exp);
end

out_mat = fullfile(repo_root, 'data', 'identification_results.mat');
if exist(out_mat, 'file')
    save(out_mat, 'dipc_results', '-append');
else
    save(out_mat, 'dipc_results');
end
fprintf('\nSaved DIPC results to %s\n', out_mat);

function [bias, spread, stats] = print_stats(name, arr, b6_gt, norm_b6, adm, M)
    m = mean(arr, 2);
    diff_m = m - b6_gt;
    n_diff = norm(diff_m);
    bias = n_diff / norm_b6 * 100;
    spread = sqrt(mean(sum((arr - m).^2, 1))) / norm_b6 * 100;
    % Delta-method MC SE of Bias: SE(||m - b_gt||)/||b_gt|| * 100
    cov_m = cov(arr') / M;
    if n_diff > 1e-12
        u = diff_m / n_diff;
        se_bias = sqrt(max(0, u' * cov_m * u)) / norm_b6 * 100;
    else
        se_bias = spread / sqrt(M);
    end
    err_trials = sqrt(sum((arr - b6_gt).^2, 1)) / norm_b6 * 100;
    se_mean = std(err_trials) / sqrt(M);
    err_med = median(err_trials);
    err_iqr = iqr(err_trials);
    stats = struct('se_bias', se_bias, 'se_mean', se_mean, 'err_med', err_med, 'err_iqr', err_iqr, 'err_trials', err_trials);
    fprintf('  %-12s: Bias = %6.2f%% (±%.2f%%), RMS-Spread = %5.2f%%, Med = %6.2f%% (IQR %.2f%%), Admiss = %d/%d\n', ...
        name, bias, se_bias, spread, err_med, err_iqr, adm, M);
end

function s_out = merge_stat(s_base, s_extra)
    s_out = s_base;
    fns = fieldnames(s_extra);
    for i = 1:length(fns)
        s_out.(fns{i}) = s_extra.(fns{i});
    end
end

function v6 = to_base6_abs(th)
    v6 = [th(1); th(2); th(3); th(11); th(20); th(14)];
end

function [q_f, dq_f] = differentiate_signal_1st(q, dt, b)
    q_f = zero_phase_filt(b, 1, q);
    N = length(q_f);
    dq = zeros(N, 1);
    dq(2:N-1) = (q_f(3:N) - q_f(1:N-2)) / (2*dt);
    dq(1) = dq(2); dq(N) = dq(N-1);
    dq_f = zero_phase_filt(b, 1, dq);
end

function [q_f, dq_f, ddq_f] = differentiate_signal_2nd(q, dt, b)
    [q_f, dq_f] = differentiate_signal_1st(q, dt, b);
    N = length(dq_f);
    ddq = zeros(N, 1);
    ddq(2:N-1) = (dq_f(3:N) - dq_f(1:N-2)) / (2*dt);
    ddq(1) = ddq(2); ddq(N) = ddq(N-1);
    ddq_f = zero_phase_filt(b, 1, ddq);
end

function y = zero_phase_filt(b, a, x)
    nb = length(b);
    pad = min(3*nb, length(x)-1);
    x_pad = [2*x(1) - x(pad+1:-1:2); x; 2*x(end) - x(end-1:-1:end-pad)];
    y_fwd = filter(b, a, x_pad);
    y_rev = filter(b, a, flipud(y_fwd));
    y_pad = flipud(y_rev);
    y = y_pad(pad+1:end-pad);
end

function W = build_W_dipc(d1, dd1, ddd1, s2, ds2, dds2, s3, ds3, dds3)
    L1 = [ddd1, dds2.*cos(s2), dds2.*cos(s2+s3), dds3.*cos(s2+s3), ...
          ds2.^2.*sin(s2), ds2.^2.*sin(s2+s3), ds2.*ds3.*sin(s2+s3), ds3.^2.*sin(s2+s3)];
    L2 = [ddd1.*cos(s2), ddd1.*cos(s2+s3), dds2, dds2.*cos(s3), ...
          dds3, dds3.*cos(s3), ds3.^2.*sin(s3), ds2.*ds3.*sin(s3), sin(s2), sin(s2+s3)];
    L3 = [ddd1.*cos(s2+s3), dds2, dds2.*cos(s3), dds3, ds2.^2.*sin(s3), sin(s2+s3)];
    W = blkdiag(L1, L2, L3);
end

function [Oa, Ob] = build_Om_ab_dipc(dd1, s2, ds2, s3, ds3)
    l = length(s2); z = zeros(l, 1);
    c2 = cos(s2); s2s = sin(s2); c23 = cos(s2+s3); s23 = sin(s2+s3); c3 = cos(s3); s3s = sin(s3);
    Oa1 = [dd1, ds2.*c2, ds2.*c23, ds3.*c23, z, z, z, z];
    Oa2 = [dd1.*c2, dd1.*c23, ds2, ds2.*c3, ds3, ds3.*c3, z, z, z, z];
    Oa3 = [dd1.*c23, ds2, ds2.*c3, ds3, z, z];
    Ob1 = [z, s2s.*ds2.^2, s23.*(ds2+ds3).*ds2, s23.*(ds2+ds3).*ds3, ...
           s2s.*ds2.^2, s23.*ds2.^2, s23.*ds2.*ds3, s23.*ds3.^2];
    Ob2 = [s2s.*ds2.*dd1, s23.*(ds2+ds3).*dd1, z, s3s.*ds3.*ds2, z, s3s.*ds3.^2, ...
           s3s.*ds3.^2, s3s.*ds2.*ds3, s2s, s23];
    Ob3 = [s23.*(ds2+ds3).*dd1, z, s3s.*ds3.*ds2, z, s3s.*ds2.^2, s23];
    Oa = blkdiag(Oa1, Oa2, Oa3);
    Ob = blkdiag(Ob1, Ob2, Ob3);
end

function ok = check_phys_dipc(th, configs, eps_v, check_bounds)
    if nargin < 4, check_bounds = true; end
    ok = true;
    if check_bounds
        if th(1) < 1.0 - 1e-6 || th(11) < 0.05 - 1e-6 || th(22) < 0.01 - 1e-6
            ok = false; return;
        end
        if th(17) > -1.0 + 1e-6 || th(18) > -0.5 + 1e-6 || th(24) > -0.5 + 1e-6
            ok = false; return;
        end
    end
    for sc = 1:size(configs, 1)
        s2_v = configs(sc, 1); s3_v = configs(sc, 2);
        D11 = th(1);
        D12 = th(2)*cos(s2_v) + th(3)*cos(s2_v + s3_v);
        D13 = th(4)*cos(s2_v + s3_v);
        D22 = th(11) + th(12)*cos(s3_v);
        D23 = th(13) + th(14)*cos(s3_v);
        D33 = th(22);
        d2 = D11*D22 - D12^2;
        d3 = D11*(D22*D33 - D23^2) - D12*(D12*D33 - D13*D23) + D13*(D12*D23 - D13*D22);
        if D11 < eps_v(1) || d2 < eps_v(2) || d3 < eps_v(3)
            ok = false; return;
        end
    end
end

function [xn, a1] = rk4_step_sx(x, Fk, Fk1, th, dt)
    Fm = 0.5*(Fk + Fk1);
    [k1, a1] = dipc_rhs_sx(x, Fk, th);
    [k2, ~]  = dipc_rhs_sx(x + 0.5*dt*k1, Fm, th);
    [k3, ~]  = dipc_rhs_sx(x + 0.5*dt*k2, Fm, th);
    [k4, ~]  = dipc_rhs_sx(x + dt*k3, Fk1, th);
    xn = x + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
end

function [dx, ddq] = dipc_rhs_sx(x, Fv, th)
    s2 = x(2); s3 = x(3); ds2 = x(5); ds3 = x(6);
    x1 = th(1:8); x2 = th(9:18); x3 = th(19:24);
    D = [x1(1), x1(2)*cos(s2)+x1(3)*cos(s2+s3), x1(4)*cos(s2+s3);
         x2(1)*cos(s2)+x2(2)*cos(s2+s3), x2(3)+x2(4)*cos(s3), x2(5)+x2(6)*cos(s3);
         x3(1)*cos(s2+s3), x3(2)+x3(3)*cos(s3), x3(4)];
    Cdq = [x1(5)*sin(s2)*ds2^2 + x1(6)*sin(s2+s3)*ds2^2 + x1(7)*sin(s2+s3)*ds2*ds3 + x1(8)*sin(s2+s3)*ds3^2;
           x2(7)*sin(s3)*ds3^2 + x2(8)*sin(s3)*ds2*ds3;
           x3(5)*sin(s3)*ds2^2];
    G = [0; x2(9)*sin(s2)+x2(10)*sin(s2+s3); x3(6)*sin(s2+s3)];
    ddq = D \ ([Fv; 0; 0] - Cdq - G);
    dx = [x(4:6); ddq];
end

function [X_s, A_s, ok] = run_ol_sim_ca(sim_fn, accel_end_fn, x0, F_vec, th)
    n_pts = length(F_vec);
    u_mat = [F_vec(1:end-1)'; F_vec(2:end)'; repmat(th, 1, n_pts-1)];
    [X_out, A_out] = sim_fn(x0, u_mat);
    X_s = [x0, full(X_out)]';
    a_last = full(accel_end_fn(X_s(end,:)', F_vec(end), th))';
    A_s = [full(A_out)'; a_last];
    if any(isnan(X_s(:))) || any(isinf(X_s(:))) || max(max(abs(X_s(:, 2:3)))) > 50
        ok = false;
    else
        ok = true;
    end
end
