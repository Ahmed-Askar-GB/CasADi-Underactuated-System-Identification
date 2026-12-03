% run_furuta_benchmark_standalone.m
% Standalone runner for Benchmark 2 (Task 4 Overhaul):
% 2-DOF Rotary Inverted Furuta Pendulum (RIFP) Experimental Hardware Benchmark
%   - Unified N = 19,800 trimmed dataset (t = [0.100, 19.899] s, dt = 1 ms)
%   - Evaluates U-LS, PC-LS, UMF-LS, Box-Bounded LS, and FBC-LS (D-LS omitted; singular det(D)=0)
%   - Moving Block Bootstrap (B=300, Lb=300) vs Naive White-Noise SE
%   - Held-Out 0-10s Train / 10-20s Test Split & Open-Loop RK4 Simulation
%   - Full Sliding-Window Benchmark (Tw = 0.5, 1.0, 2.0 s, 50% stride, M = 78, 38, 18)

clc; clear; close all;
fprintf('========================================================================\n');
fprintf('  BENCHMARK 2: 2-DOF FURUTA PENDULUM EXPERIMENTAL STUDY (TASK 4)        \n');
fprintf('========================================================================\n\n');

addpath('core', 'models', 'identification', 'data');
import casadi.*

%% 1. Ingest Experimental Hardware Data (Unified N = 19,800 Trimmed)
fprintf('[Step 1/5] Loading and Preprocessing Experimental Trajectory Data...\n');
data_file = fullfile('data', 'furutadataexp.mat');
if ~exist(data_file, 'file')
    data_file = fullfile('..', 'Furuta pendulum', 'furutadataexp.mat');
end
[diff_data, filter_data] = load_furuta_data(data_file);

N = diff_data.N;
T = diff_data.T;
t = diff_data.t;
q = diff_data.q;
dq = diff_data.dq;
ddq = diff_data.ddq;
tau = diff_data.tau;
r_smooth = 100.0;

fprintf('  Ingested N=%d trimmed samples (T_s = %.3f ms, t=[%.3f, %.3f] s).\n', N, T*1000, t(1), t(end));

%% 2. Full-Record Identification & Block Bootstrap SE (B=300, Lb=300)
fprintf('\n[Step 2/5] Full-Record Identification & Moving Block Bootstrap SE...\n');
[W_dir_all, tau_dir_all] = build_furuta_direct_vec(q(:,2), dq(:,1), dq(:,2), ddq(:,1), ddq(:,2), tau(:,1), tau(:,2), r_smooth);

bench_direct_all = benchmark_solvers(W_dir_all, tau_dir_all, []);
th_uls_all = bench_direct_all.ls.Theta;

opt_opts = struct('Nc', 25, 'epsilon_pd', 1e-4, 'r_smooth', r_smooth, 'system_type', 'furuta');
res_pcls_all = opti_estimator(W_dir_all, tau_dir_all, q, opt_opts);
th_pcls_all = res_pcls_all.Theta;

bench_flt_all = benchmark_solvers([], [], filter_data, r_smooth);
th_umf_all = bench_flt_all.aguilar.Theta;
Off_all = bench_flt_all.aguilar.Off;
TauF_all = bench_flt_all.aguilar.TauF;

res_fbc_all = opti_estimator(Off_all, TauF_all, [filter_data.qf1, filter_data.qf2], opt_opts);
th_fbc_all = res_fbc_all.Theta;
t_uls_all = bench_direct_all.ls.time;
t_pcls_all = res_pcls_all.time;
t_umf_all = bench_flt_all.aguilar.time;
t_fbc_all = res_fbc_all.time;

% Naive SE vs Moving Block Bootstrap (B = 300, Lb = 300)
res_all = Off_all * th_fbc_all - TauF_all;
sig2_all = (res_all' * res_all) / (length(TauF_all) - 9);
H_all = Off_all' * Off_all;
se_naive = sqrt(diag(sig2_all * inv(H_all)));

Of1_all = Off_all(1:N, :); Of2_all = Off_all(N+1:2*N, :);
uf1_all = TauF_all(1:N);   uf2_all = TauF_all(N+1:2*N);
rng(42);
B_boot = 300; Lb = 300;
n_blk = ceil(N / Lb);
boot_th = zeros(B_boot, 9);
for b = 1:B_boot
    starts = randi(N - Lb + 1, n_blk, 1);
    idx_b = zeros(n_blk * Lb, 1);
    for k = 1:n_blk
        idx_b((k-1)*Lb + (1:Lb)) = starts(k):(starts(k)+Lb-1);
    end
    idx_b = idx_b(1:N);
    Off_b = [Of1_all(idx_b, :); Of2_all(idx_b, :)];
    Tau_b = [uf1_all(idx_b); uf2_all(idx_b)];
    boot_th(b, :) = (Off_b \ Tau_b)';
end
se_boot = std(boot_th, 0, 1)';

p_names = {'pi_1', 'pi_2', 'pi_3', 'pi_4', 'pi_5', 'f_v1', 'f_v2', 'f_c1', 'f_c2'};
fprintf('  Full-Record Parameters & SEs (FBC-LS):\n');
for i = 1:9
    fprintf('    %-5s: U-LS=%7.4f | UMF-LS=%7.4f | FBC-LS=%7.4f | Naive=+-%.5f | Boot=+-%.5f (%.1fx)\n', ...
        p_names{i}, th_uls_all(i), th_umf_all(i), th_fbc_all(i), se_naive(i), se_boot(i), se_boot(i)/se_naive(i));
end

%% 3. Held-Out Validation Split (Train: 0.1-10.0s, Test: 10.0-19.9s)
fprintf('\n[Step 3/5] Held-Out Validation (Train: 0-10s, Test: 10-20s)...\n');
N_tr = floor(N / 2);
fd_tr = slice_filter_data(filter_data, 1:N_tr);
fd_te = slice_filter_data(filter_data, (N_tr+1):N);

[W_tr, tau_tr] = build_furuta_direct_vec(q(1:N_tr,2), dq(1:N_tr,1), dq(1:N_tr,2), ddq(1:N_tr,1), ddq(1:N_tr,2), tau(1:N_tr,1), tau(1:N_tr,2), r_smooth);
[W_te, tau_te] = build_furuta_direct_vec(q(N_tr+1:N,2), dq(N_tr+1:N,1), dq(N_tr+1:N,2), ddq(N_tr+1:N,1), ddq(N_tr+1:N,2), tau(N_tr+1:N,1), tau(N_tr+1:N,2), r_smooth);

bf_tr = benchmark_solvers([], [], fd_tr, r_smooth);
bf_te = benchmark_solvers([], [], fd_te, r_smooth);
Off_tr = bf_tr.aguilar.Off; TauF_tr = bf_tr.aguilar.TauF;
Off_te = bf_te.aguilar.Off; TauF_te = bf_te.aguilar.TauF;

th_uls_tr = W_tr \ tau_tr;
th_pcls_tr = opti_estimator(W_tr, tau_tr, q(1:N_tr,:), opt_opts).Theta;
th_umf_tr = bf_tr.aguilar.Theta;
th_fbc_tr = opti_estimator(Off_tr, TauF_tr, [fd_tr.qf1, fd_tr.qf2], opt_opts).Theta;

t_te = t(N_tr+1:N); u_te = tau(N_tr+1:N, 1); q_te = q(N_tr+1:N, :); dq_te = dq(N_tr+1:N, :);
methods_t6 = {'U-LS', 'PC-LS', 'UMF-LS', 'FBC-LS'};
th_list_t6 = {th_uls_tr, th_pcls_tr, th_umf_tr, th_fbc_tr};
is_flt_t6  = [false, false, true, true];
t6_struct  = struct();
t6_fields  = {'uls', 'pcls', 'umf', 'fbc'};

for m = 1:4
    thm = th_list_t6{m};
    if is_flt_t6(m)
        res_m = Off_te * thm - TauF_te;
    else
        res_m = W_te * thm - tau_te;
    end
    rmse_t = sqrt(mean(res_m.^2));
    sig2_t = mean(res_m.^2);
    [~, qs_te, ~, sm] = simulate_furuta(thm, t_te, u_te, q_te, dq_te, r_smooth);
    md = min_det_D_furuta(thm);
    fprintf('  %-8s: Test Torque RMSE=%.4f (sig2=%.5f) | Sim RMSE q1=%.4f, q2=%.4f rad | min_det=%.2e\n', ...
        methods_t6{m}, rmse_t, sig2_t, sm.rmse_q1, sm.rmse_q2, md);
    t6_struct.(t6_fields{m}) = struct('theta', thm, 'rmse_tau', rmse_t, 'sig2', sig2_t, ...
        'rmse_q1', sm.rmse_q1, 'rmse_q2', sm.rmse_q2, 'min_det', md, 'q_sim', qs_te);
end

%% 4. Full Sliding-Window Study (50% Stride, All Windows: Tw = 0.5, 1.0, 2.0 s)
fprintf('\n[Step 4/5] Full Sliding-Window Benchmark (All Windows, No 25-Window Cap)...\n');
pi_ref = th_fbc_all;
pi_norm = norm(pi_ref);
Tw_list = [0.5, 1.0, 2.0];

for w_i = 1:length(Tw_list)
    Tw = Tw_list(w_i);
    Nw = round(Tw / T);
    stride = floor(Nw / 2);
    starts = 1:stride:(N - Nw + 1);
    M_win = length(starts);

    err_umf = zeros(M_win,1); err_box = zeros(M_win,1); err_fbc = zeros(M_win,1);
    sim_umf = inf(M_win,1);   sim_box = inf(M_win,1);   sim_fbc = inf(M_win,1);
    ind_umf = 0; ind_box = 0; ind_fbc = 0;
    div_umf = 0; div_box = 0; div_fbc = 0;
    act_any = 0; act_det = 0;

    for idx_w = 1:M_win
        s0 = starts(idx_w);
        rng_w = s0:(s0 + Nw - 1);
        fd_w = slice_filter_data(filter_data, rng_w);
        bf_w = benchmark_solvers([], [], fd_w, r_smooth);
        Off_w = bf_w.aguilar.Off; TauF_w = bf_w.aguilar.TauF;

        th_u = bf_w.aguilar.Theta;
        th_b = solve_furuta_box_casadi(Off_w, TauF_w);
        opts_w = opt_opts; opts_w.Theta_init = th_b;
        res_f = opti_estimator(Off_w, TauF_w, [fd_w.qf1, fd_w.qf2], opts_w);
        th_f = res_f.Theta;
        if res_f.n_active_ineq > 0, act_any = act_any + 1; end
        if any(startsWith(res_f.active_names, 'detD')), act_det = act_det + 1; end

        err_umf(idx_w) = norm(th_u - pi_ref) / pi_norm * 100;
        err_box(idx_w) = norm(th_b - pi_ref) / pi_norm * 100;
        err_fbc(idx_w) = norm(th_f - pi_ref) / pi_norm * 100;

        if min_det_D_furuta(th_u) <= 0, ind_umf = ind_umf + 1; end
        if min_det_D_furuta(th_b) <= 0, ind_box = ind_box + 1; end
        if min_det_D_furuta(th_f) <= 0, ind_fbc = ind_fbc + 1; end

        t_w = t(rng_w); u_w = tau(rng_w, 1); q_w = q(rng_w, :); dq_w = dq(rng_w, :);
        [~, qs_u, ~, sm_u] = simulate_furuta(th_u, t_w, u_w, q_w, dq_w, r_smooth);
        if any(isnan(qs_u(:))) || max(abs(qs_u(:,2))) > 50, div_umf = div_umf + 1; else, sim_umf(idx_w) = sm_u.rmse_q2; end

        [~, qs_b, ~, sm_b] = simulate_furuta(th_b, t_w, u_w, q_w, dq_w, r_smooth);
        if any(isnan(qs_b(:))) || max(abs(qs_b(:,2))) > 50, div_box = div_box + 1; else, sim_box(idx_w) = sm_b.rmse_q2; end

        [~, qs_f, ~, sm_f] = simulate_furuta(th_f, t_w, u_w, q_w, dq_w, r_smooth);
        if any(isnan(qs_f(:))) || max(abs(qs_f(:,2))) > 50, div_fbc = div_fbc + 1; else, sim_fbc(idx_w) = sm_f.rmse_q2; end
    end

    fprintf('  Tw=%.1fs (Nw=%d, stride=%d, M=%d):\n', Tw, Nw, stride, M_win);
    fprintf('    UMF-LS: ParamErr=%5.1f%% (IQR %5.1f%%) | Indef=%4.1f%% | UncondSimMed=%s (div=%d/%d)\n', ...
        median(err_umf), iqr_val(err_umf), ind_umf/M_win*100, fmt_sim(median(sim_umf)), div_umf, M_win);
    fprintf('    Box-LS: ParamErr=%5.1f%% (IQR %5.1f%%) | Indef=%4.1f%% | UncondSimMed=%s (div=%d/%d)\n', ...
        median(err_box), iqr_val(err_box), ind_box/M_win*100, fmt_sim(median(sim_box)), div_box, M_win);
    fprintf('    FBC-LS: ParamErr=%5.1f%% (IQR %5.1f%%) | Indef=%4.1f%% | UncondSimMed=%s (div=%d/%d) | Active: any=%d/%d, detD=%d/%d\n', ...
        median(err_fbc), iqr_val(err_fbc), ind_fbc/M_win*100, fmt_sim(median(sim_fbc)), div_fbc, M_win, act_any, M_win, act_det, M_win);

    win_res(w_i).Tw = Tw; win_res(w_i).Nw = Nw; win_res(w_i).stride = stride; win_res(w_i).M_win = M_win;
    win_res(w_i).umf = struct('err_med', median(err_umf), 'err_iqr', iqr_val(err_umf), 'indef_pct', ind_umf/M_win*100, ...
        'sim_uncond_med', median(sim_umf), 'sim_conv_med', median(sim_umf(isfinite(sim_umf))), 'div', div_umf);
    win_res(w_i).box = struct('err_med', median(err_box), 'err_iqr', iqr_val(err_box), 'indef_pct', ind_box/M_win*100, ...
        'sim_uncond_med', median(sim_box), 'sim_conv_med', median(sim_box(isfinite(sim_box))), 'div', div_box);
    win_res(w_i).fbc = struct('err_med', median(err_fbc), 'err_iqr', iqr_val(err_fbc), 'indef_pct', ind_fbc/M_win*100, ...
        'sim_uncond_med', median(sim_fbc), 'sim_conv_med', median(sim_fbc(isfinite(sim_fbc))), 'div', div_fbc, ...
        'act_any', act_any, 'act_det', act_det);
end

%% 5. Friction Sensitivity Sweep (Table 3) & Save Unified Results to data/identification_results.mat
r_vals = [10, 25, 50, 100, 250, 500, 1000];
r_sens = struct('r', r_vals, 'rmse', zeros(size(r_vals)), 'kappa', zeros(size(r_vals)), ...
                'fc1', zeros(size(r_vals)), 'diff_pct', zeros(size(r_vals)));
for ri = 1:length(r_vals)
    bf_r = benchmark_solvers([], [], filter_data, r_vals(ri));
    opts_r = opt_opts; opts_r.Theta_init = th_fbc_all;
    res_r = opti_estimator(bf_r.aguilar.Off, bf_r.aguilar.TauF, [filter_data.qf1, filter_data.qf2], opts_r);
    r_sens.rmse(ri) = sqrt(mean((bf_r.aguilar.Off * res_r.Theta - bf_r.aguilar.TauF).^2));
    r_sens.kappa(ri) = cond(bf_r.aguilar.Off);
    r_sens.fc1(ri) = res_r.Theta(8);
    r_sens.diff_pct(ri) = norm(res_r.Theta - th_fbc_all) / norm(th_fbc_all) * 100;
end

% Store structured Furuta results + backward-compatible Generate_All_Figures variables
idx_zoom = 1:1500;
t_zoom = t(idx_zoom);
tau_meas_zoom = uf1_all(idx_zoom);
tau_pcls_zoom = Off_all(idx_zoom, :) * th_fbc_all;
tau_ag_zoom   = Off_all(idx_zoom, :) * th_umf_all;
tau_ls_zoom   = W_dir_all(idx_zoom, :) * th_uls_all;

v_eval = linspace(-4, 4, 400)';
F1_sym = th_fbc_all(6) * v_eval + th_fbc_all(8) * tanh(r_smooth * v_eval);
F2_sym = th_fbc_all(7) * v_eval + th_fbc_all(9) * tanh(r_smooth * v_eval);
F1_asym = F1_sym; % updated with python asym delta below if available

furuta_results = struct();
furuta_results.N = N; furuta_results.T = T; furuta_results.t = t;
furuta_results.q = q; furuta_results.dq = dq; furuta_results.ddq = ddq; furuta_results.tau = tau;
furuta_results.pi_ref = th_fbc_all;
furuta_results.th_uls = th_uls_all; furuta_results.th_pcls = th_pcls_all;
furuta_results.th_umf = th_umf_all; furuta_results.th_fbc = th_fbc_all;
furuta_results.times = struct('uls', t_uls_all, 'pcls', t_pcls_all, 'umf', t_umf_all, 'fbc', t_fbc_all);
furuta_results.se_naive = se_naive; furuta_results.se_boot = se_boot;
furuta_results.t6 = t6_struct;
furuta_results.t_te = t_te; furuta_results.q_te = q_te;
furuta_results.win = win_res;
furuta_results.r_sens = r_sens;
furuta_results.t_zoom = t_zoom;
furuta_results.tau_meas_zoom = tau_meas_zoom;
furuta_results.tau_fbc_zoom = tau_pcls_zoom;
furuta_results.tau_umf_zoom = tau_ag_zoom;
furuta_results.tau_uls_zoom = tau_ls_zoom;
furuta_results.v_eval = v_eval;
furuta_results.F1_sym = F1_sym;
furuta_results.F2_sym = F2_sym;
furuta_results.F1_asym = F1_asym;

% Merge Python LMI / HAC / asym / eps & Nc sensitivity exports if present
py_fur = fullfile('data', 'furuta_python_export.mat');
if exist(py_fur, 'file')
    pe = load(py_fur);
    furuta_results.python_export = pe;
    furuta_results.F1_asym = F1_sym + pe.asym_th(10)*tanh(r_smooth*v_eval).*tanh(10*r_smooth*v_eval) + pe.asym_th(11)*v_eval.*tanh(r_smooth*v_eval);
    F1_asym = furuta_results.F1_asym;
end

% Top-level compatibility aliases for Generate_All_Figures
th_direct_ls = th_uls_all; th_aguilar = th_umf_all; th_pcls_prop = th_fbc_all;
t_val = t_te; q_val = q_te;
q_sim_pcls = t6_struct.fbc.q_sim; q_sim_ag = t6_struct.umf.q_sim; q_sim_dls = t6_struct.uls.q_sim;

out_mat = fullfile('data', 'identification_results.mat');
if exist(out_mat, 'file')
    save(out_mat, 'furuta_results', 't', 'q', 'tau', 't_zoom', 'tau_meas_zoom', ...
        'tau_pcls_zoom', 'tau_ag_zoom', 'tau_ls_zoom', 'th_direct_ls', 'th_aguilar', ...
        'th_pcls_prop', 't_val', 'q_val', 'q_sim_pcls', 'q_sim_ag', 'q_sim_dls', ...
        'v_eval', 'F1_sym', 'F1_asym', 'F2_sym', '-append');
else
    save(out_mat, 'furuta_results', 't', 'q', 'tau', 't_zoom', 'tau_meas_zoom', ...
        'tau_pcls_zoom', 'tau_ls_zoom', 'tau_ag_zoom', 'th_direct_ls', 'th_aguilar', ...
        'th_pcls_prop', 't_val', 'q_val', 'q_sim_pcls', 'q_sim_ag', 'q_sim_dls', ...
        'v_eval', 'F1_sym', 'F1_asym', 'F2_sym');
end

fprintf('\n[Step 5/5] Saved Furuta results to %s. Benchmark Complete.\n', out_mat);

%% Helpers
function [W_d, tau_d] = build_furuta_direct_vec(q2v, dq1v, dq2v, ddq1v, ddq2v, u1v, u2v, r)
    l = length(q2v); z = zeros(l, 1);
    Y1 = [ddq1v, (sin(q2v).^2).*ddq1v + sin(2*q2v).*dq1v.*dq2v, cos(q2v).*ddq2v - sin(q2v).*(dq2v.^2), ...
          z, z, dq1v, z, tanh(r*dq1v), z];
    Y2 = [z, -0.5*sin(2*q2v).*(dq1v.^2), cos(q2v).*ddq1v, ddq2v, -sin(q2v), ...
          z, dq2v, z, tanh(r*dq2v)];
    W_d = [Y1; Y2];
    tau_d = [u1v; u2v];
end

function fd = slice_filter_data(fd_full, idx)
    fd = struct();
    fd.t = fd_full.t(idx);
    fd.qf1 = fd_full.qf1(idx);
    fd.qf2 = fd_full.qf2(idx);
    fd.dq1 = fd_full.dq1(idx);
    fd.dq2 = fd_full.dq2(idx);
    fd.u1 = fd_full.u1(idx);
    fd.u2 = fd_full.u2(idx);
    fd.T = fd_full.T;
    fd.l = length(idx);
end

function md = min_det_D_furuta(th)
    qg = linspace(-pi, pi, 50);
    D11 = th(1) + th(2) * (sin(qg).^2);
    md = min(D11 * th(4) - (th(3)^2) * (cos(qg).^2));
end

function th_b = solve_furuta_box_casadi(Off, TauF)
    persistent opti_b th_v H_p g_p
    if isempty(opti_b)
        import casadi.*
        opti_b = casadi.Opti();
        th_v = opti_b.variable(9);
        H_p = opti_b.parameter(9, 9);
        g_p = opti_b.parameter(9);
        opti_b.minimize(0.5 * th_v' * H_p * th_v + g_p' * th_v);
        lb = [1e-4; -0.01; 1e-4; 1e-4; 1e-4; 0; 0; 0; 0];
        ub = [0.15; 0.05; 0.05; 0.05; 1.0; 0.05; 0.02; 0.1; 0.05];
        opti_b.subject_to(lb <= th_v <= ub);
        opti_b.solver('ipopt', struct('print_time', false), struct('print_level', 0, 'tol', 1e-9));
    end
    H = Off' * Off; g = -Off' * TauF; sc = max(max(abs(H(:))), 1.0);
    opti_b.set_value(H_p, H / sc);
    opti_b.set_value(g_p, g / sc);
    opti_b.set_initial(th_v, [0.05; 0.01; 0.01; 0.01; 0.4; 0.005; 0.001; 0.01; 0.005]);
    th_b = full(opti_b.solve().value(th_v));
end

function v = iqr_val(x)
    v = prctile_no_tb(x, 75) - prctile_no_tb(x, 25);
end

function q = prctile_no_tb(x, p)
    xs = sort(x(:));
    n = length(xs);
    pos = 1 + (n - 1) * (p / 100);
    lo = floor(pos); hi = ceil(pos);
    q = xs(lo) + (pos - lo) * (xs(hi) - xs(lo));
end

function s = fmt_sim(v)
    if isinf(v) || isnan(v)
        s = 'Div (>50%)';
    else
        s = sprintf('%.4f rad', v);
    end
end
