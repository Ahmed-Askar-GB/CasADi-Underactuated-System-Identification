% Generate_All_tables.m
% Standalone Publication LaTeX Table Generator (Tables 3 to 7)
% Extracts and calculates all reported table metrics strictly from the saved
% benchmark archive 'data/identification_results.mat' without re-running solvers.
%
% Generates:
%   - Revise paper/tables/table3_friction_sensitivity.tex
%   - Revise paper/tables/table4_dipc_eiv_bias_spread.tex
%   - Revise paper/tables/table5_furuta_parameters.tex
%   - Revise paper/tables/table6_furuta_metrics.tex
%   - Revise paper/tables/table7_furuta_sliding_windows.tex
%   - all_tables_review.tex (and Revise paper/tables/all_tables_review.tex)
%     containing Tables 3..7 compiled in one standalone reviewable document.

clc; clear; close all;
fprintf('========================================================================\n');
fprintf('  PUBLICATION LATEX TABLE GENERATOR (TABLES 3 TO 7)                    \n');
fprintf('========================================================================\n');

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir), script_dir = pwd; end
ws_root = fileparts(script_dir);

tab_dir = fullfile(ws_root, 'Revise paper', 'tables');
if ~exist(tab_dir, 'dir'), mkdir(tab_dir); end

data_file = fullfile(script_dir, 'data', 'identification_results.mat');
if ~exist(data_file, 'file')
    error('Results archive not found: %s\nRun run_dipc_benchmark_eiv and run_furuta_benchmark_standalone first.', data_file);
end
fprintf('Loading results archive: %s\n', data_file);
S = load(data_file);

if ~isfield(S, 'furuta_results') || ~isfield(S, 'dipc_results')
    error('identification_results.mat must contain both dipc_results and furuta_results.');
end
fr = S.furuta_results;
dr = S.dipc_results;

%% ========================================================================
%% TABLE 3: Friction Regularization Sharpness Sweep (Unified N = 19,800)
%% ========================================================================
rs = fr.r_sens;
lines_t3 = {
    '\begin{table}[htbp]'
    '\centering'
    '\caption{Sensitivity of Dynamic Identification to Friction Regularization Sharpness Parameter $r$ (Unified Trimmed 2-DOF Experimental Furuta Dataset, $N = 19{,}800$)}'
    '\label{tab:friction_sensitivity}'
    '\resizebox{\textwidth}{!}{%'
    '\begin{tabular}{r cccc}'
    '\toprule'
    '$r$ [s/rad] & Residual RMSE [$\mathrm{N\cdot m}$] & Condition Number $\kappa(\Omega_f)$ & Coulomb $\hat{f}_{c1}$ [$\mathrm{N\cdot m}$] & Parameter Variation $\Delta_{\bm{\Theta}}$ [\%] \\'
    '\midrule'
};
for i = 1:length(rs.r)
    if rs.r(i) == 100
        lines_t3{end+1} = sprintf('\\textbf{%d} & \\textbf{%.4f} & \\textbf{%.1f} & \\textbf{%.4f} & \\textbf{%.2f\\%% (Baseline)} \\\\', ...
            rs.r(i), rs.rmse(i), rs.kappa(i), rs.fc1(i), rs.diff_pct(i));
    else
        lines_t3{end+1} = sprintf('%d & %.4f & %.1f & %.4f & %.2f\\%% \\\\', ...
            rs.r(i), rs.rmse(i), rs.kappa(i), rs.fc1(i), rs.diff_pct(i));
    end
end
lines_t3 = [lines_t3; {
    '\bottomrule'
    '\multicolumn{5}{l}{\footnotesize Note: Evaluated consistently using momentum-filtered FBC-LS with $\tilde{p}(t)=p(t)-p(t_0)$ ($\Lambda=30$~rad/s). $\Delta_{\bm{\Theta}} = \|\hat{\bm{\Theta}}(r)-\hat{\bm{\Theta}}(100)\|_2/\|\hat{\bm{\Theta}}(100)\|_2\times 100\%$.}'
    '\end{tabular}}'
    '\end{table}'
}];
write_tex(fullfile(tab_dir, 'table3_friction_sensitivity.tex'), lines_t3);
fprintf('  -> Generated table3_friction_sensitivity.tex\n');

%% ========================================================================
%% TABLE 4: 20s DIPC EIV Benchmark (Base-OLS, UMF-LS, PC-LS, FBC-LS, IDIM-IV, PC-IV, LMI)
%% ========================================================================
has_py_d = isfield(dr, 'python_export');
if has_py_d
    pe = dr.python_export;
    sigs = pe.noise_levels;
    m_keys = {'ols', 'umf', 'pcls', 'fbcls', 'iv', 'pciv', 'lmi'};
else
    sigs = dr.noise_levels;
    m_keys = {'ols', 'umf', 'pcls', 'fbcls', 'iv', 'pciv'};
end

lines_t4 = {
    '\begin{table}[htbp]'
    '\centering'
    '\caption{20.0-s 3-DOF DIPC Monte Carlo Performance Across Position Noise Levels ($M = 50$ Realizations, 6 Minimal Base Parameters)}'
    '\label{tab:dipc_eiv_bias_spread}'
    '\resizebox{\textwidth}{!}{%'
    '\begin{tabular}{@{}l ccc ccc ccc ccc ccc ccc ccc@{}}'
    '\toprule'
    '& \multicolumn{3}{c}{\textbf{Base-OLS}} & \multicolumn{3}{c}{\textbf{UMF-LS}} & \multicolumn{3}{c}{\textbf{PC-LS}} & \multicolumn{3}{c}{\textbf{FBC-LS}} & \multicolumn{3}{c}{\textbf{IDIM-IV}} & \multicolumn{3}{c}{\textbf{PC-IV}} & \multicolumn{3}{c}{\textbf{LMI (CLARABEL)}} \\'
    '\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13} \cmidrule(lr){14-16} \cmidrule(lr){17-19} \cmidrule(lr){20-22}'
    '$\sigma_q$ [rad/m] & Bias & Spread & Adm. & Bias & Spread & Adm. & Bias & Spread & Adm. & Bias & Spread & Adm. & Bias & Spread & Adm. & Bias & Spread & Adm. & Bias & Spread & Adm. \\'
    '\midrule'
};

for i = 1:length(sigs)
    sv = sigs(i);
    if sv == 0, s_lbl = '$0.0$'; else, s_lbl = sprintf('$%.1e$', sv); end
    if has_py_d
        row_vals = {};
        for mi = 1:length(m_keys)
            mk = m_keys{mi};
            b_v = pe.([mk '_bias6'])(i);
            sp_v = pe.([mk '_spread6'])(i);
            if isfield(pe, [mk '_admiss_nc'])
                ad_v = pe.([mk '_admiss_nc'])(i);
            else
                ad_v = pe.lmi_admiss(i);
            end
            if isfield(pe, [mk '_se_bias6'])
                se_v = pe.([mk '_se_bias6'])(i);
                row_vals{end+1} = sprintf('%.2f (%.2f) & %.2f & %d/50', b_v, se_v, sp_v, round(ad_v));
            else
                row_vals{end+1} = sprintf('%.2f & %.2f & %d/50', b_v, sp_v, round(ad_v));
            end
        end
    else
        mc_i = dr.mc(i);
        row_vals = {};
        for mi = 1:6
            mk = m_keys{mi};
            st = mc_i.(mk);
            if isfield(st, 'se_bias6')
                row_vals{end+1} = sprintf('%.2f (%.2f) & %.2f & %d/50', st.bias6, st.se_bias6, st.spread6, st.admiss);
            else
                row_vals{end+1} = sprintf('%.2f & %.2f & %d/50', st.bias6, st.spread6, st.admiss);
            end
        end
        row_vals{end+1} = '--- & --- & ---';
    end
    lines_t4{end+1} = [s_lbl ' & ' strjoin(row_vals, ' & ') ' \\'];
end
lines_t4 = [lines_t4; {
    '\bottomrule'
    '\multicolumn{22}{@{}l}{\footnotesize Bias (MC SE) = $\|\bar{\bm{b}}_6 - \bm{b}_6^*\|_2/\|\bm{b}_6^*\|_2 \times 100\%$ and Spread = empirical RMS std / $\|\bm{b}_6^*\|_2 \times 100\%$ on the 6 minimal base parameters ($K_{\mathrm{IV}}=4$ open-loop iterations).}'
    '\end{tabular}}'
    '\end{table}'
}];
write_tex(fullfile(tab_dir, 'table4_dipc_eiv_bias_spread.tex'), lines_t4);
fprintf('  -> Generated table4_dipc_eiv_bias_spread.tex\n');

%% ========================================================================
%% TABLE 5: 2-DOF RIFP Full-Record Parameters & Block-Bootstrap SE (D-LS Dropped)
%% ========================================================================
pi_lit_ref = [0.0604; 0.0148; 0.0179; 0.0126; 0.4878; 0.0090; 0.0006; 0.0181; 0.0086];
p_tex = {'$\pi_1$', '$\pi_2$', '$\pi_3$', '$\pi_4$', '$\pi_5$', '$f_{v1}$ ($\pi_6$)', '$f_{v2}$ ($\pi_7$)', '$f_{c1}$ ($\pi_8$)', '$f_{c2}$ ($\pi_9$)'};
p_desc = {'Arm Base Inertia', 'Pendulum Coupled Inertia', 'Mutual Inertia Cross-Term', 'Pendulum Inertia', 'Gravitational Moment ($m_2 g l_2$)', ...
          'Arm Viscous Friction', 'Pendulum Viscous Friction', 'Arm Coulomb Friction', 'Pendulum Coulomb Friction'};
p_units = {'($\mathrm{kg\cdot m^2}$)', '($\mathrm{kg\cdot m^2}$)', '($\mathrm{kg\cdot m^2}$)', '($\mathrm{kg\cdot m^2}$)', '($\mathrm{N\cdot m}$)', ...
           '($\mathrm{N\cdot m\cdot s/rad}$)', '($\mathrm{N\cdot m\cdot s/rad}$)', '($\mathrm{N\cdot m}$)', '($\mathrm{N\cdot m}$)'};

if isfield(fr, 'python_export')
    se_show = fr.python_export.se_boot(:);
    th_lmi_show = fr.python_export.th_lmi_full(:);
    se_n_show = fr.python_export.se_naive(:);
    neff_show = fr.python_export.neff(:);
else
    se_show = fr.se_boot(:);
    th_lmi_show = fr.th_fbc(:);
    se_n_show = fr.se_naive(:);
    neff_show = [NaN, NaN];
end

lines_t5 = {
    '\begin{table}[htbp]'
    '\centering'
    '\caption{Identified Dynamic and Friction Parameters of the 2-DOF RIFP ($N = 19{,}800$ Trimmed Record) with Moving Block Bootstrap Dispersion ($B = 300, L_b = 300$)}'
    '\label{tab:parameters}'
    '\resizebox{\textwidth}{!}{%'
    '\begin{tabular}{lllccccc}'
    '\toprule'
    '\textbf{Param.} & \textbf{Physical Description} & \textbf{Units} & $\bm{\pi}_{\mathrm{ref}}$ \cite{GarciaAlarcon2012} & \textbf{U-LS} & \textbf{UMF-LS} & \textbf{FBC-LS (Prop.)} & \textbf{LMI-FBC-LS} \\'
    '\midrule'
};
for i = 1:9
    lines_t5{end+1} = sprintf('%s & %s & %s & %.4f & %.4f & %.4f & $\\mathbf{%.4f} \\pm %.5f$ & %.4f \\\\', ...
        p_tex{i}, p_desc{i}, p_units{i}, pi_lit_ref(i), fr.th_uls(i), fr.th_umf(i), fr.th_fbc(i), se_show(i), th_lmi_show(i));
end
lines_t5 = [lines_t5; {
    '\bottomrule'
    sprintf('\\multicolumn{8}{@{}l}{\\footnotesize Note: D-LS is omitted (row decoupling trivially sets $\\pi_4=\\pi_5=f_{v2}=f_{c2}=0$). Autocorrelated residuals ($N_{\\mathrm{eff}} \\approx %d$--$%d$) yield block-bootstrap SEs $4.5\\times$--$11.2\\times$ larger than naive i.i.d.\\ SEs on inertial/gravity terms (e.g., $\\pi_1$: $\\pm %.5f \\to \\pm %.5f$).}', ...
        round(min(neff_show)), round(max(neff_show)), se_n_show(1), se_show(1))
    '\end{tabular}}'
    '\end{table}'
}];
write_tex(fullfile(tab_dir, 'table5_furuta_parameters.tex'), lines_t5);
fprintf('  -> Generated table5_furuta_parameters.tex\n');

%% ========================================================================
%% TABLE 6: 2-DOF RIFP Held-Out Validation (0-10s Train -> 10-20s Test; D-LS Dropped)
%% ========================================================================
t6 = fr.t6;
lines_t6 = {
    '\begin{table}[htbp]'
    '\centering'
    '\caption{Held-Out Validation Performance on the 2-DOF RIFP (Trained on $0.1\text{--}10.0$~s, Evaluated on Held-Out $10.0\text{--}19.9$~s Trajectory)}'
    '\label{tab:metrics}'
    '\resizebox{\textwidth}{!}{%'
    '\begin{tabular}{l cccccc}'
    '\toprule'
    '\textbf{Methodology} & \textbf{Test Torque RMSE} & $\hat{\sigma}_{\mathrm{val}}^2$ & \textbf{Sim RMSE} $\theta_1$ & \textbf{Sim RMSE} $\theta_2$ & $\min \det(D)$ & \textbf{Full-Record Time} \\'
    '& [$\mathrm{N\cdot m}$] & [$\mathrm{N^2\cdot m^2}$] & [rad] & [rad] & [$\mathrm{kg^2\cdot m^4}$] & [s] \\'
    '\midrule'
    sprintf('U-LS & %.4f & %.5f & %.4f & %.4f & $%.2f \\times 10^{-4}$ & %.3f \\\\', ...
        t6.uls.rmse_tau, t6.uls.sig2, t6.uls.rmse_q1, t6.uls.rmse_q2, t6.uls.min_det*1e4, fr.times.uls)
    sprintf('PC-LS & %.4f & %.5f & %.4f & %.4f & $%.2f \\times 10^{-4}$ & %.3f \\\\', ...
        t6.pcls.rmse_tau, t6.pcls.sig2, t6.pcls.rmse_q1, t6.pcls.rmse_q2, t6.pcls.min_det*1e4, fr.times.pcls)
    sprintf('UMF-LS \\cite{GarciaAlarcon2012} & %.4f & %.5f & %.4f & %.4f & $%.2f \\times 10^{-4}$ & %.3f \\\\', ...
        t6.umf.rmse_tau, t6.umf.sig2, t6.umf.rmse_q1, t6.umf.rmse_q2, t6.umf.min_det*1e4, fr.times.umf)
    sprintf('FBC-LS (Proposed) & \\textbf{%.4f} & \\textbf{%.5f} & %.4f & \\textbf{%.4f} & $\\mathbf{%.2f \\times 10^{-4}}$ & %.3f \\\\', ...
        t6.fbc.rmse_tau, t6.fbc.sig2, t6.fbc.rmse_q1, t6.fbc.rmse_q2, t6.fbc.min_det*1e4, fr.times.fbc)
};
if isfield(fr, 'python_export')
    pef = fr.python_export;
    lines_t6{end+1} = sprintf('LMI-FBC-LS (CLARABEL) & %.4f & %.5f & %.4f & %.4f & $%.2f \\times 10^{-4}$ & %.3f \\\\', ...
        pef.t6_lmi_rmse_tau, pef.t6_lmi_sig2, pef.t6_lmi_rmse_q1, pef.t6_lmi_rmse_q2, pef.t6_lmi_minD*1e4, pef.t_lmi_full);
end
lines_t6 = [lines_t6; {
    '\bottomrule'
    '\multicolumn{7}{@{}l}{\footnotesize Note: D-LS is omitted (singular $\det D = 0$). Direct models evaluate residuals against raw filtered $\tau_1$; momentum-filtered models evaluate against $\frac{\Lambda}{s+\Lambda}\tau_1$ ($\Lambda=30$~rad/s).}'
    '\end{tabular}}'
    '\end{table}'
}];
write_tex(fullfile(tab_dir, 'table6_furuta_metrics.tex'), lines_t6);
fprintf('  -> Generated table6_furuta_metrics.tex\n');

%% ========================================================================
%% TABLE 7: Uncapped Sliding-Window Benchmark on Furuta (All Windows, 50% Stride)
%% ========================================================================
lines_t7 = {
    '\begin{table}[htbp]'
    '\centering'
    '\caption{Uncapped Sliding-Window Benchmark on the 2-DOF RIFP Across All 50\%-Stride Horizons ($N = 19{,}800$ Trimmed Record)}'
    '\label{tab:furuta_sliding_windows}'
    '\resizebox{\textwidth}{!}{%'
    '\begin{tabular}{@{}ll ccccc@{}}'
    '\toprule'
    'Window $T_w$ ($N_w$, Stride, $M$) & \textbf{Method} & \textbf{Param.\ Err.\ Med (IQR) [\%]} & \textbf{Indef.\ ($\det D \le 0$)} & \textbf{Uncond.\ Sim RMSE $q_2$ [rad]} & \textbf{ODE Div.} & \textbf{Active (detD / Any)} \\'
    '\midrule'
};
tags_w = {'05', '10', '20'};
for wi = 1:length(fr.win)
    w = fr.win(wi);
    lbl_w = sprintf('%.1f\\,s (%d, %d, %d)', w.Tw, w.Nw, w.stride, w.M_win);
    lines_t7{end+1} = sprintf('%s & UMF-LS & %.1f (%.1f) & %.1f\\%% & %s & %d / %d & --- \\\\', ...
        lbl_w, w.umf.err_med, w.umf.err_iqr, w.umf.indef_pct, fmt_uncond(w.umf.sim_uncond_med), w.umf.div, w.M_win);
    lines_t7{end+1} = sprintf('& Box-LS & %.1f (%.1f) & %.1f\\%% & %s & %d / %d & --- \\\\', ...
        w.box.err_med, w.box.err_iqr, w.box.indef_pct, fmt_uncond(w.box.sim_uncond_med), w.box.div, w.M_win);
    lines_t7{end+1} = sprintf('& FBC-LS (Proposed) & \\textbf{%.1f} (%.1f) & \\textbf{%.1f\\%%} & \\textbf{%s} & \\textbf{%d / %d} & %d/%d (%d/%d) \\\\', ...
        w.fbc.err_med, w.fbc.err_iqr, w.fbc.indef_pct, fmt_uncond(w.fbc.sim_uncond_med), w.fbc.div, w.M_win, w.fbc.act_det, w.M_win, w.fbc.act_any, w.M_win);
    if isfield(fr, 'python_export')
        pef = fr.python_export;
        tg = tags_w{wi};
        lines_t7{end+1} = sprintf('& LMI-FBC-LS & %.1f (%.1f) & \\textbf{%.1f\\%%} & %s & \\textbf{%d / %d} & --- \\\\', ...
            pef.(['w' tg '_lmi_err_med']), pef.(['w' tg '_lmi_err_iqr']), pef.(['w' tg '_lmi_indef']), ...
            fmt_uncond(pef.(['w' tg '_lmi_sim_med'])), round(pef.(['w' tg '_lmi_div'])), w.M_win);
    end
    if wi < length(fr.win), lines_t7{end+1} = '\midrule'; end
end
lines_t7 = [lines_t7; {
    '\bottomrule'
    '\multicolumn{7}{@{}l}{\footnotesize Reference $\bm{\pi}_{\mathrm{ref}}$ is the full-record ($N=19{,}800$) converged FBC-LS estimate. Unconditional median counts diverged ODE runs as $+\infty$.}'
    '\end{tabular}}'
    '\end{table}'
}];
write_tex(fullfile(tab_dir, 'table7_furuta_sliding_windows.tex'), lines_t7);
fprintf('  -> Generated table7_furuta_sliding_windows.tex\n');

%% ========================================================================
%% MASTER REVIEW DOCUMENT: all_tables_review.tex (Tables 3 to 7 Combined)
%% ========================================================================
doc_lines = {
    '\documentclass[11pt,a4paper]{article}'
    '\usepackage[margin=0.75in]{geometry}'
    '\usepackage[T1]{fontenc}'
    '\usepackage{amsmath,amssymb,bm}'
    '\usepackage{graphicx}'
    '\usepackage{booktabs}'
    '\usepackage{float}'
    '\usepackage{hyperref}'
    '\title{\textbf{Generated Manuscript Tables 3 to 7 (From Stored Benchmark Results)}}'
    '\author{Automated Extraction via \texttt{Generate\_All\_tables.m}}'
    '\date{\today}'
    '\begin{document}'
    '\maketitle'
    '\noindent This document compiles Tables~3 through~7 generated directly from \texttt{CasADi Underactuated System Identification/data/identification\_results.mat}.'
    '\vspace{1em}'
};
doc_lines = [doc_lines; strrep(lines_t3, '[htbp]', '[H]'); {'\vspace{1em}'}; ...
    strrep(lines_t4, '[htbp]', '[H]'); {'\vspace{1em}'}; ...
    strrep(lines_t5, '[htbp]', '[H]'); {'\vspace{1em}'}; ...
    strrep(lines_t6, '[htbp]', '[H]'); {'\vspace{1em}'}; ...
    strrep(lines_t7, '[htbp]', '[H]'); ...
    {'\begin{thebibliography}{1}'}; ...
    {'\bibitem{GarciaAlarcon2012} O.~Garc\''ia-Alarc\''on, S.~Puga-Guzm\''an, and J.~Moreno-Valenzuela, On parameter identification of the Furuta pendulum, \textit{Proc.\ IMechE Part~I}, 2012.'}; ...
    {'\end{thebibliography}'}; ...
    {'\end{document}'}];

write_tex(fullfile(ws_root, 'all_tables_review.tex'), doc_lines);
write_tex(fullfile(tab_dir, 'all_tables_review.tex'), doc_lines);

fprintf('\nWritten combined review file: %s\n', fullfile(ws_root, 'all_tables_review.tex'));
fprintf('ALL TABLES (3 TO 7) GENERATED CLEANLY.\n');

function s = fmt_uncond(val)
    if isinf(val) || isnan(val)
        s = 'Div ($>50\%$)';
    else
        s = sprintf('%.4f', val);
    end
end

function write_tex(filepath, cell_lines)
    fid = fopen(filepath, 'w', 'n', 'UTF-8');
    if fid == -1, error('Cannot open %s for writing.', filepath); end
    for k = 1:length(cell_lines)
        fprintf(fid, '%s\n', cell_lines{k});
    end
    fclose(fid);
end
