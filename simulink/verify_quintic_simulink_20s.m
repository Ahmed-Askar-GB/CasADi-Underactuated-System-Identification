% verify_quintic_simulink_20s.m
% Verifies the calculated cart actuation force F1 (F1s) and trajectory states from
% Simscape Multibody (Model_under1_quintic.slx) against the analytical 20.0 s
% multi-waypoint quintic ode5 dataset (data/sim_clean.mat).
%
% Preserves the user's existing Model_under1_quintic.slx fixes (updates StopTime
% to 20.0 s only if needed) and logs a full numerical comparison.

function cmp = verify_quintic_simulink_20s()
    sim_dir = fileparts(mfilename('fullpath'));
    addpath(sim_dir);
    repo_root = fileparts(sim_dir);

    % Ensure 20.0 s analytical datasets exist and are up to date
    generate_dipc_quintic_ode5();
    ref = load(fullfile(repo_root, 'data', 'sim_clean.mat'));

    model_name = 'Model_under1_quintic';
    slx_path = fullfile(sim_dir, [model_name '.slx']);

    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    load_system(slx_path);

    % Ensure 20.0 s StopTime and fixed-step ode5 (0.001 s) without overwriting user's block fixes
    curr_stop = get_param(model_name, 'StopTime');
    curr_solver = get_param(model_name, 'Solver');
    curr_step = get_param(model_name, 'FixedStep');
    fprintf('\nLoaded %s (StopTime=%s, Solver=%s, FixedStep=%s)\n', ...
        slx_path, curr_stop, curr_solver, curr_step);

    if ~strcmp(curr_stop, '20.0')
        set_param(model_name, 'StopTime', '20.0');
        save_system(model_name, slx_path);
        fprintf('Updated StopTime -> 20.0 and saved %s\n', slx_path);
    end

    fprintf('Simulating %s for 20.0 s...\n', model_name);
    t_tic = tic;
    out = sim(model_name);
    elapsed_s = toc(t_tic);
    close_system(model_name, 0);
    fprintf('Simulation completed in %.2f s.\n', elapsed_s);

    t_slx = extract_vec(out, 't');
    fprintf('\n=== VERIFICATION: Model_under1_quintic.slx (Simscape) vs generate_dipc_quintic_ode5.m (20.0 s) ===\n');
    fprintf('  Samples: Simulink N=%d (t=[%.3f, %.3f]), Reference N=%d (t=[%.3f, %.3f]), max|dt_grid|=%.3e\n', ...
        length(t_slx), t_slx(1), t_slx(end), length(ref.t), ref.t(1), ref.t(end), max(abs(t_slx - ref.t(:))));

    vars = {'d1', 'dd1', 'ddd1', 's2', 'ds2', 'dds2', 's3', 'ds3', 'dds3', 'F1s'};
    cmp = struct();
    for i = 1:length(vars)
        v = vars{i};
        v_slx = extract_vec(out, v);
        v_ref = ref.(v)(:);
        err = v_slx - v_ref;
        max_abs = max(abs(err));
        rmse = sqrt(mean(err.^2));
        rel_l2 = norm(err) / max(norm(v_ref), 1e-12) * 100;
        fprintf('  %-5s : max|diff| = %10.3e | RMSE = %10.3e | Rel L2 = %7.4f%% | range=[%.4f, %.4f]\n', ...
            v, max_abs, rmse, rel_l2, min(v_slx), max(v_slx));
        cmp.(v) = struct('max_abs', max_abs, 'rmse', rmse, 'rel_l2', rel_l2, ...
                         'min_slx', min(v_slx), 'max_slx', max(v_slx), ...
                         'min_ref', min(v_ref), 'max_ref', max(v_ref));
    end

    % Additional dedicated F1 verification checks
    F1_slx = extract_vec(out, 'F1s');
    F1_ref = ref.F1s(:);
    fprintf('\n--- Dedicated F1 Verification ---\n');
    fprintf('  F1_slx(t=0) = %.6e N | F1_ref(t=0) = %.6e N\n', F1_slx(1), F1_ref(1));
    fprintf('  F1_slx range = [%.4f, %.4f] N | F1_ref range = [%.4f, %.4f] N\n', ...
        min(F1_slx), max(F1_slx), min(F1_ref), max(F1_ref));
    fprintf('  F1 max|diff| = %.6e N | F1 RMSE = %.6e N | F1 Rel L2 = %.6f%%\n', ...
        cmp.F1s.max_abs, cmp.F1s.rmse, cmp.F1s.rel_l2);

    % Compare Simulink F1s against analytical L1(q_slx, dq_slx, ddq_slx)*coff1
    m1 = 5.40; m2 = 1.35; m3 = 1.35; a2 = 0.50; lc2 = 0.25; lc3 = 0.25;
    coff1 = [m1+m2+m3; -(a2*m3+lc2*m2); -lc3*m3; -lc3*m3; a2*m3+lc2*m2; lc3*m3; 2*lc3*m3; lc3*m3];
    ddd1_s = extract_vec(out, 'ddd1');
    s2_s = extract_vec(out, 's2'); ds2_s = extract_vec(out, 'ds2'); dds2_s = extract_vec(out, 'dds2');
    s3_s = extract_vec(out, 's3'); ds3_s = extract_vec(out, 'ds3'); dds3_s = extract_vec(out, 'dds3');
    L1_s = [ddd1_s, dds2_s.*cos(s2_s), dds2_s.*cos(s2_s+s3_s), dds3_s.*cos(s2_s+s3_s), ...
            ds2_s.^2.*sin(s2_s), ds2_s.^2.*sin(s2_s+s3_s), ds2_s.*ds3_s.*sin(s2_s+s3_s), ds3_s.^2.*sin(s2_s+s3_s)];
    F1_L1_slx = L1_s * coff1;
    res_L1 = F1_slx - F1_L1_slx;
    fprintf('  Simulink F1s vs L1(q_slx)*theta1*: max|diff| = %.6e N | RMSE = %.6e N\n', ...
        max(abs(res_L1)), sqrt(mean(res_L1.^2)));
end

function vec = extract_vec(out, name)
    raw = out.(name);
    if isa(raw, 'timeseries')
        vec = double(raw.Data(:));
    else
        vec = double(raw(:));
    end
end
