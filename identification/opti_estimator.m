function result = opti_estimator(W, tau_vec, q_eval, opts)
    % opti_estimator: High-Performance CasADi Opti-based Physics-Constrained Least Squares (PC-LS / FBC-LS)
    % and Constrained Instrumental Variables (PC-IV) with sufficient-statistics condensation
    % and active-constraint diagnostics.
    import casadi.*

    if nargin < 4 || isempty(opts)
        opts = struct();
    end
    if ~isfield(opts, 'epsilon_pd'), opts.epsilon_pd = 1e-4; end
    if ~isfield(opts, 'use_profile_mle'), opts.use_profile_mle = true; end
    if ~isfield(opts, 'use_condensation'), opts.use_condensation = true; end

    N_total = length(tau_vec);
    np = size(W, 2);

    if ~isfield(opts, 'system_type') || isempty(opts.system_type)
        if np == 24
            opts.system_type = 'dipc';
        else
            opts.system_type = 'furuta';
        end
    end

    t_start = tic;
    opti = Opti();
    Theta = opti.variable(np, 1);

    % --- Null-space basis Z & equality matrix A_eq ---
    if isfield(opts, 'A_eq') && ~isempty(opts.A_eq)
        A_eq = full(opts.A_eq);
        Z = null(A_eq);
    elseif isfield(opts, 'A_sym') && isfield(opts, 'A_skew') && ~isempty([opts.A_sym; opts.A_skew])
        A_eq = full([opts.A_sym; opts.A_skew]);
        Z = null(A_eq);
    else
        A_eq = zeros(0, np);
        Z = eye(np);
    end
    p_eff = size(Z, 2);

    % --- Initial guess ---
    if isfield(opts, 'Theta_init') && ~isempty(opts.Theta_init)
        Theta_init = full(opts.Theta_init);
    else
        W_base_init = W * Z;
        beta_init = (W_base_init' * W_base_init + 1e-6 * eye(p_eff)) \ (W_base_init' * tau_vec);
        Theta_init = Z * beta_init;
        if strcmp(opts.system_type, 'furuta')
            Theta_init = max(1e-4, Theta_init);
        end
    end
    opti.set_initial(Theta, Theta_init);

    % --- Objective: Constrained IV vs. Profile MLE / Condensed LS ---
    if isfield(opts, 'Z_inst') && ~isempty(opts.Z_inst)
        Z_inst = full(opts.Z_inst);
        M_iv = Z_inst' * W;       % m_iv x np
        v_iv = Z_inst' * tau_vec; % m_iv x 1
        H_iv = M_iv' * M_iv;
        sc_iv = max(max(abs(H_iv(:))), 1.0);
        H_iv = H_iv / sc_iv;
        g_iv = (M_iv' * v_iv) / sc_iv;
        c_iv = (v_iv' * v_iv) / sc_iv;
        obj = Theta' * H_iv * Theta - 2 * (g_iv' * Theta) + c_iv;
        opti.minimize(obj);
    elseif opts.use_condensation
        H = W' * W;
        g = W' * tau_vec;
        c = tau_vec' * tau_vec;
        residual_sq = Theta' * H * Theta - 2 * (g' * Theta) + c;
        if opts.use_profile_mle
            obj = (N_total / 2) * log(residual_sq + 1e-12);
            opti.minimize(obj);
        else
            sigma2 = opti.variable(1, 1);
            opti.set_initial(sigma2, max(1e-6, mean((W * Theta_init - tau_vec).^2)));
            opti.subject_to(sigma2 >= 1e-8);
            obj = (N_total / 2) * log(sigma2) + (1 / (2 * sigma2)) * residual_sq;
            opti.minimize(obj);
        end
    else
        residual = W * Theta - tau_vec;
        residual_sq = residual' * residual;
        obj = (N_total / 2) * log(residual_sq + 1e-12);
        opti.minimize(obj);
    end

    % --- Linear Equality Constraints ---
    if ~isempty(A_eq)
        if isfield(opts, 'b_eq') && ~isempty(opts.b_eq)
            b_eq_vec = full(opts.b_eq);
        else
            b_eq_vec = zeros(size(A_eq, 1), 1);
        end
        opti.subject_to(A_eq * Theta == b_eq_vec);
    end

    % --- Tracked Physics Inequality Constraints (for active-set reporting) ---
    ineq_exprs = {};
    ineq_names = {};
    is_minor_mask = [];

    if strcmp(opts.system_type, 'dipc')
        % DIPC Physical Sector Bounds (magnitude priors vs sign-only ablation)
        use_sign_only = isfield(opts, 'sign_only_bounds') && opts.sign_only_bounds;
        if use_sign_only
            ineq_exprs{end+1} = Theta(1);   ineq_names{end+1} = 'x1(1)>=0';   is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = Theta(11);  ineq_names{end+1} = 'x2(3)>=0';   is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = Theta(22);  ineq_names{end+1} = 'x3(4)>=0';   is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -Theta(17); ineq_names{end+1} = 'x2(9)<=0';   is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -Theta(18); ineq_names{end+1} = 'x2(10)<=0';  is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -Theta(24); ineq_names{end+1} = 'x3(6)<=0';   is_minor_mask(end+1) = false;
        else
            ineq_exprs{end+1} = Theta(1) - 1.0;   ineq_names{end+1} = 'x1(1)>=1.0';   is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = Theta(11) - 0.05; ineq_names{end+1} = 'x2(3)>=0.05';  is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = Theta(22) - 0.01; ineq_names{end+1} = 'x3(4)>=0.01';  is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -1.0 - Theta(17); ineq_names{end+1} = 'x2(9)<=-1.0';  is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -0.5 - Theta(18); ineq_names{end+1} = 'x2(10)<=-0.5'; is_minor_mask(end+1) = false;
            ineq_exprs{end+1} = -0.5 - Theta(24); ineq_names{end+1} = 'x3(6)<=-0.5';  is_minor_mask(end+1) = false;
        end

        if isfield(opts, 'minor_eps') && length(opts.minor_eps) == 3
            eps_vec = opts.minor_eps(:)';
        else
            eps_vec = [1.0, 0.01, 0.001];
        end

        if isfield(opts, 'minors_fns') && ~isempty(opts.minors_fns)
            % Use graph-generated leading principal minor functions from extract_constraints.m
            [n_cfg, n_min] = size(opts.minors_fns);
            for sc = 1:n_cfg
                for m_idx = 1:min(n_min, length(eps_vec))
                    ineq_exprs{end+1} = opts.minors_fns{sc, m_idx}(Theta) - eps_vec(m_idx);
                    ineq_names{end+1} = sprintf('D%d_c%d', m_idx, sc);
                    is_minor_mask(end+1) = true;
                end
            end
        else
            % Fallback if minors_fns is not provided
            if isfield(opts, 'sample_configs') && ~isempty(opts.sample_configs)
                sc_pts = opts.sample_configs;
            else
                sc_pts = [0, 0; pi/4, pi/4; pi/2, 0; -pi/3, pi/6; pi, 0; pi+pi/4, -pi/4];
            end
            for sc = 1:size(sc_pts, 1)
                s2_v = sc_pts(sc, 1); s3_v = sc_pts(sc, 2);
                D11 = Theta(1);
                D12 = Theta(2)*cos(s2_v) + Theta(3)*cos(s2_v + s3_v);
                D13 = Theta(4)*cos(s2_v + s3_v);
                D22 = Theta(11) + Theta(12)*cos(s3_v);
                D23 = Theta(13) + Theta(14)*cos(s3_v);
                D33 = Theta(22);
                d2_expr = D11*D22 - D12^2;
                d3_expr = D11*(D22*D33 - D23^2) - D12*(D12*D33 - D13*D23) + D13*(D12*D23 - D13*D22);
                ineq_exprs{end+1} = D11 - eps_vec(1);     ineq_names{end+1} = sprintf('D1_c%d', sc); is_minor_mask(end+1) = true;
                ineq_exprs{end+1} = d2_expr - eps_vec(2); ineq_names{end+1} = sprintf('D2_c%d', sc); is_minor_mask(end+1) = true;
                ineq_exprs{end+1} = d3_expr - eps_vec(3); ineq_names{end+1} = sprintf('D3_c%d', sc); is_minor_mask(end+1) = true;
            end
        end
    else
        % 2-DOF Furuta Pendulum Constraints
        for idx_p = 1:5
            ineq_exprs{end+1} = Theta(idx_p) - opts.epsilon_pd;
            ineq_names{end+1} = sprintf('pi%d>=eps', idx_p);
            is_minor_mask(end+1) = false;
        end
        for idx_f = 6:min(9, np)
            ineq_exprs{end+1} = Theta(idx_f) - 1e-5;
            ineq_names{end+1} = sprintf('fric%d>=1e-5', idx_f);
            is_minor_mask(end+1) = false;
        end
        if np > 9
            for idx_af = 10:np
                ineq_exprs{end+1} = Theta(idx_af);
                ineq_names{end+1} = sprintf('asym%d>=0', idx_af);
                is_minor_mask(end+1) = false;
            end
        end
        if isfield(opts, 'sample_configs') && ~isempty(opts.sample_configs)
            q2_pts = opts.sample_configs(:, end);
            for sc = 1:length(q2_pts)
                qv = q2_pts(sc);
                D11_f = Theta(1) + Theta(2) * sin(qv)^2;
                detD_f = D11_f * Theta(4) - Theta(3)^2 * cos(qv)^2;
                ineq_exprs{end+1} = D11_f - opts.epsilon_pd;
                ineq_names{end+1} = sprintf('D1_c%d', sc);
                is_minor_mask(end+1) = true;
                ineq_exprs{end+1} = detD_f - opts.epsilon_pd;
                ineq_names{end+1} = sprintf('detD_c%d', sc);
                is_minor_mask(end+1) = true;
            end
        else
            % Global infimum Sylvester minor at q2 = 0 (min det D = th1*th4 - th3^2 >= eps)
            ineq_exprs{end+1} = Theta(1) * Theta(4) - Theta(3)^2 - opts.epsilon_pd;
            ineq_names{end+1} = 'detD_min>=eps';
            is_minor_mask(end+1) = true;
        end
    end
    is_minor_mask = logical(is_minor_mask(:));

    for ic = 1:length(ineq_exprs)
        opti.subject_to(ineq_exprs{ic} >= 0);
    end

    % --- Solver Options ---
    p_opts = struct('expand', true, 'print_time', false);
    s_opts = struct();
    s_opts.max_iter = 3000;
    s_opts.tol = 1e-9;
    s_opts.acceptable_tol = 1e-7;
    s_opts.linear_solver = 'mumps';
    s_opts.print_level = 0;
    s_opts.hessian_approximation = 'exact';

    opti.solver('ipopt', p_opts, s_opts);

    % --- Solve Problem ---
    try
        sol = opti.solve();
        Theta_hat = full(sol.value(Theta));
        res_hat = W * Theta_hat - tau_vec;

        % Evaluate active inequality constraints (slack <= 1e-6)
        slacks = zeros(length(ineq_exprs), 1);
        active_mask = false(length(ineq_exprs), 1);
        for ic = 1:length(ineq_exprs)
            slacks(ic) = full(sol.value(ineq_exprs{ic}));
            if slacks(ic) <= 1e-6
                active_mask(ic) = true;
            end
        end

        sigma2_mle = (res_hat' * res_hat) / N_total;
        sigma2_unbiased = (res_hat' * res_hat) / max(N_total - p_eff, 1);
        rmse_hat = sqrt(sigma2_unbiased);

        H_mat = W' * W;
        H_proj = Z' * H_mat * Z;
        Cov_Theta = sigma2_unbiased * (Z * (H_proj \ Z'));
        se_Theta = sqrt(max(0, diag(Cov_Theta)));

        time_elapsed = toc(t_start);

        result = struct();
        result.Theta = Theta_hat;
        result.residual = res_hat;
        result.rmse = rmse_hat;
        result.sigma2 = sigma2_unbiased;
        result.sigma2_mle = sigma2_mle;
        result.sigma2_unbiased = sigma2_unbiased;
        result.Cov = Cov_Theta;
        result.se = se_Theta;
        result.p_eff = p_eff;
        result.Z = Z;
        result.time = time_elapsed;
        result.status = 'converged';
        result.cost = sol.value(obj);
        result.iterations = sol.stats.iter_count;
        result.n_active_ineq = sum(active_mask);
        result.n_active_bounds = sum(active_mask & ~is_minor_mask);
        result.n_active_minors = sum(active_mask & is_minor_mask);
        result.active_names = ineq_names(active_mask);
        result.ineq_slacks = slacks;
    catch ME
        Theta_hat = full(opti.debug.value(Theta));
        res_hat = W * Theta_hat - tau_vec;
        sigma2_mle = (res_hat' * res_hat) / N_total;
        sigma2_unbiased = (res_hat' * res_hat) / max(N_total - p_eff, 1);

        result = struct();
        result.Theta = Theta_hat;
        result.residual = res_hat;
        result.rmse = sqrt(sigma2_unbiased);
        result.sigma2 = sigma2_unbiased;
        result.sigma2_mle = sigma2_mle;
        result.sigma2_unbiased = sigma2_unbiased;
        result.p_eff = p_eff;
        result.Z = Z;
        result.time = toc(t_start);
        result.status = 'debug';
        result.error = ME.message;
        result.n_active_ineq = 0;
        result.n_active_bounds = 0;
        result.n_active_minors = 0;
        result.active_names = {};
    end
end
