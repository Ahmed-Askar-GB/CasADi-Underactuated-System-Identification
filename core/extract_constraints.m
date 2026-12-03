function constraints = extract_constraints(M_sx, N_sx, p_sx, q_sx, dq_sx, q_pts, G_sx, opts)
    % extract_constraints: Automated constraints for positive-definiteness & skew-symmetry
    % Extracted via Algorithmic Differentiation over the Computational Graph.
    %
    % Outputs:
    %   constraints.A_sym      - Linearly independent inertia symmetry rows (D_ij - D_ji = 0)
    %   constraints.A_skew     - Linearly independent passivity skew-symmetry rows (N_ij + N_ji = 0, i <= j)
    %   constraints.A_curl     - Conservative gravity integrability rows (dG_i/dq_j - dG_j/dq_i = 0)
    %   constraints.A_eq       - Combined linearly independent equality basis [A_sym; A_skew; A_curl; A_struct]
    %   constraints.Z          - Orthonormal null-space basis of A_eq
    %   constraints.p_eff      - Effective free parameter dimension (size(Z, 2))
    %   constraints.minors_fns - Leading principal minor functions Delta_1..Delta_n at q_pts
    %   constraints.D_fns      - Full inertia matrix functions D(q_k; p) at q_pts (for LMI/SDP)
    import casadi.*
    n = size(M_sx, 1);
    np = length(p_sx);

    if nargin < 6 || isempty(q_pts)
        q_pts = [zeros(1, n);
                 (pi/4)*eye(n);
                 -(pi/4)*eye(n);
                 (pi/2)*ones(1, n);
                 -(pi/3)*ones(1, n)];
        if n == 3
            q_pts = [q_pts; [0, pi/3, -pi/6; 0, pi/4, pi/4; 0, -pi/3, pi/6; 0, pi/2, 0]];
        elseif n == 2
            q_pts = [q_pts; [0, pi/3; 0, -pi/6; pi/4, -pi/3]];
        end
    end
    if nargin < 7, G_sx = []; end
    if nargin < 8 || isempty(opts), opts = struct(); end
    Nc = size(q_pts, 1);

    % --- C1: Symmetry Equality Constraints (D_ij(q) = D_ji(q), i < j) ---
    A_sym_raw = [];
    for i = 1:n
        for j = i+1:n
            diff_sx = M_sx(i,j) - M_sx(j,i);
            row = jacobian(diff_sx, p_sx);
            row_fn = Function('row_fn', {q_sx}, {row});
            for k = 1:Nc
                q_k = q_pts(k,:)';
                A_sym_raw = [A_sym_raw; full(row_fn(q_k))]; %#ok<AGROW>
            end
        end
    end
    constraints.A_sym = extract_svd_basis(A_sym_raw, np);

    % --- C3: Skew-Symmetry Passivity Constraints (N_ij + N_ji = 0, i <= j) ---
    % Includes diagonal i == j (dD_ii/dt - 2*C_ii = 0) and off-diagonals i < j.
    A_skew_raw = [];
    dq_test = [ones(1, n); -ones(1, n); 2*eye(n); -2*eye(n); [1:n; -(1:n)]];
    N_vel = size(dq_test, 1);
    for i = 1:n
        for j = i:n
            skew_expr = N_sx(i,j) + N_sx(j,i);
            row = jacobian(skew_expr, p_sx);
            row_fn = Function('skew_row_fn', {q_sx, dq_sx}, {row});
            for k = 1:min(Nc, 10)
                q_k = q_pts(k,:)';
                for v = 1:N_vel
                    dq_v = dq_test(v,:)';
                    A_skew_raw = [A_skew_raw; full(row_fn(q_k, dq_v))]; %#ok<AGROW>
                end
            end
        end
    end
    constraints.A_skew = extract_svd_basis(A_skew_raw, np);

    % --- C4: Conservative Gravitational Potential Integrability (dG_i/dq_j = dG_j/dq_i) ---
    A_curl_raw = [];
    if ~isempty(G_sx)
        dG_dq = jacobian(G_sx, q_sx);
        for i = 1:n
            for j = i+1:n
                curl_expr = dG_dq(i,j) - dG_dq(j,i);
                row = jacobian(curl_expr, p_sx);
                row_fn = Function('curl_row_fn', {q_sx}, {row});
                for k = 1:Nc
                    A_curl_raw = [A_curl_raw; full(row_fn(q_pts(k,:)'))]; %#ok<AGROW>
                end
            end
        end
    end
    constraints.A_curl = extract_svd_basis(A_curl_raw, np);

    % --- Combine into minimal linearly independent equality matrix A_eq ---
    A_stack = [constraints.A_sym; constraints.A_skew; constraints.A_curl];
    if isfield(opts, 'A_struct') && ~isempty(opts.A_struct)
        constraints.A_struct = opts.A_struct;
        A_stack = [A_stack; opts.A_struct];
    else
        constraints.A_struct = zeros(0, np);
    end
    constraints.A_eq = extract_svd_basis(A_stack, np);
    constraints.Z = null(constraints.A_eq);
    constraints.p_eff = size(constraints.Z, 2);

    % --- C2: Positive Definiteness: Leading Principal Minors & Matrix Evaluators ---
    % Supports optional coordinate scaling S (M_scaled = S_inv_half * M * S_inv_half)
    % so minor/eigenvalue margins have uniform dimensionless conditioning.
    if isfield(opts, 'scale_diag') && ~isempty(opts.scale_diag)
        S_inv_half = diag(1 ./ sqrt(opts.scale_diag));
        M_eval_sx = S_inv_half * M_sx * S_inv_half;
    else
        M_eval_sx = M_sx;
    end

    constraints.minors_fns = cell(Nc, n);
    constraints.minors_scaled_fns = cell(Nc, n);
    constraints.D_fns = cell(Nc, 1);
    constraints.D11_fns = cell(Nc, 1);
    constraints.detM_fns = cell(Nc, 1);

    for k = 1:Nc
        q_k = q_pts(k,:)';
        M_k = substitute(M_sx, q_sx, SX(q_k));
        constraints.D_fns{k} = Function(sprintf('D_mat_%d', k), {p_sx}, {M_k});
    end

    for m = 1:n
        sub_M = M_sx(1:m, 1:m);
        det_sub = det(sub_M);
        sub_M_sc = M_eval_sx(1:m, 1:m);
        det_sub_sc = det(sub_M_sc);
        for k = 1:Nc
            q_k = q_pts(k,:)';
            det_sub_k = substitute(det_sub, q_sx, SX(q_k));
            fn_k = Function(sprintf('minor_%d_%d', m, k), {p_sx}, {det_sub_k});
            constraints.minors_fns{k, m} = fn_k;

            det_sub_sc_k = substitute(det_sub_sc, q_sx, SX(q_k));
            constraints.minors_scaled_fns{k, m} = Function(sprintf('minor_sc_%d_%d', m, k), {p_sx}, {det_sub_sc_k});

            if m == 1
                constraints.D11_fns{k} = fn_k;
            end
            if m == n
                constraints.detM_fns{k} = fn_k;
            end
        end
    end
end

function A_basis = extract_svd_basis(A_raw, np)
    if isempty(A_raw)
        A_basis = zeros(0, np);
        return;
    end
    [~, S, V] = svd(A_raw, 'econ');
    diag_s = diag(S);
    if isempty(diag_s) || max(diag_s) == 0
        A_basis = zeros(0, np);
        return;
    end
    tol = max(size(A_raw)) * eps(max(diag_s));
    r = sum(diag_s > max(tol, 1e-9));
    if r > 0
        A_basis = V(:, 1:r)';
    else
        A_basis = zeros(0, np);
    end
end
