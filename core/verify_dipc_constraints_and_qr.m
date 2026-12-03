% verify_dipc_constraints_and_qr.m
% Task 1 Verification:
%   1. Automated constraint extraction on the 24-parameter DIPC computational graph
%      (A_sym, A_skew, A_curl, A_struct -> rank 18, p_eff = 6).
%   2. Subspace equivalence & timing comparison between AD+SVD (extract_constraints)
%      and classical QR base-parameter reduction (build_regressor).
%   3. Backward-compatibility check on the 2-DOF RIFP.

function summary = verify_dipc_constraints_and_qr()
    casadi_dir = 'C:\Users\Cloud Tech\OneDrive\Documents\MATLAB\casadi';
    if exist(casadi_dir, 'dir')
        addpath(casadi_dir);
    end
    addpath(fileparts(mfilename('fullpath')));
    import casadi.*

    fprintf('=== TASK 1: DIPC 24-PARAMETER CONSTRAINT EXTRACTION & QR COMPARISON ===\n');

    %% 1. Build 24-Parameter Subsystem-Partitioned DIPC Computational Graph
    q = SX.sym('q', 3);
    dq = SX.sym('dq', 3);
    ddq = SX.sym('ddq', 3);
    th = SX.sym('th', 24);

    s2 = q(2); s3 = q(3);
    ds2 = dq(2); ds3 = dq(3);
    x1 = th(1:8); x2 = th(9:18); x3 = th(19:24);

    D = SX.zeros(3, 3);
    D(1,1) = x1(1);
    D(1,2) = x1(2)*cos(s2) + x1(3)*cos(s2+s3);
    D(1,3) = x1(4)*cos(s2+s3);
    D(2,1) = x2(1)*cos(s2) + x2(2)*cos(s2+s3);
    D(2,2) = x2(3) + x2(4)*cos(s3);
    D(2,3) = x2(5) + x2(6)*cos(s3);
    D(3,1) = x3(1)*cos(s2+s3);
    D(3,2) = x3(2) + x3(3)*cos(s3);
    D(3,3) = x3(4);

    % Candidate Coriolis matrix implied by L1, L2, L3
    C = SX.zeros(3, 3);
    C(1,2) = x1(5)*sin(s2)*ds2 + x1(6)*sin(s2+s3)*ds2 + 0.5*x1(7)*sin(s2+s3)*ds3;
    C(1,3) = 0.5*x1(7)*sin(s2+s3)*ds2 + x1(8)*sin(s2+s3)*ds3;
    C(2,2) = 0.5*x2(8)*sin(s3)*ds3;
    C(2,3) = x2(7)*sin(s3)*ds3 + 0.5*x2(8)*sin(s3)*ds2;
    C(3,2) = x3(5)*sin(s3)*ds2;

    G = [0; x2(9)*sin(s2) + x2(10)*sin(s2+s3); x3(6)*sin(s2+s3)];

    Ddot = reshape(jtimes(D(:), q, dq), 3, 3);
    N = Ddot - 2*C;

    g_acc = -9.80665;
    A_struct = zeros(4, 24);
    A_struct(1, 12) = 1;  A_struct(1, 14) = -2;  % x2(4) == 2*x2(6) (kinematic parallel-axis)
    A_struct(2, 22) = 1;  A_struct(2, 20) = -1;  % x3(4) == x3(2) (distal link identity)
    A_struct(3, 2)  = g_acc; A_struct(3, 17) = 1; % g*x1(2) + x2(9) == 0 (first-moment gravity)
    A_struct(4, 3)  = g_acc; A_struct(4, 18) = 1; % g*x1(3) + x2(10) == 0 (first-moment gravity)

    opts = struct('A_struct', A_struct, 'scale_diag', [1.0, 0.25, 0.25]);

    t_ad_start = tic;
    cstr = extract_constraints(D, N, th, q, dq, [], G, opts);
    t_ad = toc(t_ad_start);

    fprintf('  rank(A_sym)    = %d (from D_ij = D_ji, i < j)\n', size(cstr.A_sym, 1));
    fprintf('  rank(A_skew)   = %d (from N_ij + N_ji = 0, i <= j)\n', size(cstr.A_skew, 1));
    fprintf('  rank(A_curl)   = %d (from dG_i/dq_j - dG_j/dq_i = 0)\n', size(cstr.A_curl, 1));
    fprintf('  rank([A_sym; A_skew])         = %d (p_free = %d)\n', ...
        rank([cstr.A_sym; cstr.A_skew]), 24 - rank([cstr.A_sym; cstr.A_skew]));
    fprintf('  rank([A_sym; A_skew; A_curl]) = %d (p_free = %d)\n', ...
        rank([cstr.A_sym; cstr.A_skew; cstr.A_curl]), 24 - rank([cstr.A_sym; cstr.A_skew; cstr.A_curl]));
    fprintf('  rank(A_eq total)              = %d (p_eff  = %d)\n', ...
        size(cstr.A_eq, 1), cstr.p_eff);

    % Verify ground-truth theta_gt satisfies A_eq * theta_gt == 0
    m1 = 5.4; m2 = 1.35; m3 = 1.35; a2 = 0.5; a3 = 0.5; lc2 = 0.25; lc3 = 0.25;
    I2zz = 0.0284063; I3zz = 0.0284063;
    coff1 = [m1+m2+m3; -(a2*m3+lc2*m2); -lc3*m3; -lc3*m3; a2*m3+lc2*m2; lc3*m3; 2*lc3*m3; lc3*m3];
    coff2 = [-(lc2*m2+a2*m3); -lc3*m3; I2zz+I3zz+a2^2*m3+lc2^2*m2+lc3^2*m3; 2*a2*lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; -a2*lc3*m3; -2*a2*lc3*m3; g_acc*lc2*m2+a2*g_acc*m3; g_acc*lc3*m3];
    coff3 = [-lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; I3zz+lc3^2*m3; a2*lc3*m3; g_acc*lc3*m3];
    theta_gt = [coff1; coff2; coff3];
    fprintf('  ||A_eq * theta_gt||_inf       = %.3e\n', norm(cstr.A_eq * theta_gt, inf));

    % Verify scaled vs unscaled minors at q = [0; pi/4; pi/4]
    D_val = full(cstr.D_fns{2}(theta_gt));
    fprintf('  eig(D(q_test))                = [%.4f, %.4f, %.4f]\n', eig(D_val));
    fprintf('  Raw minors [D1, D2, D3]       = [%.4f kg, %.4f kg^2 m^2, %.6f kg^3 m^4]\n', ...
        full(cstr.minors_fns{2,1}(theta_gt)), full(cstr.minors_fns{2,2}(theta_gt)), full(cstr.minors_fns{2,3}(theta_gt)));
    fprintf('  Scaled minors [D1s, D2s, D3s] = [%.4f, %.4f, %.4f] (dimensionless)\n', ...
        full(cstr.minors_scaled_fns{2,1}(theta_gt)), full(cstr.minors_scaled_fns{2,2}(theta_gt)), full(cstr.minors_scaled_fns{2,3}(theta_gt)));

    %% 2. Compare AD+SVD Subspace vs Classical QR Regrouping (build_regressor.m)
    % Construct 10-parameter coupled physical Lagrangian DIPC (without hardcoding a2 into inertial ratios,
    % so the minimal base dimension is 6, matching the 24-param candidate manifold).
    % b = [m1+m2+m3, m2*lc2+m3*a2, m3*lc3, I2zz+m2*lc2^2+m3*a2^2, I3zz+m3*lc3^2, a2*m3*lc3, ...
    %      redundant copies b7..b10 representing m_2+m_3 split / coupled terms]
    b_sx = SX.sym('b', 10);
    % b1 = m1, b2 = m2+m3, b3 = m2*lc2+m3*a2, b4 = m3*lc3, b5 = I2_eff, b6 = I3_eff, b7 = a2*m3*lc3,
    % plus 3 redundant combinations b8, b9, b10 entering linearly
    D_p = SX.zeros(3, 3);
    D_p(1,1) = b_sx(1) + b_sx(2) + b_sx(8);
    D_p(1,2) = -(b_sx(3) + b_sx(9))*cos(s2) - b_sx(4)*cos(s2+s3);
    D_p(1,3) = -b_sx(4)*cos(s2+s3);
    D_p(2,1) = D_p(1,2);
    D_p(2,2) = b_sx(5) + b_sx(6) + b_sx(10) + 2*b_sx(7)*cos(s3);
    D_p(2,3) = b_sx(6) + b_sx(10) + b_sx(7)*cos(s3);
    D_p(3,1) = D_p(1,3);
    D_p(3,2) = D_p(2,3);
    D_p(3,3) = b_sx(6) + b_sx(10);

    dDp_dq = jacobian(D_p(:), q);
    C_p = SX.zeros(3, 3);
    for i = 1:3
        for j = 1:3
            for k = 1:3
                C_p(i,j) = C_p(i,j) + 0.5*(dDp_dq((j-1)*3+i,k) + dDp_dq((k-1)*3+i,j) - dDp_dq((j-1)*3+k,i))*dq(k);
            end
        end
    end
    G_p = [0; g_acc*(b_sx(3)+b_sx(9))*sin(s2) + g_acc*b_sx(4)*sin(s2+s3); g_acc*b_sx(4)*sin(s2+s3)];

    t_qr_start = tic;
    [~, ~, Theta_def] = build_regressor(D_p, C_p, G_p, q, dq, ddq, b_sx);
    t_qr = toc(t_qr_start);

    % Compare column space of W_24 * Z_AD against W_phys_base on random trajectory samples
    rng(0);
    N_cmp = 200;
    W24_stack = zeros(3*N_cmp, 24);
    Wp_stack = zeros(3*N_cmp, 10);
    Y24_fn = Function('Y24', {q, dq, ddq}, {jacobian(D*ddq + C*dq + G, th)});
    Yp_fn  = Function('Yp', {q, dq, ddq}, {jacobian(D_p*ddq + C_p*dq + G_p, b_sx)});
    for k = 1:N_cmp
        qk = rand(3,1)*2*pi - pi;
        dqk = randn(3,1)*3;
        ddqk = randn(3,1)*10;
        W24_stack((k-1)*3+1:k*3, :) = full(Y24_fn(qk, dqk, ddqk));
        Wp_stack((k-1)*3+1:k*3, :)  = full(Yp_fn(qk, dqk, ddqk));
    end

    W_AD_base = W24_stack * cstr.Z; % 600 x 6
    W_QR_base = Wp_stack(:, Theta_def.idx_base); % 600 x r_qr

    [Q_ad, ~] = qr(W_AD_base, 'econ');
    [Q_qr, ~] = qr(W_QR_base, 'econ');
    subspace_diff = norm(Q_ad * Q_ad' - Q_qr * Q_qr', 2);

    fprintf('\n--- QR vs AD Subspace Comparison ---\n');
    fprintf('  AD+SVD effective rank p_eff = %d (time = %.3f s)\n', cstr.p_eff, t_ad);
    fprintf('  QR physical base rank r_qr  = %d (time = %.3f s)\n', Theta_def.r, t_qr);
    fprintf('  ||Pi_AD - Pi_QR||_2 (column-space projector diff) = %.3e\n', subspace_diff);
    fprintf('  cond(W24 * Z_6) = %.2f, cond(W_QR_base) = %.2f\n', cond(W_AD_base), cond(W_QR_base));

    % Print clean integer/rref representation of A_sym, A_skew, A_curl, A_struct
    fprintf('\n--- Exact RREF Constraint Rows (18 x 24) ---\n');
    A_rref = rref([cstr.A_sym; cstr.A_skew; cstr.A_curl; A_struct]);
    A_rref = A_rref(any(abs(A_rref) > 1e-8, 2), :);
    fprintf('  rref rank = %d\n', size(A_rref, 1));

    %% 3. Backward-compatibility check on 2-DOF RIFP
    q2 = SX.sym('q2', 2); dq2 = SX.sym('dq2', 2); p2 = SX.sym('p2', 5);
    D2 = [p2(1) + p2(2)*sin(q2(2))^2, p2(3)*cos(q2(2)); p2(3)*cos(q2(2)), p2(4)];
    dD2_dq = jacobian(D2(:), q2);
    C2 = SX.zeros(2,2);
    for i=1:2, for j=1:2, for k=1:2
        C2(i,j) = C2(i,j) + 0.5*(dD2_dq((j-1)*2+i,k)+dD2_dq((k-1)*2+i,j)-dD2_dq((j-1)*2+k,i))*dq2(k);
    end, end, end
    N2 = reshape(jtimes(D2(:), q2, dq2), 2, 2) - 2*C2;
    G2 = [0; -p2(5)*sin(q2(2))];
    cstr2 = extract_constraints(D2, N2, p2, q2, dq2, [], G2);
    fprintf('\n--- 2-DOF RIFP Backward-Compatibility Check ---\n');
    fprintf('  rank(A_eq) = %d, p_eff = %d\n', size(cstr2.A_eq, 1), cstr2.p_eff);

    summary = struct('cstr', cstr, 'Theta_def', Theta_def, 'subspace_diff', subspace_diff, ...
                     't_ad', t_ad, 't_qr', t_qr, 'cond_ad', cond(W_AD_base), 'cond_qr', cond(W_QR_base));
end
