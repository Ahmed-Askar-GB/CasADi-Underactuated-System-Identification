% generate_dipc_quintic_ode5.m
% Generates uniform-grid (Ts = 0.001 s, T = 20.0 s) open-loop DIPC benchmark datasets
% using a piecewise C^2 multi-waypoint quintic cart trajectory and fixed-step ode5
% (5th-order Dormand-Prince Runge-Kutta) integration starting from the downward
% stable equilibrium (theta2(0) = pi, theta3(0) = 0).
%
% Produces two operating conditions:
%   - data/sim_clean.mat     (Operating Condition 1: nominal multi-waypoint quintic from downward equilibrium)
%   - data/sim_clean_oc2.mat (Operating Condition 2: distinct waypoint profile from downward equilibrium)

function generate_dipc_quintic_ode5()
    fprintf('========================================================================\n');
    fprintf('  GENERATING MULTI-WAYPOINT QUINTIC DIPC DATASETS (ode5, Ts = 0.001 s) \n');
    fprintf('========================================================================\n');

    % Physical parameters conforming to Table 1 of manuscript
    m1 = 5.40; m2 = 1.35; m3 = 1.35;
    a1 = 0.05; a2 = 0.50; a3 = 0.50;
    lc1 = 0.0; lc2 = a2/2; lc3 = a3/2;
    I2zz = 0.0284063; I3zz = 0.0284063;
    g = -9.80665;

    params = struct('m1', m1, 'm2', m2, 'm3', m3, 'a1', a1, 'a2', a2, 'a3', a3, ...
                    'lc1', lc1, 'lc2', lc2, 'lc3', lc3, 'I2zz', I2zz, 'I3zz', I3zz, 'g', g);

    coff1 = [m1+m2+m3; -(a2*m3+lc2*m2); -lc3*m3; -lc3*m3; a2*m3+lc2*m2; lc3*m3; 2*lc3*m3; lc3*m3];

    dt = 0.001;
    T_end = 20.0;
    t = (0:dt:T_end)';

    % Operating Condition 1 (Nominal Multi-Waypoint Quintic, T = 20.0 s)
    wp_t1 = [0.0, 1.1, 2.3, 3.4, 4.7, 5.9, 7.1, 8.4, 10.0, 11.3, 12.6, 13.8, 15.1, 16.4, 17.6, 18.8, 20.0];
    wp_d1 = [0.0, 0.28, -0.25, 0.30, -0.28, 0.24, -0.30, 0.22, 0.0, -0.26, 0.29, -0.27, 0.25, -0.31, 0.26, -0.20, 0.0];
    x0_1  = [pi; 0.0; 0.0; 0.0];

    % Operating Condition 2 (Distinct Waypoints from Downward Equilibrium, T = 20.0 s)
    wp_t2 = [0.0, 1.0, 2.1, 3.3, 4.4, 5.7, 6.9, 8.2, 10.0, 11.2, 12.5, 13.7, 14.9, 16.2, 17.5, 18.7, 20.0];
    wp_d2 = [0.0, -0.24, 0.28, -0.26, 0.32, -0.26, 0.24, -0.22, 0.0, 0.27, -0.29, 0.25, -0.30, 0.26, -0.24, 0.21, 0.0];
    x0_2  = [pi; 0.0; 0.0; 0.0];

    data_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'data');

    run_and_save(fullfile(data_dir, 'sim_clean.mat'),     'OC1', t, dt, wp_t1, wp_d1, x0_1, params, coff1);
    run_and_save(fullfile(data_dir, 'sim_clean_oc2.mat'), 'OC2', t, dt, wp_t2, wp_d2, x0_2, params, coff1);

    fprintf('\nAll datasets generated successfully.\n');
end

function run_and_save(out_path, label, t, dt, wp_t, wp_d, x0, p, coff1)
    N = length(t);
    d1 = zeros(N,1); dd1 = zeros(N,1); ddd1 = zeros(N,1);
    s2 = zeros(N,1); ds2 = zeros(N,1); dds2 = zeros(N,1);
    s3 = zeros(N,1); ds3 = zeros(N,1); dds3 = zeros(N,1);

    % Dormand-Prince 5th-order Runge-Kutta (ode5) Butcher tableau
    a21=1/5;
    a31=3/40; a32=9/40;
    a41=44/45; a42=-56/15; a43=32/9;
    a51=19372/6561; a52=-25360/2187; a53=64448/6561; a54=-212/729;
    a61=9017/3168; a62=-355/33; a63=46732/5247; a64=49/176; a65=-5103/18656;
    b1=35/384; b3=500/1113; b4=125/192; b5=-2187/6784; b6=11/84;
    c2=1/5; c3=3/10; c4=4/5; c5=8/9; c6=1.0;

    x = x0;
    for k = 1:N
        tk = t(k);
        [d1(k), dd1(k), ddd1(k)] = eval_quintic_scalar(tk, wp_t, wp_d);
        s2(k) = x(1); ds2(k) = x(2); s3(k) = x(3); ds3(k) = x(4);
        [a2_val, a3_val] = pend_accel(x(1), x(2), x(3), x(4), ddd1(k), p);
        dds2(k) = a2_val; dds3(k) = a3_val;

        if k == N, break; end

        k1 = [x(2); a2_val; x(4); a3_val];

        [~, ~, aq2] = eval_quintic_scalar(tk + c2*dt, wp_t, wp_d);
        x2 = x + dt*a21*k1;
        [r2_1, r2_2] = pend_accel(x2(1), x2(2), x2(3), x2(4), aq2, p);
        k2 = [x2(2); r2_1; x2(4); r2_2];

        [~, ~, aq3] = eval_quintic_scalar(tk + c3*dt, wp_t, wp_d);
        x3 = x + dt*(a31*k1 + a32*k2);
        [r3_1, r3_2] = pend_accel(x3(1), x3(2), x3(3), x3(4), aq3, p);
        k3 = [x3(2); r3_1; x3(4); r3_2];

        [~, ~, aq4] = eval_quintic_scalar(tk + c4*dt, wp_t, wp_d);
        x4 = x + dt*(a41*k1 + a42*k2 + a43*k3);
        [r4_1, r4_2] = pend_accel(x4(1), x4(2), x4(3), x4(4), aq4, p);
        k4 = [x4(2); r4_1; x4(4); r4_2];

        [~, ~, aq5] = eval_quintic_scalar(tk + c5*dt, wp_t, wp_d);
        x5 = x + dt*(a51*k1 + a52*k2 + a53*k3 + a54*k4);
        [r5_1, r5_2] = pend_accel(x5(1), x5(2), x5(3), x5(4), aq5, p);
        k5 = [x5(2); r5_1; x5(4); r5_2];

        [~, ~, aq6] = eval_quintic_scalar(tk + c6*dt, wp_t, wp_d);
        x6 = x + dt*(a61*k1 + a62*k2 + a63*k3 + a64*k4 + a65*k5);
        [r6_1, r6_2] = pend_accel(x6(1), x6(2), x6(3), x6(4), aq6, p);
        k6 = [x6(2); r6_1; x6(4); r6_2];

        x = x + dt*(b1*k1 + b3*k3 + b4*k4 + b5*k5 + b6*k6);
    end

    % Analytical generalized cart force F1s
    L1 = [ddd1, dds2.*cos(s2), dds2.*cos(s2+s3), dds3.*cos(s2+s3), ...
          ds2.^2.*sin(s2), ds2.^2.*sin(s2+s3), ds2.*ds3.*sin(s2+s3), ds3.^2.*sin(s2+s3)];
    F1s = L1 * coff1;

    % Verify passive row residual identically zero
    L2 = [ddd1.*cos(s2), ddd1.*cos(s2+s3), dds2, dds2.*cos(s3), ...
          dds3, dds3.*cos(s3), ds3.^2.*sin(s3), ds2.*ds3.*sin(s3), sin(s2), sin(s2+s3)];
    L3 = [ddd1.*cos(s2+s3), dds2, dds2.*cos(s3), dds3, ds2.^2.*sin(s3), sin(s2+s3)];
    coff2 = [-(p.lc2*p.m2+p.a2*p.m3); -p.lc3*p.m3; p.I2zz+p.I3zz+p.a2^2*p.m3+p.lc2^2*p.m2+p.lc3^2*p.m3; ...
             2*p.a2*p.lc3*p.m3; p.I3zz+p.lc3^2*p.m3; p.a2*p.lc3*p.m3; -p.a2*p.lc3*p.m3; -2*p.a2*p.lc3*p.m3; ...
             p.g*p.lc2*p.m2+p.a2*p.g*p.m3; p.g*p.lc3*p.m3];
    coff3 = [-p.lc3*p.m3; p.I3zz+p.lc3^2*p.m3; p.a2*p.lc3*p.m3; p.I3zz+p.lc3^2*p.m3; p.a2*p.lc3*p.m3; p.g*p.lc3*p.m3];
    res_passive = max(abs([L2*coff2; L3*coff3]));

    % Verify full 20.0-s open-loop force-driven forward simulation consistency
    [rmse_ol] = verify_open_loop_ode5(t, dt, [d1(1); s2(1); s3(1)], [dd1(1); ds2(1); ds3(1)], F1s, ...
                                      d1, s2, s3, [coff1; coff2; coff3]);

    fprintf('[%s] N=%d, dt=%.4f s, max|dt-0.001|=%.2e | d1=[%.2f, %.2f] m, s2-pi=[%.2f, %.2f] rad, s3=[%.2f, %.2f] rad, F1=[%.1f, %.1f] N\n', ...
        label, N, dt, max(abs(diff(t)-dt)), min(d1), max(d1), min(s2-pi), max(s2-pi), min(s3), max(s3), min(F1s), max(F1s));
    fprintf('       max passive EOM residual = %.3e | 20s open-loop forward check RMSE (d1,s2,s3) = (%.2e, %.2e, %.2e)\n', ...
        res_passive, rmse_ol(1), rmse_ol(2), rmse_ol(3));

    save(out_path, 't', 'd1', 'dd1', 'ddd1', 's2', 'ds2', 'dds2', 's3', 'ds3', 'dds3', 'F1s', 'wp_t', 'wp_d', 'x0');
    fprintf('       Saved %s\n', out_path);
end

function [d, dd, ddd] = eval_quintic_scalar(ti, wp_t, wp_d)
    n_seg = length(wp_t) - 1;
    idx = n_seg;
    for j = 1:n_seg
        if ti <= wp_t(j+1)
            idx = j;
            break;
        end
    end
    t0 = wp_t(idx); t1 = wp_t(idx+1);
    Tseg = t1 - t0;
    u = min(max((ti - t0)/Tseg, 0.0), 1.0);
    delta = wp_d(idx+1) - wp_d(idx);
    u2 = u*u; u3 = u2*u;
    d   = wp_d(idx) + delta*(10*u3 - 15*u3*u + 6*u3*u2);
    dd  = (delta/Tseg)*(30*u2 - 60*u3 + 30*u3*u);
    ddd = (delta/(Tseg*Tseg))*(60*u - 180*u2 + 120*u3);
end

function [dds2, dds3] = pend_accel(s2, ds2, s3, ds3, ddd1, p)
    c_22_base = p.I2zz + p.I3zz + p.a2^2*p.m3 + p.lc2^2*p.m2 + p.lc3^2*p.m3;
    c_23_base = p.I3zz + p.lc3^2*p.m3;
    c_33 = p.I3zz + p.lc3^2*p.m3;
    k_m = p.a2*p.lc3*p.m3;
    k_12 = p.lc2*p.m2 + p.a2*p.m3;
    k_13 = p.lc3*p.m3;

    cs3 = cos(s3); ss3 = sin(s3);
    cs2 = cos(s2); ss2 = sin(s2);
    cs23 = cos(s2+s3); ss23 = sin(s2+s3);

    D22 = c_22_base + 2*k_m*cs3;
    D23 = c_23_base + k_m*cs3;
    D33 = c_33;
    D12 = -k_12*cs2 - k_13*cs23;
    D13 = -k_13*cs23;

    C2 = -k_m*ss3*ds3^2 - 2*k_m*ss3*ds2*ds3;
    C3 = k_m*ss3*ds2^2;
    G2 = p.g*k_12*ss2 + p.g*k_13*ss23;
    G3 = p.g*k_13*ss23;

    r2 = -D12*ddd1 - C2 - G2;
    r3 = -D13*ddd1 - C3 - G3;
    detD = D22*D33 - D23^2;
    dds2 = (D33*r2 - D23*r3) / detD;
    dds3 = (-D23*r2 + D22*r3) / detD;
end

function rmse = verify_open_loop_ode5(t, dt, q0, dq0, F1s, d1_ref, s2_ref, s3_ref, th)
    N = length(t);
    x = [q0; dq0];
    q_sim = zeros(N, 3);
    q_sim(1, :) = q0';
    for k = 1:N-1
        Fk = F1s(k);
        Fmid = 0.5*(F1s(k) + F1s(k+1));
        Fk1 = F1s(k+1);
        k1 = ol_rhs(x, Fk, th);
        k2 = ol_rhs(x + 0.5*dt*k1, Fmid, th);
        k3 = ol_rhs(x + 0.5*dt*k2, Fmid, th);
        k4 = ol_rhs(x + dt*k3, Fk1, th);
        x = x + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
        q_sim(k+1, :) = x(1:3)';
    end
    rmse = [sqrt(mean((q_sim(:,1)-d1_ref).^2)), sqrt(mean((q_sim(:,2)-s2_ref).^2)), sqrt(mean((q_sim(:,3)-s3_ref).^2))];
end

function dx = ol_rhs(x, F1, th)
    q = x(1:3); dq = x(4:6);
    s2 = q(2); s3 = q(3); ds2 = dq(2); ds3 = dq(3);
    x1 = th(1:8); x2 = th(9:18); x3 = th(19:24);
    D = [x1(1), x1(2)*cos(s2)+x1(3)*cos(s2+s3), x1(4)*cos(s2+s3);
         x2(1)*cos(s2)+x2(2)*cos(s2+s3), x2(3)+x2(4)*cos(s3), x2(5)+x2(6)*cos(s3);
         x3(1)*cos(s2+s3), x3(2)+x3(3)*cos(s3), x3(4)];
    Cdq = [x1(5)*sin(s2)*ds2^2 + x1(6)*sin(s2+s3)*ds2^2 + x1(7)*sin(s2+s3)*ds2*ds3 + x1(8)*sin(s2+s3)*ds3^2;
           x2(7)*sin(s3)*ds3^2 + x2(8)*sin(s3)*ds2*ds3;
           x3(5)*sin(s3)*ds2^2];
    G = [0; x2(9)*sin(s2)+x2(10)*sin(s2+s3); x3(6)*sin(s2+s3)];
    ddq = D \ ([F1; 0; 0] - Cdq - G);
    dx = [dq; ddq];
end
