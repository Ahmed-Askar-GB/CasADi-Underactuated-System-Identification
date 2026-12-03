function y = eval_quintic_vec(t_val)
    % eval_quintic_vec: Analytical OC1 multi-waypoint quintic [d1; dd1; ddd1] at time t_val (T = 20.0 s)
    wp_t = [0.0, 1.1, 2.3, 3.4, 4.7, 5.9, 7.1, 8.4, 10.0, 11.3, 12.6, 13.8, 15.1, 16.4, 17.6, 18.8, 20.0];
    wp_d = [0.0, 0.28, -0.25, 0.30, -0.28, 0.24, -0.30, 0.22, 0.0, -0.26, 0.29, -0.27, 0.25, -0.31, 0.26, -0.20, 0.0];

    n_seg = length(wp_t) - 1;
    idx = n_seg;
    for j = 1:n_seg
        if t_val <= wp_t(j+1)
            idx = j;
            break;
        end
    end
    t0 = wp_t(idx); t1 = wp_t(idx+1);
    Tseg = t1 - t0;
    u = min(max((t_val - t0) / Tseg, 0.0), 1.0);
    delta = wp_d(idx+1) - wp_d(idx);
    u2 = u*u; u3 = u2*u;

    d   = wp_d(idx) + delta*(10*u3 - 15*u3*u + 6*u3*u2);
    dd  = (delta / Tseg) * (30*u2 - 60*u3 + 30*u3*u);
    ddd = (delta / (Tseg*Tseg)) * (60*u - 180*u2 + 120*u3);
    y = [d; dd; ddd];
end
