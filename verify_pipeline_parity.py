"""
verify_pipeline_parity.py
Automated cross-check of MATLAB vs. Python parity and subtle numerical/provenance checks
for the DIPC & Furuta system identification pipeline.

Run from workspace root:
    python "CasADi Underactuated System Identification/verify_pipeline_parity.py"
"""

import os
import json
import hashlib
import subprocess
import numpy as np
import scipy.io as sio

WS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SUB_DIR = os.path.join(WS_ROOT, "CasADi Underactuated System Identification")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:12]


def check_duplicate_files():
    print("=== 1. WORKSPACE DUPLICATE FILE CHECK ===")
    pairs = [
        ("identification/opti_estimator.m", "CasADi Underactuated System Identification/identification/opti_estimator.m"),
        ("identification/benchmark_solvers.m", "CasADi Underactuated System Identification/identification/benchmark_solvers.m"),
        ("data/load_furuta_data.m", "CasADi Underactuated System Identification/data/load_furuta_data.m"),
        ("identification/simulate_furuta.m", "CasADi Underactuated System Identification/identification/simulate_furuta.m"),
        ("core/extract_constraints.m", "CasADi Underactuated System Identification/core/extract_constraints.m"),
    ]
    for rel_a, rel_b in pairs:
        pa, pb = os.path.join(WS_ROOT, rel_a), os.path.join(WS_ROOT, rel_b)
        if not os.path.exists(pa) and os.path.exists(pb):
            print(f"  [SINGLE SOURCE OK] Active copy only: {rel_b} ({os.path.getsize(pb)} B)")
            continue
        if not os.path.exists(pb):
            print(f"  [MISSING ACTIVE] {rel_b}")
            continue
        ha, hb = sha256(pa), sha256(pb)
        status = "IDENTICAL" if ha == hb else "DIFFERS (STALE ROOT RISK)"
        print(f"  [{status}] {rel_a} ({os.path.getsize(pa)} B) vs {rel_b} ({os.path.getsize(pb)} B)")


def run_matlab_probe():
    print("\n=== 2. RUNNING MATLAB PROBE ON load_furuta_data & identification_results.mat ===")
    tmp_mat = os.path.join(SUB_DIR, "data", "_parity_probe_tmp.mat").replace("\\", "/")
    sub_esc = SUB_DIR.replace("\\", "/")
    ml_code = (
        f"cd('{sub_esc}'); "
        "addpath('core','models','identification','data'); "
        "[dd, fd] = load_furuta_data('data/furutadataexp.mat'); "
        "S = load('data/identification_results.mat'); "
        "fr = S.furuta_results; dr = S.dipc_results; "
        "ml_t = dd.t; ml_q = dd.q; ml_dq = dd.dq; ml_dqf = dd.dqf; ml_ddq = dd.ddq; ml_tau = dd.tau; "
        "fr_th_uls = fr.th_uls; fr_th_umf = fr.th_umf; fr_th_fbc = fr.th_fbc; "
        "fr_se_naive = fr.se_naive; fr_se_boot = fr.se_boot; "
        "fr_t6_fbc = fr.t6.fbc.theta; fr_t6_umf = fr.t6.umf.theta; "
        "fr_t6_uls = fr.t6.uls.theta; fr_t6_pcls = fr.t6.pcls.theta; "
        "fr_r_rmse = fr.r_sens.rmse; fr_r_kappa = fr.r_sens.kappa; fr_r_fc1 = fr.r_sens.fc1; "
        "fr_win = fr.win; "
        "dr_mc = dr.mc; dr_sim_OC1_ok = [dr.sim_eval.OC1.ols.ok, dr.sim_eval.OC1.pcls.ok, dr.sim_eval.OC1.fbcls.ok, dr.sim_eval.OC1.iv.ok, dr.sim_eval.OC1.pciv.ok]; "
        "dr_sim_OC2_ok = [dr.sim_eval.OC2.ols.ok, dr.sim_eval.OC2.pcls.ok, dr.sim_eval.OC2.fbcls.ok, dr.sim_eval.OC2.iv.ok, dr.sim_eval.OC2.pciv.ok]; "
        "dr_sim_OC1_fbcls_rmse = dr.sim_eval.OC1.fbcls.rmse; "
        "dr_sim_OC2_fbcls_rmse = dr.sim_eval.OC2.fbcls.rmse; "
        "dr_sim_OC1_pciv_rmse = dr.sim_eval.OC1.pciv.rmse; "
        "dr_sim_OC2_pciv_rmse = dr.sim_eval.OC2.pciv.rmse; "
        f"save('{tmp_mat}', 'ml_t','ml_q','ml_dq','ml_dqf','ml_ddq','ml_tau',"
        "'fr_th_uls','fr_th_umf','fr_th_fbc','fr_se_naive','fr_se_boot',"
        "'fr_t6_fbc','fr_t6_umf','fr_t6_uls','fr_t6_pcls',"
        "'fr_r_rmse','fr_r_kappa','fr_r_fc1','fr_win',"
        "'dr_mc','dr_sim_OC1_ok','dr_sim_OC2_ok','dr_sim_OC1_fbcls_rmse','dr_sim_OC2_fbcls_rmse',"
        "'dr_sim_OC1_pciv_rmse','dr_sim_OC2_pciv_rmse', '-v7');"
    )
    res = subprocess.run(["matlab", "-batch", ml_code], capture_output=True, text=True)
    if res.returncode != 0:
        print("MATLAB probe failed:\n", res.stdout, res.stderr)
        raise RuntimeError("MATLAB probe failed")
    probe = sio.loadmat(tmp_mat, squeeze_me=True, struct_as_record=False)
    os.remove(tmp_mat)
    return probe


def check_furuta_parity(probe):
    print("\n=== 3. FURUTA PREPROCESSING & RESULTS PARITY (MATLAB vs PYTHON) ===")
    pre = sio.loadmat(os.path.join(WS_ROOT, "Revise paper", "scripts", "furuta_preprocessed.mat"))
    npz = np.load(os.path.join(WS_ROOT, "Revise paper", "data", "furuta_task4_results.npz"), allow_pickle=True)

    # Preprocessing parity
    py_t = pre["t"].flatten()
    py_q1, py_q2 = pre["q1"].flatten(), pre["q2"].flatten()
    py_dq1, py_dq2 = pre["dq1"].flatten(), pre["dq2"].flatten()
    py_dd1 = (pre["dd1"] if "dd1" in pre else pre["ddq1"]).flatten()
    py_dd2 = (pre["dd2"] if "dd2" in pre else pre["ddq2"]).flatten()
    py_u1 = pre["u1"].flatten()

    ml_t = probe["ml_t"].flatten()
    ml_q = probe["ml_q"]
    ml_dq = probe["ml_dq"]
    ml_dqf = probe["ml_dqf"]
    ml_ddq = probe["ml_ddq"]
    ml_tau = probe["ml_tau"]

    print(f"  Sample count N: MATLAB={len(ml_t)} vs furuta_preprocessed.mat={len(py_t)}")
    print(f"  Max |t_ml - t_py|:      {np.max(np.abs(ml_t - py_t)):.3e}")
    print(f"  Max |q_ml - q_py|:      {np.max(np.abs(ml_q[:,0]-py_q1)):.3e}, {np.max(np.abs(ml_q[:,1]-py_q2)):.3e}")
    print(f"  Max |dq_ml - dq_py|:    {np.max(np.abs(ml_dq[:,0]-py_dq1)):.3e}, {np.max(np.abs(ml_dq[:,1]-py_dq2)):.3e}")
    print(f"  Max |dqf_ml - dq_py|:   {np.max(np.abs(ml_dqf[:,0]-py_dq1)):.3e}, {np.max(np.abs(ml_dqf[:,1]-py_dq2)):.3e}")
    print(f"  Max |ddq_ml - ddq_py|:  {np.max(np.abs(ml_ddq[:,0]-py_dd1)):.3e}, {np.max(np.abs(ml_ddq[:,1]-py_dd2)):.3e}")
    print(f"  Max |u1_ml - u1_py|:    {np.max(np.abs(ml_tau[:,0]-py_u1)):.3e}")

    # Parameter vector parity
    for name, ml_k, py_k in [
        ("U-LS", "fr_th_uls", "th_uls_full"),
        ("UMF-LS", "fr_th_umf", "th_umf_full"),
        ("FBC-LS", "fr_th_fbc", "th_fbc_full"),
    ]:
        diff = np.max(np.abs(probe[ml_k].flatten() - npz[py_k].flatten()))
        print(f"  Full-record {name:7s} max |ML - PY|: {diff:.3e}")

    # SE ratio check for Table 5 footnote
    se_n = npz["se_naive"].flatten()
    se_b = npz["se_boot"].flatten()
    se_nw = npz["se_nw"].flatten()
    ratios = se_b / se_n
    print(f"  SE Boot/Naive ratios (pi1..pi5): min={np.min(ratios[:5]):.2f}x, max={np.max(ratios[:5]):.2f}x | all(1..9): {np.round(ratios, 2)}")
    print(f"  SE NW/Naive ratios   (pi1..pi5): min={np.min((se_nw/se_n)[:5]):.2f}x, max={np.max((se_nw/se_n)[:5]):.2f}x")

    # Bootstrap admissibility check (replicate Python's B=300 loop and check min_det_D + bounds)
    from scipy.signal import lfilter
    dt = float(py_t[1] - py_t[0])
    N = len(py_t)
    Lambda, r_s = 30.0, 100.0
    z = np.zeros(N)
    Oa1 = np.column_stack([py_dq1, (py_dq1*np.sin(py_q2))*np.sin(py_q2), py_dq2*np.cos(py_q2), z, z, z, z, z, z])
    Oa2 = np.column_stack([z, z, py_dq1*np.cos(py_q2), py_dq2, z, z, z, z, z])
    Oa1 -= Oa1[0:1, :]; Oa2 -= Oa2[0:1, :]
    Ob1 = np.column_stack([z, z, z, z, z, py_dq1, z, np.tanh(r_s*py_dq1), z])
    Ob2 = np.column_stack([z, -0.5*(py_dq1**2)*np.sin(2*py_q2), (py_dq2*py_dq1)*np.sin(py_q2), z, -np.sin(py_q2), z, py_dq2, z, np.tanh(r_s*py_dq2)])
    B1, A1 = [Lambda, -Lambda], [1.0, -np.exp(-Lambda * dt)]
    B2, A2 = [0.0, 1.0 - np.exp(-Lambda * dt)], [1.0, -np.exp(-Lambda * dt)]
    Of1 = np.column_stack([lfilter(B1, A1, Oa1[:, c]) + lfilter(B2, A2, Ob1[:, c]) for c in range(9)])
    Of2 = np.column_stack([lfilter(B1, A1, Oa2[:, c]) + lfilter(B2, A2, Ob2[:, c]) for c in range(9)])
    uf1 = lfilter(B2, A2, py_u1); uf2 = lfilter(B2, A2, pre["u2"].flatten())

    np.random.seed(42)
    B_boot, Lb = 300, 300
    n_blocks = int(np.ceil(N / Lb))
    qg = np.linspace(-np.pi, np.pi, 100)
    min_dets = []
    min_pi = np.full(9, np.inf)
    for _ in range(B_boot):
        starts = np.random.randint(0, N - Lb + 1, size=n_blocks)
        idx_b = np.concatenate([np.arange(s_i, s_i + Lb) for s_i in starts])[:N]
        Off_b = np.vstack([Of1[idx_b], Of2[idx_b]])
        TauF_b = np.concatenate([uf1[idx_b], uf2[idx_b]])
        th_b = np.linalg.lstsq(Off_b, TauF_b, rcond=None)[0]
        min_pi = np.minimum(min_pi, th_b)
        D11 = th_b[0] + th_b[1] * np.sin(qg)**2
        min_dets.append(float(np.min(D11 * th_b[3] - (th_b[2] * np.cos(qg))**2)))
    n_indef_boot = int(np.sum(np.array(min_dets) <= 0))
    print(f"  Bootstrap admissibility (B={B_boot}, unconstrained): indef_count={n_indef_boot}/{B_boot}, worst min(detD)={min(min_dets):.3e}")
    print(f"  Bootstrap worst-case min(theta_i): {np.round(min_pi, 5)}")

    # Sliding-window Table 7 parity (MATLAB vs Python)
    w_py = npz["window_results"].item()
    w_ml = probe["fr_win"]
    print("  Sliding-Window MATLAB vs Python check (FBC-LS ParamErr% / UncondSimQ2):")
    for idx_w, Tw in enumerate([0.5, 1.0, 2.0]):
        wm = w_ml[idx_w]
        wp = w_py[Tw]
        print(
            f"    Tw={Tw:.1f}s: ML FBC=({wm.fbc.err_med:.2f}%, {wm.fbc.sim_uncond_med:.4f}) vs "
            f"PY FBC=({wp['fbc']['err_med_iqr'][0]:.2f}%, {wp['fbc']['sim_uncond_med']:.4f}) | "
            f"ML Box=({wm.box.err_med:.2f}%, {wm.box.indef_pct:.1f}%) vs PY Box=({wp['box']['err_med_iqr'][0]:.2f}%, {wp['box']['indef_pct']:.1f}%)"
        )


def check_dipc_parity(probe):
    print("\n=== 4. DIPC MC & REPRESENTATIVE TRIAL CHECK (MATLAB vs PYTHON) ===")
    d_npz = np.load(os.path.join(WS_ROOT, "Revise paper", "data", "dipc_task3_results.npz"), allow_pickle=True)
    rt_py = d_npz["results_table"]
    dr_mc = probe["dr_mc"]

    for i, r_py in enumerate(rt_py):
        sig = r_py["sigma_q"]
        m_ml = dr_mc[i]
        print(
            f"  sig_q={sig:.1e} | "
            f"FBC-LS Bias/Spr(Adm): PY={r_py['fbcls']['bias6']:.2f}/{r_py['fbcls']['spread6']:.2f}({r_py['fbcls']['admiss_nc']}) vs "
            f"ML={m_ml.fbcls.bias6:.2f}/{m_ml.fbcls.spread6:.2f}({m_ml.fbcls.admiss}) | "
            f"PC-IV Bias/Spr(Adm): PY={r_py['pciv']['bias6']:.2f}/{r_py['pciv']['spread6']:.2f}({r_py['pciv']['admiss_nc']}) vs "
            f"ML={m_ml.pciv.bias6:.2f}/{m_ml.pciv.spread6:.2f}({m_ml.pciv.admiss})"
        )

    # Check whether rep_idx = 0 at sigma_q = 1e-3 is representative
    b6_gt = d_npz["b6_gt"]
    norm_gt = np.linalg.norm(b6_gt)
    mc1e3 = d_npz["mc_store_1e3"].item()
    def to_b6(th):
        return np.array([th[0], -th[1], -th[2], th[10], th[19], th[13]])

    print("  Trial 0 representativeness at sigma_q=1e-3 (base-param rel error% of Trial 0 vs 50-trial median/IQR):")
    for m in ["ols", "pcls", "fbcls", "iv", "pciv"]:
        errs = np.array([np.linalg.norm(to_b6(th) - b6_gt) / norm_gt * 100 for th in mc1e3[m]])
        med = float(np.median(errs))
        p25, p75 = float(np.percentile(errs, 25)), float(np.percentile(errs, 75))
        rank_pct = float(np.mean(errs <= errs[0]) * 100)
        print(f"    {m:6s}: Trial0={errs[0]:6.2f}% (pct_rank={rank_pct:4.0f}%) | 50-trial Med={med:6.2f}% [IQR {p25:5.2f}..{p75:5.2f}%]")

    print(f"  MATLAB OC1 sim ok [ols,pcls,fbcls,iv,pciv]: {probe['dr_sim_OC1_ok']} | OC2 ok: {probe['dr_sim_OC2_ok']}")
    print(f"  MATLAB OC1/OC2 FBC-LS RMSE: {np.round(probe['dr_sim_OC1_fbcls_rmse'], 4)} / {np.round(probe['dr_sim_OC2_fbcls_rmse'], 4)}")
    print(f"  MATLAB OC1/OC2 PC-IV  RMSE: {np.round(probe['dr_sim_OC1_pciv_rmse'], 4)} / {np.round(probe['dr_sim_OC2_pciv_rmse'], 4)}")


if __name__ == "__main__":
    check_duplicate_files()
    probe_data = run_matlab_probe()
    check_furuta_parity(probe_data)
    check_dipc_parity(probe_data)
    print("\n=== PARITY CHECK COMPLETE ===")
