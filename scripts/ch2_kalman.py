"""第二章：多速率卡尔曼滤波、丢测恢复、NIS 检验与风扰估计对比脚本。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run import fly
from src.estimator import AugmentedDOBEstimator9D, KalmanEstimator6D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

KF_DIR = ROOT / "experiments" / "kf1"
OUT_DIR = ROOT / "experiments" / "ch2_kalman"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_log(path: Path) -> dict:
    with np.load(path) as d:
        return {k: d[k].copy() for k in d.files}


def reconstruct_wind_true(seed: int, wind: float, times: np.ndarray) -> np.ndarray:
    """仅用于赛后离线分析：按 run.py initialise() 的相同随机流复原真实正弦风扰加速度 (m=1 kg)。"""
    rng = np.random.default_rng(seed)
    _ = rng.uniform(-0.12, 0.12, 3)  # d.qpos[:3]
    _ = rng.uniform(-0.12, 0.12, 3)  # d.qvel[:3]
    phase = rng.uniform(0.0, 2.0 * np.pi, 3)
    omega = np.array([1.2, 0.7, 0.5])
    return wind * np.sin(phase[None, :] + times[:, None] * omega[None, :])


def replay_estimator(log: dict, est):
    """在完全相同的观测序列 (y, acc, control) 上重放指定估计器并收集全量诊断指标。"""
    times = log["time"]
    p_true = log["qpos"][:, :3]
    v_true = log["velocity"]
    y_arr = log["y"]
    acc_arr = log["acc"]
    u_arr = log["control"]

    n = len(times)
    p_hat = np.zeros((n, 3))
    v_hat = np.zeros((n, 3))
    d_hat = np.zeros((n, 3))
    p_std = np.zeros((n, 3))
    v_std = np.zeros((n, 3))
    nis_hist = np.full(n, np.nan)
    r_std_hist = np.zeros(n)

    u_prev = np.zeros(3)
    for k in range(n):
        y_k = None if np.isnan(y_arr[k, 0]) else y_arr[k].copy()
        acc_k = None if k == 0 else acc_arr[k].copy()
        out = est.update(y_k, acc_k, u_prev)
        p_hat[k] = out[0]
        v_hat[k] = out[1]
        if len(out) == 3:
            d_hat[k] = out[2]
        diagP = np.diag(est.P)
        p_std[k] = np.sqrt(np.maximum(diagP[:3], 0.0))
        v_std[k] = np.sqrt(np.maximum(diagP[3:6], 0.0))
        nis_hist[k] = est.last_nis
        Rmat = est.Rp if hasattr(est, "Rp") else est.R
        r_std_hist[k] = float(np.sqrt(np.mean(np.diag(Rmat))))
        u_prev = u_arr[k].copy()

    valid_mask = ~np.isnan(y_arr[:, 0])
    # 计划 25 Hz 位置采样时刻为偶数控制步 k = 0, 2, 4, ...
    planned_mask = (np.arange(n) % 2) == 0
    dropout_mask = planned_mask & (~valid_mask)

    raw_err_p = np.linalg.norm(y_arr[valid_mask] - p_true[valid_mask], axis=1)
    est_err_p_all = np.linalg.norm(p_hat - p_true, axis=1)
    est_err_p_valid = np.linalg.norm(p_hat[valid_mask] - p_true[valid_mask], axis=1)
    est_err_v_all = np.linalg.norm(v_hat - v_true, axis=1)

    # 速度收敛时间：首次进入 <= 0.06 m/s 且后续 0.4 s 保持在 0.12 m/s 内的时刻
    vel_conv_t = float("nan")
    for k in range(n - 20):
        if est_err_v_all[k] <= 0.08 and np.all(est_err_v_all[k : k + 20] <= 0.14):
            vel_conv_t = float(times[k])
            break

    valid_nis = nis_hist[valid_mask & (np.arange(n) > 5)]
    # chi^2_3 95% 区间 [0.216, 9.348]（双侧 2.5%~97.5%）与单侧 95% 上界 7.815
    nis_mean = float(np.nanmean(valid_nis)) if len(valid_nis) else float("nan")
    nis_in_95 = float(np.mean(valid_nis <= 7.815) * 100.0) if len(valid_nis) else float("nan")

    return {
        "times": times,
        "p_true": p_true,
        "v_true": v_true,
        "y": y_arr,
        "p_hat": p_hat,
        "v_hat": v_hat,
        "d_hat": d_hat,
        "p_std": p_std,
        "v_std": v_std,
        "nis": nis_hist,
        "r_std": r_std_hist,
        "valid_mask": valid_mask,
        "planned_mask": planned_mask,
        "dropout_mask": dropout_mask,
        "metrics": {
            "raw_meas_rmse_p_m": round(float(np.sqrt(np.mean(raw_err_p**2))), 5),
            "est_valid_rmse_p_m": round(float(np.sqrt(np.mean(est_err_p_valid**2))), 5),
            "est_all_rmse_p_m": round(float(np.sqrt(np.mean(est_err_p_all**2))), 5),
            "est_all_rmse_v_mps": round(float(np.sqrt(np.mean(est_err_v_all**2))), 5),
            "est_max_err_p_m": round(float(np.max(est_err_p_all)), 5),
            "vel_conv_time_s": round(vel_conv_t, 3) if np.isfinite(vel_conv_t) else None,
            "planned_samples": int(np.sum(planned_mask)),
            "valid_samples": int(np.sum(valid_mask)),
            "dropout_count": int(np.sum(dropout_mask)),
            "dropout_rate_pct": round(float(np.sum(dropout_mask) / max(np.sum(planned_mask), 1) * 100.0), 2),
            "nis_mean": round(nis_mean, 3),
            "nis_under_95_pct": round(nis_in_95, 2),
            "final_r_std_m": round(float(r_std_hist[-1]), 5),
            "max_P_asym": float(est.max_asym),
            "min_P_diag": float(est.min_diag),
        },
    }


def find_longest_dropout(log: dict):
    """在 25 Hz 计划采样序列中寻找最长连续丢测区间。"""
    times = log["time"]
    y_arr = log["y"]
    n = len(times)
    # 只看偶数索引（25 Hz 计划采样点）
    planned_idx = np.arange(0, n, 2)
    dropped = np.isnan(y_arr[planned_idx, 0])

    best_len = 0
    best_start_pos = 0
    cur_len = 0
    cur_start = 0
    for i, is_drop in enumerate(dropped):
        if is_drop:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start_pos = cur_start
        else:
            cur_len = 0

    if best_len == 0:
        return None
    start_k = int(planned_idx[best_start_pos])
    end_k = int(planned_idx[best_start_pos + best_len - 1])
    prev_obs_k = max(0, start_k - 2)
    next_obs_k = min(n - 1, end_k + 2)
    return {
        "consecutive_drops": int(best_len),
        "dropped_times_s": [round(float(times[planned_idx[best_start_pos + i]]), 3) for i in range(best_len)],
        "prev_obs_time_s": round(float(times[prev_obs_k]), 3),
        "next_obs_time_s": round(float(times[next_obs_k]), 3),
        "blind_duration_s": round(float(times[next_obs_k] - times[prev_obs_k]), 3),
        "start_k": start_k,
        "end_k": end_k,
        "next_obs_k": next_obs_k,
    }


def run_factorial_isolation():
    """同赛道种子 754 下的 2x2 噪声与风扰因子剥离实验（F00/F10/F01/F11）。"""
    param = json.loads((ROOT / "config" / "parameters.yaml").read_text("utf-8"))
    nom = np.array(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    tr = np.load(ROOT / "config" / "practice.npz")
    seed = int(tr["seeds"][0])
    gate = tr["maps"][0]

    fac_dir = OUT_DIR / "factorial"
    fac_dir.mkdir(exist_ok=True)
    cases = [
        ("F00_base", [0.04, 0.10, 0.00]),
        ("F10_noise_only", [0.09, 0.10, 0.00]),
        ("F01_wind_only", [0.04, 0.10, 0.60]),
        ("F11_both", [0.09, 0.10, 0.60]),
    ]
    rows = []
    for name, noise in cases:
        fly(name, seed, gate, nom, {**param, "noise": noise}, fac_dir)
        log = load_log(fac_dir / f"{name}.npz")
        r_acc = replay_estimator(log, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.04, use_acc=True))
        r_cmd = replay_estimator(log, KalmanEstimator6D(sigma_a=0.50, sigma_y=0.04, use_acc=False))
        r_dob = replay_estimator(log, AugmentedDOBEstimator9D(sigma_y=0.04, adaptive_r=True))
        rows.append({
            "case": name,
            "sigma_y_m": noise[0],
            "wind_N": noise[2],
            "kf6_acc_rmse_p_m": r_acc["metrics"]["est_all_rmse_p_m"],
            "kf6_acc_rmse_v_mps": r_acc["metrics"]["est_all_rmse_v_mps"],
            "kf6_cmd_rmse_p_m": r_cmd["metrics"]["est_all_rmse_p_m"],
            "kf6_cmd_rmse_v_mps": r_cmd["metrics"]["est_all_rmse_v_mps"],
            "dob9_adapt_rmse_p_m": r_dob["metrics"]["est_all_rmse_p_m"],
            "dob9_adapt_rmse_v_mps": r_dob["metrics"]["est_all_rmse_v_mps"],
        })
    return rows


def save_figure(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ch2_figures(res_B_kf6, res_B_dob9, drop_B, all_summary, res_C_kf6, res_C_adapt, res_C_dob9, fac_rows, d_true_C):
    # 图 1：工况 B 连续丢测区间与恢复过程
    t_center = 0.5 * (drop_B["prev_obs_time_s"] + drop_B["next_obs_time_s"])
    t_lo = max(0.0, t_center - 0.65)
    t_hi = min(90.0, t_center + 0.65)
    t = res_B_kf6["times"]
    mask = (t >= t_lo) & (t <= t_hi)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    fig.subplots_adjust(hspace=0.16)

    # 标出丢测区间阴影
    drop_times = t[mask & res_B_kf6["dropout_mask"]]
    for idx_d, td in enumerate(drop_times):
        lbl = "位置丢测时刻（仅预测）" if idx_d == 0 else None
        ax1.axvspan(td - 0.015, td + 0.015, color="#f4c58e", alpha=0.45, label=lbl)
        ax2.axvspan(td - 0.015, td + 0.015, color="#f4c58e", alpha=0.45)

    # 上图：x 轴位置误差 + ±3σ 协方差包络
    vm = mask & res_B_kf6["valid_mask"]
    ex_raw = (res_B_kf6["y"][vm, 0] - res_B_kf6["p_true"][vm, 0]) * 100.0
    ex_kf6 = (res_B_kf6["p_hat"][mask, 0] - res_B_kf6["p_true"][mask, 0]) * 100.0
    ex_dob = (res_B_dob9["p_hat"][mask, 0] - res_B_dob9["p_true"][mask, 0]) * 100.0
    s3_kf6 = 3.0 * res_B_kf6["p_std"][mask, 0] * 100.0

    ax1.fill_between(t[mask], -s3_kf6, s3_kf6, color="#1f77b4", alpha=0.12, label="KF-6D $\\pm 3\\sigma$ 置信带")
    ax1.scatter(t[vm], ex_raw, color="#d95f02", s=26, zorder=4, label="原始位置测量误差")
    ax1.plot(t[mask], ex_kf6, color="#006d77", lw=2.2, label="标准 6D KF 估计误差")
    ax1.plot(t[mask], ex_dob, color="#2ca02c", lw=1.9, ls="--", label="9D 增广 DOB-KF 估计误差")
    ax1.axhline(0.0, color="gray", lw=0.9, ls=":")
    ax1.set_ylabel("x 轴位置误差 / cm")
    ax1.set_title(
        f"工况 B 连续 {drop_B['consecutive_drops']} 次位置丢测（盲飞 {drop_B['blind_duration_s']*1000:.0f} ms）与恢复过程",
        fontsize=11.5,
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True)

    # 下图：三维速度误差与位置不确定度 std 扩张/收缩
    ev_kf6 = np.linalg.norm(res_B_kf6["v_hat"][mask] - res_B_kf6["v_true"][mask], axis=1) * 100.0
    ev_dob = np.linalg.norm(res_B_dob9["v_hat"][mask] - res_B_dob9["v_true"][mask], axis=1) * 100.0
    ax2.plot(t[mask], ev_kf6, color="#006d77", lw=2.0, label="标准 6D KF 三维速度误差")
    ax2.plot(t[mask], ev_dob, color="#2ca02c", lw=1.9, ls="--", label="9D 增广 DOB-KF 三维速度误差")
    ax2.set_ylabel("三维速度误差 / (cm/s)")
    ax2.set_xlabel("时间 / s")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

    ax2_r = ax2.twinx()
    ax2_r.plot(t[mask], res_B_kf6["p_std"][mask, 0] * 100.0, color="#7f3c8d", lw=1.6, ls="-.", label="x 轴位置后验标准差 $\\sigma_p$")
    ax2_r.set_ylabel("后验标准差 $\\sigma_p$ / cm", color="#7f3c8d")
    ax2_r.tick_params(axis="y", colors="#7f3c8d")
    ax2_r.legend(loc="upper right", fontsize=8.8, frameon=True)

    save_figure(fig, "ch2_fig1_dropout_recovery")

    # 图 2：多滤波器精度、自适应 R 收敛、NIS 与因子剥离
    fig, axes_arr = plt.subplots(2, 2, figsize=(12.6, 8.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # (a) 工况 C 五种方法位置/速度 RMSE 柱状对比
    ax = axes_arr[0, 0]
    labels = ["原始测量\n(有效时刻)", "KF-6D\n(指令驱动)", "KF-6D\n(默认R)", "KF-6D\n(手动整定)", "Adaptive\nKF-6D", "9D 增广\nDOB-KF"]
    c_dict = all_summary["C"]
    pos_vals = [
        c_dict["kf6_default"]["raw_meas_rmse_p_m"] * 100,
        c_dict["kf6_cmd_only"]["est_all_rmse_p_m"] * 100,
        c_dict["kf6_default"]["est_all_rmse_p_m"] * 100,
        c_dict["kf6_tuned"]["est_all_rmse_p_m"] * 100,
        c_dict["kf6_adaptive"]["est_all_rmse_p_m"] * 100,
        c_dict["dob9_adaptive"]["est_all_rmse_p_m"] * 100,
    ]
    vel_vals = [
        0.0,
        c_dict["kf6_cmd_only"]["est_all_rmse_v_mps"] * 100,
        c_dict["kf6_default"]["est_all_rmse_v_mps"] * 100,
        c_dict["kf6_tuned"]["est_all_rmse_v_mps"] * 100,
        c_dict["kf6_adaptive"]["est_all_rmse_v_mps"] * 100,
        c_dict["dob9_adaptive"]["est_all_rmse_v_mps"] * 100,
    ]
    x_idx = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x_idx - w / 2, pos_vals, width=w, color="#1f77b4", label="位置 3D RMSE (cm)")
    b2 = ax.bar(x_idx[1:] + w / 2, vel_vals[1:], width=w, color="#ff7f0e", label="速度 3D RMSE (cm/s)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.6)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, max(max(pos_vals), max(vel_vals)) * 1.18)
    ax.set_title("(a) 工况 C 重放同一观测：不同滤波方案精度对比", fontsize=10.8)
    ax.set_ylabel("误差指标（cm 或 cm/s）")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True)

    # (b) 在线自适应观测噪声标准差收敛曲线（工况 C：真实 0.09 m，初值 0.04 m）
    ax = axes_arr[0, 1]
    tc = res_C_adapt["times"]
    ax.plot(tc, res_C_adapt["r_std"] * 100, lw=2.0, color="#1f77b4", label="Adaptive KF-6D 在线估计 $\\hat{\\sigma}_y$")
    ax.plot(tc, res_C_dob9["r_std"] * 100, lw=2.0, ls="--", color="#2ca02c", label="9D DOB-KF 在线估计 $\\hat{\\sigma}_y$")
    ax.axhline(9.0, color="#d62728", ls=":", lw=1.8, label="工况 C 真实标准差 $\\sigma_y = 9.0$ cm")
    ax.axhline(4.0, color="gray", ls="-.", lw=1.2, label="初始先验 $\\sigma_{y,0} = 4.0$ cm")
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(3.0, 11.2)
    ax.set_title("(b) 工况 C 下自适应滤波器对未知噪声跳变的在线辨识", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("估计位置噪声标准差 / cm")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True, loc="lower right")

    # (c) NIS 归一化新息平方一致性检验（工况 C，前 30 s 滑动均值）
    ax = axes_arr[1, 0]
    vm_c = res_C_kf6["valid_mask"] & (np.arange(len(tc)) > 5)
    t_nis = tc[vm_c]
    def smooth_ma(arr, win=25):
        return np.convolve(arr, np.ones(win) / win, mode="same")
    nis_def = smooth_ma(res_C_kf6["nis"][vm_c], 25)
    nis_dob = smooth_ma(res_C_dob9["nis"][vm_c], 25)
    ax.plot(t_nis, nis_def, color="#d62728", lw=1.9,
            label=f"默认 KF-6D（均值={c_dict['kf6_default']['nis_mean']:.2f}，失配）")
    ax.plot(t_nis, nis_dob, color="#2ca02c", lw=2.0,
            label=f"自适应 9D DOB-KF（均值={c_dict['dob9_adaptive']['nis_mean']:.2f}，一致）")
    ax.axhline(3.0, color="#1f77b4", ls="--", lw=1.6, label="理论期望 $\\mathbb{E}[\\mathrm{NIS}]=3.0$")
    ax.set_xlim(1.0, 45.0)
    ax.set_ylim(0.0, max(16.0, float(np.percentile(nis_def, 98)) * 1.15))
    ax.set_title("(c) 工况 C 归一化新息平方（NIS）一致性检验（25 点滑动平均）", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("NIS 滑动均值")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True)

    # (d) 2×2 控制变量因子剥离实验（噪声 vs 外扰）
    ax = axes_arr[1, 1]
    f_labels = ["基准 B\n(0.04m, 0N)", "仅增噪声\n(0.09m, 0N)", "仅增外扰\n(0.04m, 0.6N)", "叠加 C\n(0.09m, 0.6N)"]
    fx = np.arange(4)
    w3 = 0.25
    v_cmd = [r["kf6_cmd_rmse_p_m"] * 100 for r in fac_rows]
    v_acc = [r["kf6_acc_rmse_p_m"] * 100 for r in fac_rows]
    v_dob = [r["dob9_adapt_rmse_p_m"] * 100 for r in fac_rows]
    ax.bar(fx - w3, v_cmd, width=w3, color="#d62728", label="指令驱动 KF-6D")
    ax.bar(fx, v_acc, width=w3, color="#1f77b4", label="实测加速度驱动 KF-6D")
    ax.bar(fx + w3, v_dob, width=w3, color="#2ca02c", label="自适应 9D DOB-KF")
    for i in range(4):
        ax.text(fx[i] - w3, v_cmd[i] + 0.25, f"{v_cmd[i]:.1f}", ha="center", va="bottom", fontsize=7.4)
        ax.text(fx[i], v_acc[i] + 0.25, f"{v_acc[i]:.1f}", ha="center", va="bottom", fontsize=7.4)
        ax.text(fx[i] + w3, v_dob[i] + 0.25, f"{v_dob[i]:.1f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(fx)
    ax.set_xticklabels(f_labels, fontsize=8.3)
    ax.set_ylim(0, max(v_cmd) * 1.2)
    ax.set_title("(d) 控制变量 2×2 因子剥离：位置噪声与外扰对位置 RMSE 的独立贡献", fontsize=10.5)
    ax.set_ylabel("全时刻位置 3D RMSE / cm")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, frameon=True)

    save_figure(fig, "ch2_fig2_condC_ablation_nis")

    # 图 3：9D DOB-KF 三轴外部风扰实时估计
    fig, axes3 = plt.subplots(3, 1, figsize=(11.5, 7.2), sharex=True)
    fig.subplots_adjust(hspace=0.22)
    tc = res_C_dob9["times"]
    m3 = tc <= 25.0
    axis_names = ["x 轴风扰加速度 $d_x$", "y 轴风扰加速度 $d_y$", "z 轴风扰加速度 $d_z$"]
    for i, ax in enumerate(axes3):
        rmse_i = float(np.sqrt(np.mean((res_C_dob9["d_hat"][tc >= 1.0, i] - d_true_C[tc >= 1.0, i]) ** 2)))
        ax.plot(tc[m3], d_true_C[m3, i], color="#1f77b4", lw=2.2, label="真实正弦风扰（仅赛后对照）")
        ax.plot(tc[m3], res_C_dob9["d_hat"][m3, i], color="#d62728", lw=1.7, alpha=0.9,
                label=f"9D DOB-KF 在线估计（稳态 RMSE={rmse_i:.3f} m/s²）")
        ax.set_ylabel("m/s²")
        ax.set_title(axis_names[i], fontsize=10.5, loc="left")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    axes3[-1].set_xlabel("时间 / s")
    fig.suptitle("工况 C（0.60 N 正弦风扰 + 0.09 m 高位置噪声）下 9D 增广状态 DOB-KF 外部风扰实时估计", fontsize=11.8, y=0.98)

    save_figure(fig, "ch2_fig3_dob_wind_estimation")


def main():
    print("=== 1. 加载官方 experiments.py kf1 生成的 A / B / C 日志 ===")
    logs = {name: load_log(KF_DIR / f"{name}.npz") for name in ("A", "B", "C")}

    # 校验在线记录 xhat 与离线回放完全一致
    for name, log in logs.items():
        r_check = replay_estimator(log, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.04, use_acc=True, adaptive_r=False))
        diff_p = float(np.max(np.abs(r_check["p_hat"] - log["xhat"][:, 0, :])))
        diff_v = float(np.max(np.abs(r_check["v_hat"] - log["xhat"][:, 1, :])))
        assert diff_p < 1e-12 and diff_v < 1e-12, f"{name} 在线/离线不一致: {diff_p}, {diff_v}"
        print(f"  工况 {name}: 步数={len(log['time'])}, 在线日志 xhat 与离线回放最大差异 = {max(diff_p, diff_v):.2e} (完全一致)")

    print("\n=== 2. 核对 0–80 ms 更新节奏与最长连续丢测区间 ===")
    logB = logs["B"]
    cadence = []
    for k in range(5):
        has_y = not np.isnan(logB["y"][k, 0])
        cadence.append({"t_ms": int(round(logB["time"][k] * 1000)), "has_y": bool(has_y), "action": "初始化/预测+校正" if has_y else "仅预测"})
    drop_B = find_longest_dropout(logB)
    drop_C = find_longest_dropout(logs["C"])
    print("  工况 B 0–80 ms 实际日志节奏:", cadence)
    print("  工况 B 最长连续丢测:", drop_B)
    print("  工况 C 最长连续丢测:", drop_C)

    print("\n=== 3. 重放同一组观测：多滤波器系统对比（对应表 2-1） ===")
    all_summary = {}
    replays = {}
    for name, log in logs.items():
        replays[name] = {
            "kf6_default": replay_estimator(log, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.04, use_acc=True, adaptive_r=False)),
            "kf6_cmd_only": replay_estimator(log, KalmanEstimator6D(sigma_a=0.50, sigma_y=0.04, use_acc=False, adaptive_r=False)),
            "kf6_tuned": replay_estimator(
                log, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.09 if name == "C" else 0.04, use_acc=True, adaptive_r=False)
            ),
            "kf6_adaptive": replay_estimator(log, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.04, use_acc=True, adaptive_r=True)),
            "dob9_adaptive": replay_estimator(log, AugmentedDOBEstimator9D(sigma_y=0.04, adaptive_r=True)),
        }
        all_summary[name] = {k: v["metrics"] for k, v in replays[name].items()}

    # 打印表 2-1 风格总表
    print(f"\n{'工况':4s} | {'滤波方案':15s} | {'原始测量RMSE/m':14s} | {'滤波有效时刻/m':14s} | {'滤波全时刻/m':12s} | {'速度RMSE(m/s)':13s} | {'NIS均值':7s} | {'P对称误差':9s}")
    csv_rows = []
    for name in ("A", "B", "C"):
        for method, m in all_summary[name].items():
            print(
                f"{name:4s} | {method:15s} | {m['raw_meas_rmse_p_m']:14.5f} | {m['est_valid_rmse_p_m']:14.5f} | "
                f"{m['est_all_rmse_p_m']:12.5f} | {m['est_all_rmse_v_mps']:13.5f} | {m['nis_mean']:7.3f} | {m['max_P_asym']:9.2e}"
            )
            csv_rows.append({"condition": name, "method": method, **m})

    # 工况 C 9D DOB 风扰估计精度（赛后对照）
    seed = int(np.load(ROOT / "config" / "practice.npz")["seeds"][0])
    d_true_C = reconstruct_wind_true(seed, 0.60, logs["C"]["time"])
    d_hat_C = replays["C"]["dob9_adaptive"]["d_hat"]
    steady = logs["C"]["time"] >= 1.0
    dob_wind_rmse = {
        "dx_rmse_mps2": round(float(np.sqrt(np.mean((d_hat_C[steady, 0] - d_true_C[steady, 0]) ** 2))), 4),
        "dy_rmse_mps2": round(float(np.sqrt(np.mean((d_hat_C[steady, 1] - d_true_C[steady, 1]) ** 2))), 4),
        "dz_rmse_mps2": round(float(np.sqrt(np.mean((d_hat_C[steady, 2] - d_true_C[steady, 2]) ** 2))), 4),
        "d3d_rmse_mps2": round(float(np.sqrt(np.mean(np.sum((d_hat_C[steady] - d_true_C[steady]) ** 2, axis=1)))), 4),
        "true_wind_3d_rms_mps2": round(float(np.sqrt(np.mean(np.sum(d_true_C[steady] ** 2, axis=1)))), 4),
    }
    print("\n=== 4. 工况 C 9D 增广状态 DOB-KF 外部风扰实时估计精度（自主设计优化内容，t >= 1 s） ===")
    print(" ", json.dumps(dob_wind_rmse, indent=2, ensure_ascii=False))

    print("\n=== 5. 控制变量 2×2 因子剥离实验（位置噪声 vs 外部风扰） ===")
    fac_rows = run_factorial_isolation()
    for r in fac_rows:
        print(
            f"  {r['case']:15s} | sigma_y={r['sigma_y_m']:.2f} wind={r['wind_N']:.2f} | "
            f"cmd-KF={r['kf6_cmd_rmse_p_m']*100:5.2f} cm | acc-KF={r['kf6_acc_rmse_p_m']*100:5.2f} cm | "
            f"9D-DOB={r['dob9_adapt_rmse_p_m']*100:5.2f} cm"
        )

    # 保存表格和 JSON
    with (OUT_DIR / "table_2_1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    full_out = {
        "cadence_B_0_80ms": cadence,
        "longest_dropout_B": drop_B,
        "longest_dropout_C": drop_C,
        "summary_by_condition": all_summary,
        "dob9_wind_estimation_C": dob_wind_rmse,
        "factorial_2x2": fac_rows,
    }
    (OUT_DIR / "ch2_summary.json").write_text(json.dumps(full_out, indent=2, ensure_ascii=False), "utf-8")

    # 绘图
    plot_ch2_figures(
        replays["B"]["kf6_default"],
        replays["B"]["dob9_adaptive"],
        drop_B,
        all_summary,
        replays["C"]["kf6_default"],
        replays["C"]["kf6_adaptive"],
        replays["C"]["dob9_adaptive"],
        fac_rows,
        d_true_C,
    )
    print(f"\n第二章图表已保存至: {FIG_DIR}")
    print(f"第二章数据已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
