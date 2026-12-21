"""第四章：离散化残差、LQR/LQT 稳定性扫描及闭环控制对照实验脚本。"""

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

from arena import TS, axes
from run import fly
from src.controller import (
    ab_1d,
    analyze_coupled_stability_1d,
    solve_dlqr_1d,
    solve_finite_lqt_1d,
)
from src.planner import plan_min_snap

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

OUT_DIR = ROOT / "experiments" / "ch4_control"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def analyze_discretization_residual_dk(gates: np.ndarray):
    """4.1 节：计算连续参考轨迹的离散化残差 d_k = A x_k^ref + B u_k^ref - x_{k+1}^ref 量级。"""
    traj = plan_min_snap(gates, max_offset=0.25, ext_dist=2.6)
    i3 = np.eye(3)
    z3 = np.zeros((3, 3))
    A = np.block([[i3, TS * i3], [z3, i3]])
    B = np.block([[0.5 * TS * TS * i3], [TS * i3]])

    n = int(np.floor(traj.finish_gate_time / TS))
    ts = np.arange(n) * TS
    dp_norm = np.zeros(n)
    dv_norm = np.zeros(n)
    inner_lag_acc = np.zeros(n)

    for k in range(n):
        p0, v0, a0, j0 = traj.sample(float(ts[k]))
        p1, v1, _, _ = traj.sample(float(ts[k] + TS))
        x0 = np.concatenate([p0, v0])
        x1 = np.concatenate([p1, v1])
        dk = A @ x0 + B @ a0 - x1
        dp_norm[k] = float(np.linalg.norm(dk[:3]))
        dv_norm[k] = float(np.linalg.norm(dk[3:]))
        # 对比：第一章辨识的内环滞后等效加速度偏差 (2*zeta/wn)*||j_xy||
        inner_lag_acc[k] = 0.2118 * float(np.linalg.norm(j0[:2]))

    # 将 d_k 折算为等效加速度误差量级 dv / Ts
    dk_equiv_acc = dv_norm / TS
    return {
        "times": ts,
        "dp_norm": dp_norm,
        "dv_norm": dv_norm,
        "dk_equiv_acc": dk_equiv_acc,
        "inner_lag_acc": inner_lag_acc,
        "stats": {
            "max_dk_pos_m": float(np.max(dp_norm)),
            "rms_dk_pos_m": float(np.sqrt(np.mean(dp_norm**2))),
            "max_dk_vel_mps": float(np.max(dv_norm)),
            "rms_dk_vel_mps": float(np.sqrt(np.mean(dv_norm**2))),
            "max_dk_equiv_acc_mps2": float(np.max(dk_equiv_acc)),
            "max_inner_lag_acc_mps2": float(np.max(inner_lag_acc)),
            "ratio_inner_to_dk": round(float(np.max(inner_lag_acc) / max(np.max(dk_equiv_acc), 1e-12)), 2),
        },
    }


def analyze_stability_and_lqt():
    """4.3 & 4.5 节：LQR 特征值、有限时域 LQT 增益收敛、以及接入 225 ms 姿态内环的 4 阶耦合谱半径扫描。"""
    K_xy, _, eigs_xy = solve_dlqr_1d(TS, 28.0, 6.5, 1.0)
    K_z, _, eigs_z = solve_dlqr_1d(TS, 95.0, 12.0, 1.0)
    _, rho_xy_coupled = analyze_coupled_stability_1d(TS, float(K_xy[0, 0]), float(K_xy[0, 1]))

    # 有限时域 LQT（N=200 步 = 4 s 展示末端收敛行为）
    N_show = 200
    K_lqt = solve_finite_lqt_1d(TS, N_show, 28.0, 6.5, 1.0, pf_scale=8.0)

    # 扫描 q_pos_xy（保持 q_vel = 6.5, r = 1.0）：对比单轴运动学谱半径 vs 接入姿态内环耦合谱半径
    qp_grid = np.geomspace(2.0, 2000.0, 80)
    rho_kin = np.zeros_like(qp_grid)
    rho_cpl = np.zeros_like(qp_grid)
    kp_grid = np.zeros_like(qp_grid)
    kv_grid = np.zeros_like(qp_grid)
    for i, qp in enumerate(qp_grid):
        K_i, _, e_kin = solve_dlqr_1d(TS, float(qp), 6.5, 1.0)
        kp_i, kv_i = float(K_i[0, 0]), float(K_i[0, 1])
        kp_grid[i], kv_grid[i] = kp_i, kv_i
        rho_kin[i] = float(np.max(np.abs(e_kin)))
        _, rho_cpl[i] = analyze_coupled_stability_1d(TS, kp_i, kv_i)

    # 找到耦合系统越过单位圆 (rho >= 1.0) 的临界 q_p 与 k_p
    unstable_idx = np.flatnonzero(rho_cpl >= 1.0)
    crit_qp = float(qp_grid[unstable_idx[0]]) if len(unstable_idx) else None
    crit_kp = float(kp_grid[unstable_idx[0]]) if len(unstable_idx) else None

    return {
        "K_xy": K_xy[0].tolist(),
        "eigs_xy_abs": [round(float(abs(e)), 6) for e in eigs_xy],
        "rho_xy_kin": round(float(np.max(np.abs(eigs_xy))), 6),
        "rho_xy_coupled": round(float(rho_xy_coupled), 6),
        "K_z": K_z[0].tolist(),
        "eigs_z_abs": [round(float(abs(e)), 6) for e in eigs_z],
        "rho_z_kin": round(float(np.max(np.abs(eigs_z))), 6),
        "crit_qp_unstable": round(crit_qp, 2) if crit_qp is not None else None,
        "crit_kp_unstable": round(crit_kp, 2) if crit_kp is not None else None,
        "K_lqt": K_lqt,
        "qp_grid": qp_grid,
        "kp_grid": kp_grid,
        "rho_kin": rho_kin,
        "rho_cpl": rho_cpl,
    }


def evaluate_closedloop_log(npz_path: Path, row: dict):
    """从单场闭环轨迹日志提取跟踪 RMSE、限幅比例、最大过门偏差（相对门心 & 相对参考点）。"""
    with np.load(npz_path) as d:
        times = d["time"].copy()
        qpos = d["qpos"].copy()
        vel = d["velocity"].copy()
        ref = d["ref"].copy()
        xhat = d["xhat"].copy()
        u = d["control"].copy()
        gates = d["gates"].copy()
        pass_xyz = d["pass_xyz"].copy()
        passes = d["passes"].copy()

    p_true = qpos[:, :3]
    p_hat = xhat[:, 0, :]
    err_track = np.linalg.norm(p_true - ref, axis=1)
    err_est = np.linalg.norm(p_hat - p_true, axis=1)

    # 统计触及外环限幅（水平 ±7，竖直 -5 或 +7）的比例
    sat_mask = (
        (np.abs(u[:, 0]) >= 6.999)
        | (np.abs(u[:, 1]) >= 6.999)
        | (u[:, 2] >= 6.999)
        | (u[:, 2] <= -4.999)
    )
    sat_pct = float(np.mean(sat_mask) * 100.0)

    # 实际过门偏差（距门心）
    n_pass = len(pass_xyz)
    if n_pass > 0:
        center_devs = np.linalg.norm(pass_xyz - gates[:n_pass, :3], axis=1)
        max_center_dev = float(np.max(center_devs))
        mean_center_dev = float(np.mean(center_devs))
        # 也计算实际过门点相对规划参考过门点的跟踪偏差
        ref_at_pass = np.array([ref[min(len(ref) - 1, int(round(tp / TS)))] for tp in passes])
        pass_track_devs = np.linalg.norm(pass_xyz - ref_at_pass, axis=1)
        max_pass_track_dev = float(np.max(pass_track_devs))
    else:
        center_devs = np.array([])
        pass_track_devs = np.array([])
        max_center_dev = float("nan")
        mean_center_dev = float("nan")
        max_pass_track_dev = float("nan")

    return {
        "times": times,
        "p_true": p_true,
        "p_hat": p_hat,
        "vel": vel,
        "ref": ref,
        "u": u,
        "gates": gates,
        "pass_xyz": pass_xyz,
        "passes": passes,
        "err_track": err_track,
        "err_est": err_est,
        "center_devs": center_devs,
        "pass_track_devs": pass_track_devs,
        "metrics": {
            "status": row["status"],
            "passed": int(row["passed"]),
            "time_s": round(float(row["time_s"]), 4),
            "track_rmse_m": round(float(np.sqrt(np.mean(err_track**2))), 5),
            "track_max_m": round(float(np.max(err_track)), 5),
            "est_rmse_m": round(float(np.sqrt(np.mean(err_est**2))), 5),
            "sat_pct": round(sat_pct, 3),
            "max_pass_center_dev_m": round(max_center_dev, 4) if np.isfinite(max_center_dev) else None,
            "mean_pass_center_dev_m": round(mean_center_dev, 4) if np.isfinite(mean_center_dev) else None,
            "max_pass_track_dev_m": round(max_pass_track_dev, 4) if np.isfinite(max_pass_track_dev) else None,
            "min_clear_margin_m": round(0.71 - max_center_dev, 4) if np.isfinite(max_center_dev) else None,
        },
    }


def save_figure(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ch4_figures(dk_res: dict, stab_res: dict, runs: dict, wind_runs: dict):
    # 图 1：离散化残差、LQT 增益收敛与四阶耦合失稳边界
    fig, axes_arr = plt.subplots(1, 3, figsize=(14.4, 4.4))
    fig.subplots_adjust(wspace=0.28)

    # (a) d_k 等效加速度偏差 vs 内环滞后偏差
    ax = axes_arr[0]
    ax.plot(dk_res["times"], dk_res["inner_lag_acc"], color="#d62728", lw=2.0,
            label=f"内环滞后偏差 $\\tau_a\\|\\mathbf{{j}}_{{xy}}\\|$（峰值 {dk_res['stats']['max_inner_lag_acc_mps2']:.2f}）")
    ax.plot(dk_res["times"], dk_res["dk_equiv_acc"], color="#1f77b4", lw=2.0,
            label=f"参考离散化残差 $\\|\\mathbf{{d}}_{{v,k}}\\|/T_s$（峰值 {dk_res['stats']['max_dk_equiv_acc_mps2']:.2f}）")
    ax.set_title("(a) 参考离散化残差 $d_k$ 与姿态内环滞后量级对比", fontsize=10.3)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("等效加速度误差 / ($\\mathrm{m/s^2}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    # (b) 有限时域 LQT 增益 K_k 向稳态 LQR 收敛
    ax = axes_arr[1]
    K_lqt = stab_res["K_lqt"]
    k_axis = np.arange(len(K_lqt))
    t_rem = (len(K_lqt) - k_axis) * TS
    ax.plot(t_rem, K_lqt[:, 0], color="#1f77b4", lw=2.1, label="LQT 时变位置增益 $K_{p,k}$")
    ax.axhline(stab_res["K_xy"][0], color="#1f77b4", ls="--", lw=1.4, label=f"LQR 稳态 $K_p={stab_res['K_xy'][0]:.2f}$")
    ax.plot(t_rem, K_lqt[:, 1], color="#2ca02c", lw=2.1, label="LQT 时变速度增益 $K_{v,k}$")
    ax.axhline(stab_res["K_xy"][1], color="#2ca02c", ls="--", lw=1.4, label=f"LQR 稳态 $K_v={stab_res['K_xy'][1]:.2f}$")
    ax.invert_xaxis()
    ax.set_title("(b) 有限时域 LQT 增益随剩余时长向稳态 LQR 收敛", fontsize=10.3)
    ax.set_xlabel("距终端剩余时间 $(N-k)T_s$ / s")
    ax.set_ylabel("反馈增益数值")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.9, frameon=True, loc="upper left")

    # (c) 单轴运动学特征值模长 vs 接入 225 ms 内环的 4 阶耦合谱半径
    ax = axes_arr[2]
    ax.semilogx(stab_res["qp_grid"], stab_res["rho_kin"], color="#1f77b4", lw=2.1, ls="--",
                label="理想运动学 $\\rho(\\mathbf{A}-\\mathbf{B}\\mathbf{K})$（恒 < 1）")
    ax.semilogx(stab_res["qp_grid"], stab_res["rho_cpl"], color="#d62728", lw=2.3,
                label="接入 225 ms 姿态内环 4 阶耦合谱半径")
    ax.axhline(1.0, color="#222222", ls=":", lw=1.5, label="离散稳定边界 $|\\lambda|=1$")
    ax.axvline(28.0, color="#2ca02c", ls="-.", lw=1.5, label=f"本方案工作点 ($q_p=28, \\rho={stab_res['rho_xy_coupled']:.3f}$)")
    if stab_res["crit_qp_unstable"] is not None:
        ax.scatter([stab_res["crit_qp_unstable"]], [1.0], color="#d62728", s=55, zorder=6)
        ax.annotate(f"耦合失稳临界\n$q_p\\approx{stab_res['crit_qp_unstable']:.0f}$",
                    xy=(stab_res["crit_qp_unstable"], 1.0), xytext=(stab_res["crit_qp_unstable"] * 0.14, 1.035),
                    arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8.0, color="#d62728")
    ax.set_ylim(0.88, 1.09)
    ax.set_title("(c) 姿态内环滞后导致的线性稳定性分析失效边界", fontsize=10.3)
    ax.set_xlabel("水平位置权重 $q_{p,xy}$（对数坐标）")
    ax.set_ylabel("闭环最大特征值模长 $\\rho$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, frameon=True, loc="lower left")

    save_figure(fig, "ch4_fig1_stability_and_dk")

    # 图 2：多控制器闭环对照与强风 DOB 消融
    fig, axes_arr = plt.subplots(2, 2, figsize=(12.8, 8.6))
    fig.subplots_adjust(hspace=0.33, wspace=0.25)

    # (a) 全程三维跟踪误差曲线对比
    ax = axes_arr[0, 0]
    plot_specs = [
        ("A_LQR_Nom", "方案 A：基准 LQR（仅标称前馈）", "#7f7f7f", "--", 1.8),
        ("B1_HighQp", "方案 B1：放大 $Q_p$ 5×（仅标称前馈）", "#ff7f0e", "-.", 1.8),
        ("B2_HighR", "方案 B2：放大 $R$ 5×（仅标称前馈）", "#d62728", ":", 1.9),
        ("C_Opt_LQT", "方案 C：有限时域 LQT + 逆前馈 + DOB", "#2ca02c", "--", 2.0),
        ("D_Opt_LQR", "方案 D：稳态 LQR + 逆前馈 + DOB", "#0077b6", "-", 2.3),
    ]
    for key, lbl, col, ls, lw in plot_specs:
        r = runs[key]
        m = r["metrics"]
        tag = f"（RMSE={m['track_rmse_m']*100:.1f} cm, {m['status']}）"
        ax.plot(r["times"], r["err_track"] * 100.0, color=col, ls=ls, lw=lw, label=lbl + tag)
    ax.set_title("(a) 相同轨迹与初态下 5 种控制方案全程三维跟踪误差", fontsize=10.6)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("真实位置跟踪误差 / cm")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")

    # (b) 12 扇门逐门实际过门偏差（距门心 vs 0.71 m 净空红线）
    ax = axes_arr[0, 1]
    g_ids = np.arange(1, 13)
    w = 0.26
    for idx_m, (key, lbl, col) in enumerate([
        ("A_LQR_Nom", "方案 A（基准 LQR）", "#7f7f7f"),
        ("B1_HighQp", "方案 B1（高 $Q_p$）", "#ff7f0e"),
        ("D_Opt_LQR", "方案 D（LQR+逆前馈+DOB）", "#0077b6"),
    ]):
        devs = runs[key]["center_devs"] * 100.0
        xs = np.arange(1, len(devs) + 1) + (idx_m - 1) * w
        ax.bar(xs, devs, width=w, color=col, label=lbl)
    ax.axhline(71.0, color="#d62728", ls="--", lw=1.6, label="最大允许径向偏移 (71.0 cm)")
    ax.set_xticks(g_ids)
    ax.set_xticklabels([f"G{i}" for i in g_ids], fontsize=8.5)
    ax.set_ylim(0, 79.0)
    ax.set_title("(b) 12 扇门实际过门偏差 `pass_xyz` 距门心距离对比", fontsize=10.6)
    ax.set_xlabel("赛门编号")
    ax.set_ylabel("实际过门径向偏移 / cm")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    # (c) 水平控制指令 u_x(t) 与 ±7 m/s² 限幅对比
    ax = axes_arr[1, 0]
    for key, lbl, col, ls, lw in [
        ("A_LQR_Nom", "方案 A（基准 LQR）", "#7f7f7f", "--", 1.6),
        ("B1_HighQp", "方案 B1（高 $Q_p$，易振荡/限幅）", "#ff7f0e", "-.", 1.6),
        ("D_Opt_LQR", "方案 D（LQR+逆前馈+DOB 平滑控制）", "#0077b6", "-", 2.1),
    ]:
        r = runs[key]
        ax.plot(r["times"], r["u"][:, 0], color=col, ls=ls, lw=lw, label=lbl)
    ax.axhline(7.0, color="#d62728", ls=":", lw=1.4, label="外环限幅 (±7 m/s²)")
    ax.axhline(-7.0, color="#d62728", ls=":", lw=1.4)
    ax.set_ylim(-7.8, 7.8)
    ax.set_title("(c) x 轴外环控制指令 $u_x(t)$ 对比与限幅检查", fontsize=10.6)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("净加速度指令 $u_x$ / ($\\mathrm{m/s^2}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="lower right")

    # (d) 强风高噪工况 C（0.60 N 风 + 0.09 m 噪）下有无 DOB 前馈的跟踪对比
    ax = axes_arr[1, 1]
    r_no = wind_runs["C_no_dob"]
    r_yes = wind_runs["C_with_dob"]
    ax.plot(r_no["times"], r_no["err_track"] * 100.0, color="#d62728", lw=1.9, ls="--",
            label=f"关闭 DOB 前馈（RMSE={r_no['metrics']['track_rmse_m']*100:.2f} cm, 峰值={r_no['metrics']['track_max_m']*100:.1f} cm）")
    ax.plot(r_yes["times"], r_yes["err_track"] * 100.0, color="#2ca02c", lw=2.2,
            label=f"开启 9D DOB 抗风前馈（RMSE={r_yes['metrics']['track_rmse_m']*100:.2f} cm, 峰值={r_yes['metrics']['track_max_m']*100:.1f} cm）")
    ax.set_title("(d) 极端工况（0.60 N 强风 + 0.09 m 高噪）DOB 抗风收益", fontsize=10.6)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("真实三维位置跟踪误差 / cm")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    save_figure(fig, "ch4_fig2_controller_ablation")

    # 图 3：最终方案全程闭环飞行轨迹与控制指令
    rD = runs["D_Opt_LQR"]
    gates = rD["gates"]
    _, tangents, _ = axes(gates)

    fig, axes_arr = plt.subplots(2, 2, figsize=(12.6, 8.4))
    fig.subplots_adjust(hspace=0.32, wspace=0.25)

    # (a) 俯视：参考 vs 估计 vs 真实闭环轨迹
    ax = axes_arr[0, 0]
    for i in range(len(gates)):
        c = gates[i, :3]
        tv = tangents[i]
        col_g = "#e66101" if i in (7, 8) else "#1b4965"
        ax.plot([c[0] - 0.90 * tv[0], c[0] + 0.90 * tv[0]],
                [c[1] - 0.90 * tv[1], c[1] + 0.90 * tv[1]], color=col_g, lw=3.0, zorder=5)
    ax.plot(rD["ref"][:, 0], rD["ref"][:, 1], color="#999999", ls="--", lw=1.7, label="规划参考轨迹")
    ax.plot(rD["p_hat"][:, 0], rD["p_hat"][:, 1], color="#ff7f0e", ls=":", lw=1.7, label="9D DOB-KF 估计轨迹")
    ax.plot(rD["p_true"][:, 0], rD["p_true"][:, 1], color="#0077b6", lw=2.2, label="MuJoCo 真实闭环轨迹")
    ax.scatter(rD["pass_xyz"][:, 0], rD["pass_xyz"][:, 1], color="#2ca02c", s=34, zorder=7, label="实际过门点 `pass_xyz`")
    ax.set_title(f"(a) 全系统闭环实飞俯视图（12/12 完赛，用时 {rD['metrics']['time_s']:.2f} s）", fontsize=10.5)
    ax.set_xlabel("$x$ / m")
    ax.set_ylabel("$y$ / m")
    ax.set_xlim(-2.0, 33.0)
    ax.set_ylim(-4.5, 13.5)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, frameon=True, loc="lower right")

    # (b) G8->G9 反向双环实飞侧视图 (x-z)
    ax = axes_arr[0, 1]
    t_g7 = rD["passes"][6]
    t_g9 = rD["passes"][8]
    m_u = (rD["times"] >= t_g7 + 0.3) & (rD["times"] <= t_g9 + 0.5)
    ax.plot(rD["ref"][m_u, 0], rD["ref"][m_u, 2], color="#999999", ls="--", lw=1.9, label="规划参考轨迹")
    ax.plot(rD["p_true"][m_u, 0], rD["p_true"][m_u, 2], color="#0077b6", lw=2.3, label="MuJoCo 真实闭环轨迹")
    for gi, col_g, lbl_g in [(7, "#e66101", "G8 (←)"), (8, "#1f77b4", "G9 (→)")]:
        cx, cz = gates[gi, 0], gates[gi, 2]
        ax.plot([cx, cx], [cz - 0.90, cz + 0.90], color=col_g, lw=4.2, alpha=0.75)
        ax.scatter([rD["pass_xyz"][gi, 0]], [rD["pass_xyz"][gi, 2]], color="#2ca02c", s=55, zorder=8)
        ax.text(cx + 0.25, cz + 0.25, lbl_g, fontsize=8.8, color=col_g, fontweight="bold")
    ax.set_title("(b) G8→G9 反向双环真实闭环跟踪侧视图 ($x$-$z$)", fontsize=10.5)
    ax.set_xlabel("$x$ / m")
    ax.set_ylabel("$z$ / m")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, frameon=True, loc="lower left")

    # (c) 三轴位置跟踪误差分量
    ax = axes_arr[1, 0]
    e_xyz = (rD["p_true"] - rD["ref"]) * 100.0
    ax.plot(rD["times"], e_xyz[:, 0], color="#1f77b4", lw=1.8, label="$e_x(t)$")
    ax.plot(rD["times"], e_xyz[:, 1], color="#2ca02c", lw=1.8, label="$e_y(t)$")
    ax.plot(rD["times"], e_xyz[:, 2], color="#ff7f0e", lw=1.8, label="$e_z(t)$")
    ax.axhline(0.0, color="gray", lw=0.9, ls=":")
    ax.set_title(f"(c) 优化方案三轴位置跟踪误差（总 3D RMSE = {rD['metrics']['track_rmse_m']*100:.2f} cm）", fontsize=10.5)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("位置跟踪误差 / cm")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True, ncol=3)

    # (d) 三轴控制输入与限幅检查
    ax = axes_arr[1, 1]
    ax.plot(rD["times"], rD["u"][:, 0], color="#1f77b4", lw=1.8, label="$u_x(t)$")
    ax.plot(rD["times"], rD["u"][:, 1], color="#2ca02c", lw=1.8, label="$u_y(t)$")
    ax.plot(rD["times"], rD["u"][:, 2], color="#ff7f0e", lw=1.8, label="$u_z(t)$")
    ax.axhline(7.0, color="#d62728", ls="--", lw=1.3, label="外环限幅 (±7, -5)")
    ax.axhline(-7.0, color="#d62728", ls="--", lw=1.3)
    ax.axhline(-5.0, color="#9467bd", ls="-.", lw=1.2)
    ax.set_ylim(-7.8, 7.8)
    ax.set_title(f"(d) 优化方案三轴外环控制指令（限幅比例 = {rD['metrics']['sat_pct']:.2f}%）", fontsize=10.5)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("净加速度指令 / ($\\mathrm{m/s^2}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, ncol=2, loc="lower right")

    save_figure(fig, "ch4_fig3_full_closedloop_flight")


def main():
    base_param = json.loads((ROOT / "config" / "parameters.yaml").read_text("utf-8"))
    nom = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    tr = np.load(ROOT / "config" / "practice.npz")
    seed = int(tr["seeds"][0])
    gate = tr["maps"][0]

    print("=== 1. 任务书 4.1 节：参考轨迹离散化残差 d_k 量级分析 ===")
    dk_res = analyze_discretization_residual_dk(gate)
    print(" ", json.dumps(dk_res["stats"], indent=2, ensure_ascii=False))

    print("\n=== 2. 任务书 4.3 & 4.5 节：LQR/LQT 增益与耦合内环稳定性分析 ===")
    stab_res = analyze_stability_and_lqt()
    print(" ", json.dumps({k: v for k, v in stab_res.items() if k not in ("K_lqt", "qp_grid", "kp_grid", "rho_kin", "rho_cpl")}, indent=2, ensure_ascii=False))

    print("\n=== 3. 任务书 4.5 & 4.7 节：严格受控变量全系统闭环对照实验（表 4-1） ===")
    traj_dir = OUT_DIR / "trajectories"
    traj_dir.mkdir(exist_ok=True)

    configs = {
        "A_LQR_Nom": {**base_param, "ctrl_mode": "lqr", "use_inner_ff": False, "use_dob_ff": False},
        "B1_HighQp": {**base_param, "ctrl_mode": "lqr", "q_pos_xy": 140.0, "q_vel_xy": 14.0, "use_inner_ff": False, "use_dob_ff": False},
        "B2_HighR": {**base_param, "ctrl_mode": "lqr", "r_xy": 5.0, "r_z": 5.0, "use_inner_ff": False, "use_dob_ff": False},
        "C_Opt_LQT": {**base_param, "ctrl_mode": "lqt", "use_inner_ff": True, "use_dob_ff": True},
        "D_Opt_LQR": {**base_param, "ctrl_mode": "lqr", "use_inner_ff": True, "use_dob_ff": True},
    }

    runs = {}
    csv_rows = []
    print(f"  {'方案名称':14s} | {'状态':9s} | {'过门':4s} | {'用时/s':8s} | {'跟踪RMSE/cm':11s} | {'峰值误差/cm':11s} | {'限幅%':7s} | {'最大过门偏差/m':14s} | {'最小净空/m':10s}")
    for name, p in configs.items():
        row = fly(name, seed, gate, nom, p, traj_dir)
        ev = evaluate_closedloop_log(traj_dir / f"{name}.npz", row)
        runs[name] = ev
        m = ev["metrics"]
        print(
            f"  {name:14s} | {m['status']:9s} | {m['passed']:2d}/12 | {m['time_s']:8.3f} | "
            f"{m['track_rmse_m']*100:11.2f} | {m['track_max_m']*100:11.2f} | {m['sat_pct']:7.2f} | "
            f"{(m['max_pass_center_dev_m'] if m['max_pass_center_dev_m'] is not None else float('nan')):14.4f} | "
            f"{(m['min_clear_margin_m'] if m['min_clear_margin_m'] is not None else float('nan')):10.4f}"
        )
        csv_rows.append({"scheme": name, **m})

    print("\n=== 4. 极端强风高噪工况（sigma_y=0.09 m, 10% 丢测, wind=0.60 N）DOB 抗扰对照（自主设计优化内容） ===")
    wind_configs = {
        "C_no_dob": {**base_param, "noise": [0.09, 0.10, 0.60], "use_inner_ff": True, "use_dob_ff": False},
        "C_with_dob": {**base_param, "noise": [0.09, 0.10, 0.60], "use_inner_ff": True, "use_dob_ff": True},
    }
    wind_runs = {}
    for name, p in wind_configs.items():
        row = fly(name, seed, gate, nom, p, traj_dir)
        ev = evaluate_closedloop_log(traj_dir / f"{name}.npz", row)
        wind_runs[name] = ev
        m = ev["metrics"]
        print(
            f"  {name:14s} | {m['status']:9s} | {m['passed']:2d}/12 | {m['time_s']:8.3f} | "
            f"RMSE={m['track_rmse_m']*100:5.2f} cm | 峰值={m['track_max_m']*100:5.2f} cm | "
            f"最大过门偏差={m['max_pass_center_dev_m']:.4f} m"
        )
        csv_rows.append({"scheme": name, **m})

    # 保存表格与汇总 JSON
    with (OUT_DIR / "table_4_1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary = {
        "dk_analysis_4_1": dk_res["stats"],
        "stability_4_3_4_5": {k: v for k, v in stab_res.items() if k not in ("K_lqt", "qp_grid", "kp_grid", "rho_kin", "rho_cpl")},
        "table_4_1": csv_rows,
    }
    (OUT_DIR / "ch4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")

    # 绘制高清 PNG + SVG 图表
    plot_ch4_figures(dk_res, stab_res, runs, wind_runs)
    print(f"\n第四章图表已保存至: {FIG_DIR}")
    print(f"第四章数据已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
