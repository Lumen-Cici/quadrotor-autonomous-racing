"""第一章：离散动力学建模校验、内环阶跃辨识与开环仿真出图。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import DT, MIXER, MIXER_INV, START, TS, UP, attitude, axes, model_xml

# 中文字体配置（Windows）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

OUT_DIR = ROOT / "experiments" / "ch1_modeling"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def zoh_matrices(ts: float):
    """返回单轴 (2x2, 2x1, 1x2) 与三轴六维 (6x6, 6x3, 3x6) 离散状态空间矩阵。"""
    a1 = np.array([[1.0, ts], [0.0, 1.0]], dtype=float)
    b1 = np.array([[0.5 * ts * ts], [ts]], dtype=float)
    h1 = np.array([[1.0, 0.0]], dtype=float)

    i3 = np.eye(3)
    z3 = np.zeros((3, 3))
    a3 = np.block([[i3, ts * i3], [z3, i3]])
    b3 = np.block([[0.5 * ts * ts * i3], [ts * i3]])
    h3 = np.block([i3, z3])
    return (a1, b1, h1), (a3, b3, h3)


def verify_controllability_observability():
    """验证 1D 与 3D 离散模型的可控矩阵、可观矩阵的秩及条件数。"""
    (a1, b1, h1), (a3, b3, h3) = zoh_matrices(TS)

    # 1D
    c1 = np.hstack([b1, a1 @ b1])
    o1 = np.vstack([h1, h1 @ a1])

    # 3D (n=6)
    c3 = np.hstack([np.linalg.matrix_power(a3, k) @ b3 for k in range(6)])
    o3 = np.vstack([h3 @ np.linalg.matrix_power(a3, k) for k in range(6)])

    info = {
        "Ts_s": TS,
        "DT_s": DT,
        "B_1d": b1.ravel().tolist(),
        "C_1d": c1.tolist(),
        "det_C_1d": float(np.linalg.det(c1)),
        "rank_C_1d": int(np.linalg.matrix_rank(c1)),
        "cond_C_1d": float(np.linalg.cond(c1)),
        "O_1d": o1.tolist(),
        "det_O_1d": float(np.linalg.det(o1)),
        "rank_O_1d": int(np.linalg.matrix_rank(o1)),
        "cond_O_1d": float(np.linalg.cond(o1)),
        "rank_C_3d": int(np.linalg.matrix_rank(c3)),
        "rank_O_3d": int(np.linalg.matrix_rank(o3)),
    }
    return info


def analyze_course_geometry():
    """统计名义 12 环赛道的几何特征（间距、高度差、法向夹角），辅助 1.1/1.2 节分析。"""
    gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    normals, _, _ = axes(gates)
    centers = gates[:, :3]
    segments = []
    prev_p = START.copy()
    prev_n = np.array([1.0, 0.0, 0.0])
    for i in range(len(gates)):
        dp = centers[i] - prev_p
        dist = float(np.linalg.norm(dp))
        cos_ang = float(np.clip(prev_n @ normals[i], -1.0, 1.0))
        turn_deg = float(np.degrees(np.arccos(cos_ang)))
        segments.append({
            "segment": f"{'Start' if i == 0 else f'G{i}'}->G{i+1}",
            "distance_m": round(dist, 3),
            "dz_m": round(float(dp[2]), 3),
            "normal_turn_deg": round(turn_deg, 2),
        })
        prev_p = centers[i]
        prev_n = normals[i]
    return segments


def run_openloop_sim(
    u_func,
    duration: float = 2.0,
    ts: float = TS,
    wind: float = 0.0,
    seed: int = 754,
    p0: np.ndarray | None = None,
    keep_inner_50hz: bool = False,
):
    """在空旷区域 [0, -6, 3.5] 跑开环外环指令实验，同时算 ZOH 离散模型预测。"""
    gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    m = mj.MjModel.from_xml_string(model_xml(gates))
    d = mj.MjData(m)
    init_p = np.array([0.0, -6.0, 3.5]) if p0 is None else np.asarray(p0, float)
    d.qpos[:3] = init_p
    d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    d.qvel[:] = 0.0
    mj.mj_forward(m, d)

    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, 2.0 * np.pi, 3)

    substeps = int(round(ts / DT))
    inner_steps = int(round(TS / DT))
    assert abs(substeps * DT - ts) < 1e-12, f"ts={ts} 必须是 DT={DT} 的整数倍"
    n_outer = int(round(duration / ts))
    _, (a3, b3, _) = zoh_matrices(ts)

    x_pred = np.concatenate([init_p, np.zeros(3)])
    times = [0.0]
    p_true = [d.qpos[:3].copy()]
    v_true = [d.qvel[:3].copy()]
    a_true = [np.zeros(3)]
    p_pred = [x_pred[:3].copy()]
    v_pred = [x_pred[3:].copy()]
    u_hist = [np.asarray(u_func(0.0), float)]
    rotor_hist = [np.full(4, 9.81 / 4.0)]
    tilt_deg_hist = [0.0]
    contacts = 0

    for k in range(n_outer):
        t_k = k * ts
        u_k = np.asarray(u_func(t_k), float)
        u_clipped = np.clip(u_k, [-7.0, -7.0, -5.0], [7.0, 7.0, 7.0])

        v_prev = d.qvel[:3].copy()
        cmd = attitude(d, u_k)
        rotors = MIXER_INV @ cmd

        for s in range(substeps):
            if keep_inner_50hz and s > 0 and s % inner_steps == 0:
                cmd = attitude(d, u_k)
                rotors = MIXER_INV @ cmd
            rot = d.xmat[1].reshape(3, 3)
            d.xfrc_applied[1, :3] = (
                rot[:, 2] * cmd[0] + wind * np.sin(phase + np.array([1.2, 0.7, 0.5]) * d.time)
            )
            d.xfrc_applied[1, 3:] = rot @ cmd[1:]
            mj.mj_step(m, d)
            if d.ncon > 0:
                contacts += 1

        # 离散模型预测一步（使用限幅后的外环净加速度指令）
        x_pred = a3 @ x_pred + b3 @ u_clipped

        rot_end = d.xmat[1].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(rot_end[2, 2], -1.0, 1.0))))
        a_avg = (d.qvel[:3] - v_prev) / ts

        times.append((k + 1) * ts)
        p_true.append(d.qpos[:3].copy())
        v_true.append(d.qvel[:3].copy())
        a_true.append(a_avg.copy())
        p_pred.append(x_pred[:3].copy())
        v_pred.append(x_pred[3:].copy())
        u_hist.append(u_clipped.copy())
        rotor_hist.append(rotors.copy())
        tilt_deg_hist.append(tilt)

    times = np.asarray(times)
    p_true = np.asarray(p_true)
    v_true = np.asarray(v_true)
    a_true = np.asarray(a_true)
    p_pred = np.asarray(p_pred)
    v_pred = np.asarray(v_pred)
    u_hist = np.asarray(u_hist)
    rotor_hist = np.asarray(rotor_hist)
    tilt_deg_hist = np.asarray(tilt_deg_hist)

    err_p = np.linalg.norm(p_pred - p_true, axis=1)
    err_v = np.linalg.norm(v_pred - v_true, axis=1)
    idx_peak = int(np.argmax(err_p))

    return {
        "times": times,
        "p_true": p_true,
        "v_true": v_true,
        "a_true": a_true,
        "p_pred": p_pred,
        "v_pred": v_pred,
        "u_hist": u_hist,
        "rotor_hist": rotor_hist,
        "tilt_deg": tilt_deg_hist,
        "err_p": err_p,
        "err_v": err_v,
        "peak_err_p_m": float(err_p[idx_peak]),
        "peak_time_s": float(times[idx_peak]),
        "rmse_p_m": float(np.sqrt(np.mean(err_p**2))),
        "rmse_v_mps": float(np.sqrt(np.mean(err_v**2))),
        "max_tilt_deg": float(np.max(tilt_deg_hist)),
        "rotor_sat_ratio": float(np.mean((rotor_hist >= 5.499) | (rotor_hist <= 0.001))),
        "contacts": contacts,
    }


def identify_inner_loop_lag(step_sim: dict, u_step: float):
    """从水平阶跃响应拟合姿态内环等效一阶滞后 tau_a，并对比预测误差。"""
    t = step_sim["times"][1:]  # 对应每个外环周期的平均加速度
    a_x = step_sim["a_true"][1:, 0]
    a_z = step_sim["a_true"][1:, 2]

    # 上升时间（10% -> 90%）与峰值超调
    idx_10 = np.argmax(a_x >= 0.1 * u_step)
    idx_90 = np.argmax(a_x >= 0.9 * u_step)
    t_10 = float(t[idx_10])
    t_90 = float(t[idx_90])
    rise_time = t_90 - t_10
    overshoot_pct = float(max(0.0, (np.max(a_x) - u_step) / u_step * 100.0))

    # 网格搜索最小二乘最优等效一阶滞后时间常数 tau_a: a(t) = u * (1 - exp(-t/tau_a))
    taus = np.linspace(0.01, 0.25, 2401)
    best_tau = 0.05
    best_mse = 1e18
    for tau in taus:
        a_fit = u_step * (1.0 - np.exp(-t / tau))
        mse = float(np.mean((a_fit - a_x) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_tau = float(tau)

    # 同时给出理论二阶姿态内环解析阶跃响应 (J=0.013, Kp=0.85, Kd=0.18)
    wn = float(np.sqrt(0.85 / 0.013))
    zeta = float(0.18 / (2.0 * np.sqrt(0.85 * 0.013)))
    wd = wn * float(np.sqrt(1.0 - zeta**2))
    # 考虑 ZOH 半拍延迟 t_eff = max(0, t - Ts/2)
    t_eff = np.maximum(0.0, t - 0.5 * TS)
    a_2nd = u_step * (
        1.0
        - np.exp(-zeta * wn * t_eff)
        * (np.cos(wd * t_eff) + (zeta / np.sqrt(1.0 - zeta**2)) * np.sin(wd * t_eff))
    )
    fit_2nd_rmse = float(np.sqrt(np.mean((a_2nd - a_x) ** 2)))

    # 用辨识出的 tau_a 构造含内环一阶滞后的 9 维增广离散模型并在同一阶跃下开环前推
    alpha = float(np.exp(-TS / best_tau))
    n = len(step_sim["times"])
    p_lag = np.zeros((n, 3))
    v_lag = np.zeros((n, 3))
    a_lag = np.zeros((n, 3))
    p_lag[0] = step_sim["p_true"][0]
    for k in range(n - 1):
        u_k = step_sim["u_hist"][k]
        # 周期内平均加速度近似为 (a_k + a_{k+1})/2
        a_next = alpha * a_lag[k] + (1.0 - alpha) * u_k
        a_mid = 0.5 * (a_lag[k] + a_next)
        p_lag[k + 1] = p_lag[k] + TS * v_lag[k] + 0.5 * TS * TS * a_mid
        v_lag[k + 1] = v_lag[k] + TS * a_mid
        a_lag[k + 1] = a_next

    err_p_lag_x = np.abs(p_lag[:, 0] - step_sim["p_true"][:, 0])
    err_p_ideal_x = np.abs(step_sim["p_pred"][:, 0] - step_sim["p_true"][:, 0])

    return {
        "u_step_mps2": u_step,
        "t_10_s": round(t_10, 4),
        "t_90_s": round(t_90, 4),
        "rise_time_s": round(rise_time, 4),
        "overshoot_pct": round(overshoot_pct, 2),
        "tau_a_s": round(best_tau, 4),
        "fit_rmse_mps2": round(float(np.sqrt(best_mse)), 4),
        "wn_radps": round(wn, 3),
        "zeta": round(zeta, 4),
        "fit_2nd_rmse_mps2": round(fit_2nd_rmse, 4),
        "max_az_coupling_mps2": round(float(np.max(a_z)), 4),
        "ideal_peak_err_x_m": round(float(np.max(err_p_ideal_x)), 4),
        "lag_model_peak_err_x_m": round(float(np.max(err_p_lag_x)), 4),
        "err_reduction_pct": round(
            float((1.0 - np.max(err_p_lag_x) / max(np.max(err_p_ideal_x), 1e-12)) * 100.0), 2
        ),
        "p_lag": p_lag,
        "a_lag": a_lag,
        "a_2nd": a_2nd,
    }


def compute_thrust_envelope():
    """计算 (a_xy, a_z) 平面上的推力与力矩耦合饱和边界。"""
    g = 9.81
    a_xy_grid = np.linspace(0.0, 21.5, 431)
    a_z_grid = np.linspace(-6.5, 13.5, 401)
    AXY, AZ = np.meshgrid(a_xy_grid, a_z_grid)
    F_req = np.sqrt(AXY**2 + (g + AZ) ** 2)  # m = 1 kg

    # 检查不同力矩裕量下四个旋翼是否都在 [0, 5.5] N
    def feasible_mask(tau_roll: float, tau_pitch: float = 0.0):
        # MIXER_INV @ [F, tau_x, tau_y, 0]
        # 由 MIXER 结构可知：f_i = F/4 ± tau_x/(4*0.17) ± tau_y/(4*0.17)
        delta_f = (abs(tau_roll) + abs(tau_pitch)) / (4.0 * 0.17)
        f_max = F_req / 4.0 + delta_f
        f_min = F_req / 4.0 - delta_f
        return (f_max <= 5.5) & (f_min >= 0.0)

    # 计算保持高度 (a_z = 0) 时的最大横向加速度
    # 稳态无力矩: F <= 22 -> a_xy <= sqrt(22^2 - 9.81^2)
    a_xy_max_static = float(np.sqrt(22.0**2 - g**2))
    # 当需要滚转力矩 tau=0.25 N·m（对应角加速度约 19.2 rad/s²）时:
    delta_f_dyn = 0.25 / (4.0 * 0.17)
    F_max_dyn = 4.0 * (5.5 - delta_f_dyn)
    a_xy_max_dyn = float(np.sqrt(max(0.0, F_max_dyn**2 - g**2)))

    # 单轴外环限幅 7 m/s² 保持高度所需总推力与倾角
    F_at_ax7 = float(np.sqrt(7.0**2 + g**2))
    tilt_at_ax7 = float(np.degrees(np.arctan2(7.0, g)))
    # 双轴同时满幅 (7, 7) -> a_xy = 7*sqrt(2) = 9.8995 m/s²
    F_at_ax7_ay7 = float(np.sqrt(7.0**2 + 7.0**2 + g**2))
    tilt_at_ax7_ay7 = float(np.degrees(np.arctan2(np.hypot(7.0, 7.0), g)))
    # 满幅 (7, 7, +7) -> 必然触发单旋翼饱和！
    F_at_777 = float(np.sqrt(7.0**2 + 7.0**2 + (g + 7.0) ** 2))

    return {
        "AXY": AXY,
        "AZ": AZ,
        "F_req": F_req,
        "mask_static": feasible_mask(0.0, 0.0),
        "mask_dyn_025": feasible_mask(0.25, 0.0),
        "mask_dyn_040": feasible_mask(0.25, 0.25),
        "stats": {
            "F_hover_N": g,
            "F_max_total_N": 22.0,
            "F_at_ax7_az0_N": round(F_at_ax7, 3),
            "tilt_at_ax7_az0_deg": round(tilt_at_ax7, 2),
            "F_at_ax7_ay7_az0_N": round(F_at_ax7_ay7, 3),
            "tilt_at_ax7_ay7_az0_deg": round(tilt_at_ax7_ay7, 2),
            "F_at_7_7_7_N": round(F_at_777, 3),
            "a_xy_max_static_az0_mps2": round(a_xy_max_static, 3),
            "a_xy_max_dyn_tau025_az0_mps2": round(a_xy_max_dyn, 3),
            "F_max_dyn_tau025_N": round(F_max_dyn, 3),
        },
    }


def save_figure(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_figures(results: dict, lag3: dict, env: dict):
    # 图 1：离散模型开环验证四联图
    fig, axes_arr = plt.subplots(2, 2, figsize=(12.2, 8.6))
    fig.subplots_adjust(hspace=0.33, wspace=0.25)

    # (a) 悬停工况（无风 vs 0.25 N 风扰）
    ax = axes_arr[0, 0]
    ax.plot(results["hover_nowind"]["times"], results["hover_nowind"]["err_p"] * 100,
            label="悬停（无风扰）", lw=2.0, color="#1f77b4")
    ax.plot(results["hover_wind"]["times"], results["hover_wind"]["err_p"] * 100,
            label="悬停（0.25 N 正弦风扰）", lw=2.0, color="#d62728")
    ax.set_title("(a) 悬停工况开环位置预测偏差（$T_s=20$ ms）", fontsize=11)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("三维位置偏差 / cm")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # (b) 直线加速：理想 ZOH vs 含一阶内环滞后模型对比
    ax = axes_arr[0, 1]
    s3 = results["accel_3"]
    s7 = results["accel_7"]
    ax.plot(s3["times"], s3["err_p"] * 100, label="理想 ZOH（$u_x=3\\,\\mathrm{m/s^2}$）", lw=2.0, color="#1f77b4")
    ax.plot(s3["times"], np.linalg.norm(lag3["p_lag"] - s3["p_true"], axis=1) * 100,
            label=f"含内环滞后模型（$\\tau_a={lag3['tau_a_s']}$ s，$u_x=3$）", lw=2.0, ls="--", color="#2ca02c")
    ax.plot(s7["times"], s7["err_p"] * 100, label="理想 ZOH（$u_x=7\\,\\mathrm{m/s^2}$）", lw=2.0, color="#ff7f0e")
    ax.set_title("(b) 直线阶跃加速开环位置预测偏差", fontsize=11)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("三维位置偏差 / cm")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.8)

    # (c) 直线加速下的 z 轴高度耦合漂移
    ax = axes_arr[1, 0]
    dz3 = (s3["p_true"][:, 2] - s3["p_pred"][:, 2]) * 100
    dz7 = (s7["p_true"][:, 2] - s7["p_pred"][:, 2]) * 100
    ax.plot(s3["times"], dz3, label="$u_x=3\\,\\mathrm{m/s^2}$（最大倾角 %.1f°）" % s3["max_tilt_deg"], lw=2.0, color="#1f77b4")
    ax.plot(s7["times"], dz7, label="$u_x=7\\,\\mathrm{m/s^2}$（最大倾角 %.1f°）" % s7["max_tilt_deg"], lw=2.0, color="#ff7f0e")
    ax.axhline(0.0, color="gray", lw=1.0, ls=":")
    ax.set_title("(c) 横向加速过渡过程引起的竖直轴高度耦合偏差", fontsize=11)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("高度偏差 $z_{\\mathrm{true}}-z_{\\mathrm{pred}}$ / cm")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # (d) 改变采样周期 Ts 对连续指令的 ZOH 离散化误差影响
    ax = axes_arr[1, 1]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for ts_ms, col in zip([20, 40, 100, 200], colors):
        sim = results[f"sine_ts{ts_ms}"]
        t = sim["times"]
        amp = np.array([4.0, 0.0, 1.5])
        p_cont = sim["p_true"][0] + (amp / np.pi)[None, :] * (t - np.sin(np.pi * t) / np.pi)[:, None]
        zoh_err = np.linalg.norm(sim["p_pred"] - p_cont, axis=1)
        ax.plot(t, zoh_err * 100, label=f"$T_s={ts_ms}$ ms（ZOH峰值 {np.max(zoh_err)*100:.2f} cm）",
                lw=2.0, color=col)
    ax.set_ylim(0.0, 46.0)
    ax.set_title("(d) 正弦变加速下不同采样周期 $T_s$ 的 ZOH 离散化误差", fontsize=11)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("相对连续积分的位置误差 / cm")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    save_figure(fig, "ch1_fig1_model_validation")

    # 图 2：姿态内环阶跃辨识与推力-力矩饱和包络
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(wspace=0.25)

    # 左图：阶跃加速度响应与二阶理论/一阶等效辨识
    t_a = s3["times"][1:]
    a_fit = 3.0 * (1.0 - np.exp(-t_a / lag3["tau_a_s"]))
    ax1.plot(t_a, np.full_like(t_a, 3.0), "k:", lw=1.4, label="外环期望指令 $u_x=3.0\\,\\mathrm{m/s^2}$")
    ax1.plot(t_a, s3["a_true"][1:, 0], color="#1f77b4", lw=2.6, label="MuJoCo 实测水平净加速度 $a_x$")
    ax1.plot(t_a, lag3["a_2nd"], color="#ff7f0e", ls="--", lw=2.0,
             label=f"理论二阶内环 ($\\omega_n={lag3['wn_radps']:.2f},\\,\\zeta={lag3['zeta']:.2f}$)")
    ax1.plot(t_a, a_fit, color="#d62728", ls="-.", lw=1.7,
             label=f"等效一阶滞后 ($\\tau_a={lag3['tau_a_s']:.3f}$ s)")
    ax1.plot(t_a, s3["a_true"][1:, 2], color="#2ca02c", lw=1.7, alpha=0.9, label="实测竖直耦合加速度 $a_z$")
    ax1.set_xlim(0.0, 0.75)
    ax1.set_ylim(-0.1, 3.25)
    ax1.set_title("(a) 姿态内环水平加速度阶跃响应与动力学辨识", fontsize=11)
    ax1.set_xlabel("时间 / s")
    ax1.set_ylabel("净加速度 / ($\\mathrm{m/s^2}$)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, fontsize=8.3, loc="center right")

    # 右图：(a_xy, a_z) 可行域与旋翼饱和边界
    AXY, AZ = env["AXY"], env["AZ"]
    ax2.contourf(AXY, AZ, env["mask_static"].astype(float), levels=[0.5, 1.5], colors=["#dcecf7"], alpha=0.7)
    ax2.contourf(AXY, AZ, env["mask_dyn_025"].astype(float), levels=[0.5, 1.5], colors=["#b7e4c7"], alpha=0.6)
    ax2.contour(AXY, AZ, env["mask_static"].astype(float), levels=[0.5], colors=["#1f77b4"], linewidths=2.0)
    ax2.contour(AXY, AZ, env["mask_dyn_025"].astype(float), levels=[0.5], colors=["#2ca02c"], linewidths=2.0)
    ax2.contour(AXY, AZ, env["mask_dyn_040"].astype(float), levels=[0.5], colors=["#d62728"], linewidths=1.8, linestyles="--")

    rect_1axis = plt.Rectangle((0, -5), 7.0, 12.0, fill=False, ec="#222222", lw=1.8, ls="-.")
    ax2.add_patch(rect_1axis)
    rect_2axis = plt.Rectangle((0, -5), 7.0 * np.sqrt(2), 12.0, fill=False, ec="#ff7f0e", lw=1.7, ls=":")
    ax2.add_patch(rect_2axis)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.0, label="稳态总推力边界 ($F \\leq 22$ N, $\\tau=0$)"),
        Line2D([0], [0], color="#2ca02c", lw=2.0, label="单轴机动裕量 ($|\\tau_x|=0.25\\,\\mathrm{N\\cdot m}$)"),
        Line2D([0], [0], color="#d62728", lw=1.8, ls="--", label="双轴急转裕量 ($|\\tau_x|=|\\tau_y|=0.25$)"),
        Line2D([0], [0], color="#222222", lw=1.8, ls="-.", label="外环单轴限幅框 ($|a_x|\\leq 7$)"),
        Line2D([0], [0], color="#ff7f0e", lw=1.7, ls=":", label="外环双轴合成框 ($a_{xy}\\leq 7\\sqrt{2}$)"),
    ]
    ax2.scatter([7.0, 7.0 * np.sqrt(2)], [0.0, 7.0], color=["#1f77b4", "#d62728"], zorder=5, s=42)
    ax2.annotate("(7, 0)\nF=12.05 N", xy=(7.0, 0.0), xytext=(10.8, -1.6),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=8.4, color="#1f77b4")
    ax2.annotate("(9.9, 7)\nF=19.51 N\n双轴急转已饱和", xy=(7.0 * np.sqrt(2), 7.0), xytext=(10.8, 3.2),
                 arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8.4, color="#d62728")
    ax2.set_xlim(0.0, 21.0)
    ax2.set_ylim(-6.2, 13.2)
    ax2.set_title("(b) 单旋翼 [0, 5.5] N 推力-力矩耦合可行加速度包络", fontsize=11)
    ax2.set_xlabel("水平合成净加速度 $a_{xy}$ / ($\\mathrm{m/s^2}$)")
    ax2.set_ylabel("竖直净加速度 $a_z$ / ($\\mathrm{m/s^2}$)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(handles=handles, frameon=True, fontsize=7.8, loc="upper right")

    save_figure(fig, "ch1_fig2_inner_loop_and_envelope")


def main():
    print("=== 1. 验证离散状态空间模型、可控性与可观性 ===")
    co = verify_controllability_observability()
    print(json.dumps(co, indent=2, ensure_ascii=False))

    print("\n=== 2. 赛道几何特征分析 ===")
    course_info = analyze_course_geometry()
    for seg in course_info:
        print(f"  {seg['segment']:10s} | 距离={seg['distance_m']:6.3f} m | dz={seg['dz_m']:+6.3f} m | 法向转角={seg['normal_turn_deg']:6.2f}°")

    print("\n=== 3. 运行 MuJoCo 模型验证仿真实验 ===")
    sine_u = lambda t: np.array([4.0 * np.sin(2.0 * np.pi * 0.5 * t), 0.0, 1.5 * np.sin(2.0 * np.pi * 0.5 * t)])

    results = {
        "hover_nowind": run_openloop_sim(lambda t: [0.0, 0.0, 0.0], duration=2.0, ts=0.02, wind=0.0),
        "hover_wind": run_openloop_sim(lambda t: [0.0, 0.0, 0.0], duration=2.0, ts=0.02, wind=0.25),
        "accel_3": run_openloop_sim(lambda t: [3.0, 0.0, 0.0], duration=2.0, ts=0.02, wind=0.0),
        "accel_7": run_openloop_sim(lambda t: [7.0, 0.0, 0.0], duration=2.0, ts=0.02, wind=0.0),
        "sine_ts20": run_openloop_sim(sine_u, duration=2.0, ts=0.02, wind=0.0, keep_inner_50hz=True),
        "sine_ts40": run_openloop_sim(sine_u, duration=2.0, ts=0.04, wind=0.0, keep_inner_50hz=True),
        "sine_ts100": run_openloop_sim(sine_u, duration=2.0, ts=0.10, wind=0.0, keep_inner_50hz=True),
        "sine_ts200": run_openloop_sim(sine_u, duration=2.0, ts=0.20, wind=0.0, keep_inner_50hz=True),
    }

    # 检查全部仿真均无碰撞干扰
    for name, res in results.items():
        assert res["contacts"] == 0, f"实验 {name} 发生碰撞 ({res['contacts']})"

    # 额外计算正弦变加速下不同 Ts 的纯 ZOH 离散化误差（相对连续解析积分）
    zoh_disc_stats = []
    amp = np.array([4.0, 0.0, 1.5])
    for ts_ms in [20, 40, 100, 200]:
        sim = results[f"sine_ts{ts_ms}"]
        t = sim["times"]
        p_cont = sim["p_true"][0] + (amp / np.pi)[None, :] * (t - np.sin(np.pi * t) / np.pi)[:, None]
        zoh_err = np.linalg.norm(sim["p_pred"] - p_cont, axis=1)
        idx = int(np.argmax(zoh_err))
        zoh_disc_stats.append({
            "Ts_ms": ts_ms,
            "zoh_peak_err_m": round(float(zoh_err[idx]), 6),
            "zoh_peak_time_s": round(float(t[idx]), 4),
            "mujo_vs_cont_peak_m": round(float(np.max(np.linalg.norm(sim["p_true"] - p_cont, axis=1))), 6),
        })

    # 表 1-1 汇总
    table_rows = [
        ("悬停（无风扰）", 20, results["hover_nowind"]),
        ("悬停（0.25 N 正弦风扰）", 20, results["hover_wind"]),
        ("直线加速（u_x = 3 m/s²）", 20, results["accel_3"]),
        ("直线加速（u_x = 7 m/s²）", 20, results["accel_7"]),
        ("正弦变加速（基准周期）", 20, results["sine_ts20"]),
        ("正弦变加速（2倍周期）", 40, results["sine_ts40"]),
        ("正弦变加速（5倍周期）", 100, results["sine_ts100"]),
        ("正弦变加速（10倍周期）", 200, results["sine_ts200"]),
    ]

    csv_rows = []
    print("\n--- 表 1-1 不同工况下的模型预测与实测偏差（2.0 s 开环） ---")
    print(f"{'试验工况':26s} | {'Ts/ms':5s} | {'峰值偏差/m':10s} | {'对应时刻/s':9s} | {'位置RMSE/m':10s} | {'速度RMSE':8s} | {'最大倾角':8s} | {'旋翼饱和%':8s}")
    for label, ts_ms, r in table_rows:
        print(
            f"{label:26s} | {ts_ms:5d} | {r['peak_err_p_m']:10.5f} | {r['peak_time_s']:9.3f} | "
            f"{r['rmse_p_m']:10.5f} | {r['rmse_v_mps']:8.4f} | {r['max_tilt_deg']:7.2f}° | {r['rotor_sat_ratio']*100:7.2f}%"
        )
        csv_rows.append({
            "case": label,
            "Ts_ms": ts_ms,
            "peak_err_p_m": round(r["peak_err_p_m"], 6),
            "peak_time_s": round(r["peak_time_s"], 4),
            "rmse_p_m": round(r["rmse_p_m"], 6),
            "rmse_v_mps": round(r["rmse_v_mps"], 6),
            "max_tilt_deg": round(r["max_tilt_deg"], 3),
            "rotor_sat_pct": round(r["rotor_sat_ratio"] * 100.0, 3),
        })

    print("\n=== 4. 姿态内环滞后辨识与推力包络分析（自主设计优化内容） ===")
    lag3 = identify_inner_loop_lag(results["accel_3"], 3.0)
    lag7 = identify_inner_loop_lag(results["accel_7"], 7.0)
    print("  u_x = 3 m/s² 辨识结果:", {k: v for k, v in lag3.items() if k not in ("p_lag", "a_lag", "a_2nd")})
    print("  u_x = 7 m/s² 辨识结果:", {k: v for k, v in lag7.items() if k not in ("p_lag", "a_lag", "a_2nd")})

    env = compute_thrust_envelope()
    print("  推力与饱和包络关键参数:", json.dumps(env["stats"], indent=2, ensure_ascii=False))

    # 保存汇总 JSON 与 CSV
    with (OUT_DIR / "table_1_1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary = {
        "controllability_observability": co,
        "course_geometry": course_info,
        "table_1_1": csv_rows,
        "zoh_discretization_vs_continuous": zoh_disc_stats,
        "inner_loop_id_u3": {k: v for k, v in lag3.items() if k not in ("p_lag", "a_lag", "a_2nd")},
        "inner_loop_id_u7": {k: v for k, v in lag7.items() if k not in ("p_lag", "a_lag", "a_2nd")},
        "thrust_envelope": env["stats"],
    }
    print("\n--- 采样周期 Ts 对连续指令的 ZOH 离散化误差与 MuJoCo 跟踪误差 ---")
    for z in zoh_disc_stats:
        print(f"  Ts={z['Ts_ms']:3d} ms | 纯ZOH离散化峰值={z['zoh_peak_err_m']*100:6.2f} cm | MuJoCo相对连续理想峰值={z['mujo_vs_cont_peak_m']*100:6.2f} cm")
    (OUT_DIR / "ch1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")

    # 绘制高清 PNG + 可编辑 SVG 图源
    plot_figures(results, lag3, env)
    print(f"\n图表已保存至: {FIG_DIR}")
    print(f"数据已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
