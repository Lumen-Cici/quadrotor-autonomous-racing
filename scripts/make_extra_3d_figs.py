"""绘制第 1、4、5 章的 MuJoCo 3D 实景图和正式视频四联截图。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import DT, TS, attitude, axes, model_xml
from scripts.ch1_modeling import zoh_matrices
from scripts.make_sim_snapshots import _add_arrow, _add_polyline, _add_sphere, _project_world_to_pixel

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def _sim_openloop_full(u_const: np.ndarray, duration: float = 2.0):
    """在 MuJoCo 中运行恒定外环净加速度开环仿真，返回完整 qpos、理想 ZOH 预测与二阶滞后修正预测。"""
    gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    m = mj.MjModel.from_xml_string(model_xml(gates))
    d = mj.MjData(m)
    p0 = np.array([0.0, -6.0, 3.0], dtype=float)
    d.qpos[:3] = p0
    d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    d.qvel[:] = 0.0
    mj.mj_forward(m, d)

    _, (a3, b3, _) = zoh_matrices(TS)
    n_outer = int(round(duration / TS))
    substeps = int(round(TS / DT))

    x_ideal = np.concatenate([p0, np.zeros(3)])
    # 二阶滞后模型状态 (wn=8.086, zeta=0.8562)
    wn, zeta = 8.086, 0.8562
    p_lag, v_lag, a_lag, adot_lag = p0.copy(), np.zeros(3), np.zeros(3), np.zeros(3)

    qpos_list = [d.qpos.copy()]
    p_ideal_list = [p0.copy()]
    p_lag_list = [p0.copy()]
    tilt_list = [0.0]

    for _ in range(n_outer):
        cmd = attitude(d, u_const)
        for _ in range(substeps):
            rot = d.xmat[1].reshape(3, 3)
            d.xfrc_applied[1, :3] = rot[:, 2] * cmd[0]
            d.xfrc_applied[1, 3:] = rot @ cmd[1:]
            mj.mj_step(m, d)
            # 同步积分二阶滞后模型
            adot_dot = (wn**2) * (u_const - a_lag) - 2.0 * zeta * wn * adot_lag
            a_lag = a_lag + adot_lag * DT
            adot_lag = adot_lag + adot_dot * DT
            v_lag = v_lag + a_lag * DT
            p_lag = p_lag + v_lag * DT

        x_ideal = a3 @ x_ideal + b3 @ u_const
        rot_end = d.xmat[1].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(rot_end[2, 2], -1.0, 1.0))))
        qpos_list.append(d.qpos.copy())
        p_ideal_list.append(x_ideal[:3].copy())
        p_lag_list.append(p_lag.copy())
        tilt_list.append(tilt)

    return (
        gates,
        np.array(qpos_list),
        np.array(p_ideal_list),
        np.array(p_lag_list),
        np.array(tilt_list),
    )


def render_ch1_openloop_accel_3d():
    """图 1-5（第一章 1.5 节）：开环水平加速倾转姿态受力与理想 ZOH vs 滞后模型三维预测对比。"""
    gates, q7, _, _, tilt7 = _sim_openloop_full(np.array([7.0, 0.0, 0.0]), duration=1.4)
    _, q3, p3_id, p3_lag, _ = _sim_openloop_full(np.array([3.0, 0.0, 0.0]), duration=2.0)

    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：u_x = 7.0 m/s² 加速瞬间（k=35, t=0.70 s），机体前倾 35.5° 与受力矢量特写
        k7 = 35
        data.qpos[:] = q7[k7]
        mj.mj_forward(model, data)
        p_uav = q7[k7, :3]
        rot = data.xmat[1].reshape(3, 3)
        thrust_dir = rot[:, 2]  # 机体推力轴世界系方向

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = p_uav + np.array([0.05, 0.0, 0.05])
        cam_a.distance = 1.65
        cam_a.azimuth = 104.0
        cam_a.elevation = -12.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene

        _add_polyline(sc, q7[: k7 + 1, :3], [0.00, 0.52, 0.56, 0.96], 0.014)
        # 受力矢量：总推力 F R e3（绿）、重力 -mg e3（深灰）、水平净加速度 a_x（蓝）
        p_f_end = p_uav + thrust_dir * 1.15
        p_g_end = p_uav + np.array([0.0, 0.0, -0.92])
        p_a_end = p_uav + np.array([0.78, 0.0, 0.0])
        _add_arrow(sc, p_uav, p_f_end, 0.015, [0.10, 0.72, 0.26, 0.96])
        _add_arrow(sc, p_uav, p_g_end, 0.014, [0.35, 0.35, 0.35, 0.95])
        _add_arrow(sc, p_uav, p_a_end, 0.015, [0.12, 0.45, 0.88, 0.96])
        img_a = renderer.render().copy()

        # 右图 (b)：u_x = 3.0 m/s²（2.0 s）开环轨迹对照（理想 ZOH 领先 1.147 m vs 实测 vs 二阶滞后修正）
        data.qpos[:] = q3[-1]
        mj.mj_forward(model, data)
        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = [3.1, -6.0, 3.1]
        cam_b.distance = 8.4
        cam_b.azimuth = 102.0
        cam_b.elevation = -16.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene

        _add_polyline(sc, p3_id, [0.88, 0.16, 0.14, 0.92], 0.022, skip_alt=True)
        _add_polyline(sc, q3[:, :3], [0.10, 0.42, 0.88, 0.96], 0.030)
        _add_polyline(sc, p3_lag, [0.00, 0.64, 0.56, 0.95], 0.020, skip_alt=True)
        _add_sphere(sc, p3_id[-1], 0.095, [0.88, 0.16, 0.14, 0.96])
        _add_sphere(sc, p3_lag[-1], 0.075, [0.00, 0.64, 0.56, 0.96])
        _add_polyline(sc, np.vstack([q3[-1, :3], p3_id[-1]]), [0.88, 0.16, 0.14, 0.88], 0.014)
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.65), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) $u_x = 7.0\\,\\mathrm{m/s^2}$ 开环加速倾转姿态（倾角 35.5°，$F = 12.05\\,\\mathrm{N}$）"),
        (ax2, img_b, "(b) $u_x = 3.0\\,\\mathrm{m/s^2}$（2 s）开环预测：理想 ZOH 偏差 1.147 m vs 滞后修正"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.1, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    # 左图标注
    p_f_tip = p_uav + 0.46 * (p_f_end - p_uav)
    p_g_tip = p_uav + 0.46 * (p_g_end - p_uav)
    p_a_tip = p_uav + 0.46 * (p_a_end - p_uav)
    (uft, vft), (ugt, vgt), (uat, vat) = _project_world_to_pixel(
        np.vstack([p_f_tip, p_g_tip, p_a_tip]), cam_a, w_px, h_px, fovy
    )
    ax1.annotate(
        "倾斜总推力 $F\\mathbf{R}\\mathbf{e}_3$\n（需增至 12.05 N 保高）",
        xy=(uft, vft),
        xytext=(760, 145),
        fontsize=8.1, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=5),
    )
    ax1.annotate(
        "水平净加速度\n$u_x = 7.0\\,\\mathrm{m/s^2}$",
        xy=(uat, vat),
        xytext=(815, 395),
        fontsize=8.1, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1a5fb4", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1a5fb4", lw=1.0, shrinkB=5),
    )
    ax1.annotate(
        "重力 $-mg\\mathbf{e}_3$\n（9.81 N 竖直向下）",
        xy=(ugt, vgt),
        xytext=(315, 575),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#444444", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0, shrinkB=5),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "绿箭头：总推力矢量  |  蓝箭头：水平净加速  |  灰箭头：重力  |  青线：实飞航迹",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图标注（取 x 轴前向位置偏差）
    err_ideal = float(abs(p3_id[-1, 0] - q3[-1, 0]))
    err_lag = float(abs(p3_lag[-1, 0] - q3[-1, 0]))
    red_pct = (1.0 - err_lag / max(err_ideal, 1e-9)) * 100.0
    (uid, vid), (ure, vre), (umid, vmid) = _project_world_to_pixel(
        np.vstack([p3_id[-1], q3[-1, :3], 0.5 * (p3_id[-1] + q3[-1, :3])]), cam_b, w_px, h_px, fovy
    )
    ax2.annotate(
        f"理想 ZOH 预测终点（忽略内环滞后）\nx 向超前实测达 {err_ideal:.3f} m",
        xy=(uid, vid - 6),
        xytext=(715, 145),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        f"MuJoCo 真实终点与二阶滞后预测\n（滞后修正后 x 向误差仅 {err_lag:.3f} m，降幅 {red_pct:.1f}%）",
        xy=(ure, vre + 8),
        xytext=(430, 580),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "红虚线/红球：理想 ZOH 预测  |  蓝实线：MuJoCo 实飞  |  青虚线：二阶滞后修正预测",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch1_fig0c_openloop_accel_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第一章 1.5 开环加速 3D 图] 已生成: {out_png} (ideal_err={err_ideal:.3f}m, lag_err={err_lag:.3f}m)")


def render_ch4_lqr_lqt_geom_3d():
    """图 4-1：基准 LQR 跟踪误差矢量与末段 LQR/LQT 穿出对照。"""
    traj_dir = ROOT / "experiments" / "ch4_control" / "trajectories"
    d_a = np.load(traj_dir / "A_LQR_Nom.npz", allow_pickle=True)
    d_c = np.load(traj_dir / "C_Opt_LQT.npz", allow_pickle=True)
    d_d = np.load(traj_dir / "D_Opt_LQR.npz", allow_pickle=True)

    gates = d_a["gates"]
    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：基准 LQR（A_LQR_Nom）进入 G3 前（t=2.86 s, k=143），直观展示 e_p、v_k 与门法向 n_3
        k_s = 143
        p_a = d_a["qpos"][:, :3]
        r_a = d_a["ref"]
        v_a = d_a["velocity"]
        data.qpos[:] = d_a["qpos"][k_s]
        mj.mj_forward(model, data)

        g3 = gates[2]
        n3, t3, u3 = axes(g3)
        p_uav = p_a[k_s]
        p_ref = r_a[k_s]
        v_vec = v_a[k_s]
        v_dir = v_vec / max(np.linalg.norm(v_vec), 1e-6)

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = 0.5 * (p_uav + g3[:3]) + np.array([0.0, 0.1, 0.15])
        cam_a.distance = 4.6
        cam_a.azimuth = 118.0
        cam_a.elevation = -22.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene

        _add_polyline(sc, r_a[105:185], [0.22, 0.22, 0.22, 0.88], 0.018, skip_alt=True)
        _add_polyline(sc, p_a[105:185], [0.12, 0.45, 0.85, 0.96], 0.024)
        _add_sphere(sc, p_ref, 0.068, [0.15, 0.15, 0.15, 0.96])
        # 误差矢量 e_p = p_hat - p_ref（红）、当前速度 v_k（蓝）、门法向 n_3（绿）
        p_err_from = p_ref
        p_err_to = p_uav
        p_vel_end = p_uav + v_dir * 1.45
        p_n3_end = g3[:3] + n3 * 1.45
        _add_arrow(sc, p_err_from, p_err_to, 0.022, [0.88, 0.14, 0.14, 0.96])
        _add_arrow(sc, p_uav, p_vel_end, 0.020, [0.10, 0.45, 0.90, 0.96])
        _add_arrow(sc, g3[:3], p_n3_end, 0.020, [0.10, 0.72, 0.26, 0.96])
        img_a = renderer.render().copy()

        # 右图 (b)：G11->G12 末段减速穿出（最后 1.5 s），有限时域 LQT (C) vs 稳态 LQR (D) 实飞几乎完全重合
        t_c, p_c = d_c["time"], d_c["qpos"][:, :3]
        t_d, p_d = d_d["time"], d_d["qpos"][:, :3]
        k_t0 = int(np.searchsorted(t_d, t_d[-1] - 1.6))
        k_g12 = int(np.argmin(np.abs(t_d - float(d_d["passes"][11]))))
        data.qpos[:] = d_d["qpos"][k_g12]
        mj.mj_forward(model, data)

        g12 = gates[11]
        n12, t12, u12 = axes(g12)
        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = 0.5 * (gates[10, :3] + g12[:3]) + np.array([0.5, 0.0, 0.0])
        cam_b.distance = 8.0
        cam_b.azimuth = 115.0
        cam_b.elevation = -22.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene

        ang = np.linspace(0.0, 2.0 * np.pi, 65)
        ring12 = np.array([g12[:3] + 0.71 * (np.cos(a) * t12 + np.sin(a) * u12) for a in ang])
        _add_polyline(sc, ring12, [0.12, 0.68, 0.30, 0.92], 0.015, skip_alt=True)
        _add_polyline(sc, d_d["ref"][k_t0:], [0.22, 0.22, 0.22, 0.85], 0.018, skip_alt=True)
        _add_polyline(sc, p_c[k_t0:], [0.95, 0.50, 0.08, 0.96], 0.032, skip_alt=True)
        _add_polyline(sc, p_d[k_t0:], [0.00, 0.52, 0.56, 0.98], 0.022)
        _add_sphere(sc, d_d["pass_xyz"][11], 0.072, [0.10, 0.72, 0.26, 0.98])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.65), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) 基准 LQR 跟踪误差矢量 $\\mathbf{e}_p$ 与过门法向几何关系（G3 前）"),
        (ax2, img_b, "(b) 末段 G11→G12 穿出：有限时域 LQT 与稳态 LQR 实飞高度重合"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.1, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    ep_norm = float(np.linalg.norm(p_uav - p_ref))
    p_etip = p_err_from + 0.46 * (p_err_to - p_err_from)
    p_vtip = p_uav + 0.46 * (p_vel_end - p_uav)
    p_ntip = g3[:3] + 0.46 * (p_n3_end - g3[:3])
    (ue, ve), (uv, vv), (un, vn), (ug3, vg3) = _project_world_to_pixel(
        np.vstack([p_etip, p_vtip, p_ntip, g3[:3]]), cam_a, w_px, h_px, fovy
    )
    ax1.text(ug3, vg3 - 92, "G3", fontsize=8.8, fontweight="bold", color="#111111", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax1.annotate(
        f"位置跟踪误差 $\\mathbf{{e}}_p = \\hat{{\\mathbf{{p}}}}_k - \\mathbf{{p}}_k^{{\\mathrm{{ref}}}}$\n（此处 $|\\mathbf{{e}}_p| = {ep_norm*100:.1f}\\,\\mathrm{{cm}}$，驱动反馈纠偏）",
        xy=(ue, ve),
        xytext=(310, 575),
        fontsize=7.9, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=5),
    )
    ax1.annotate(
        "机体速度 $\\mathbf{v}_k$",
        xy=(uv, vv),
        xytext=(240, 155),
        fontsize=8.1, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1a5fb4", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1a5fb4", lw=1.0, shrinkB=5),
    )
    ax1.annotate(
        "赛门正向法向 $\\mathbf{n}_3$",
        xy=(un, vn),
        xytext=(825, 165),
        fontsize=8.1, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=5),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "灰虚线/黑球：参考轨迹  |  蓝线：基准 LQR 轨迹  |  红/蓝/绿箭头：误差 / 速度 / 门法向",
        fontsize=7.2, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    (ug11, vg11), (ug12, vg12), (up12, vp12) = _project_world_to_pixel(
        np.vstack([gates[10, :3], g12[:3], d_d["pass_xyz"][11]]), cam_b, w_px, h_px, fovy
    )
    ax2.text(ug11, vg11 - 65, "G11", fontsize=8.8, fontweight="bold", color="#111111", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax2.text(ug12, vg12 - 78, "G12", fontsize=8.8, fontweight="bold", color="#111111", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax2.annotate(
        "有限时域 LQT（橙虚线）与稳态 LQR（青实线）\n末段轨迹高度重合，均以 14.073 s 精准穿 G12\n（验证 $(N-k)T_s \\geq 1.5\\,\\mathrm{s}$ 后增益渐近一致）",
        xy=(up12, vp12 + 8),
        xytext=(485, 570),
        fontsize=7.9, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "灰虚线：参考轨迹  |  橙虚线：有限时域 LQT  |  青实线：稳态 LQR  |  绿虚圆：0.71 m 净空",
        fontsize=7.2, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch4_fig0c_lqr_lqt_geom_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第四章 4.2 基础 LQR/LQT 3D 图] 已生成: {out_png} (ep={ep_norm*100:.1f}cm)")


def render_ch5_g3_three_frames_3d():
    """图 5-6：正式赛 T1 穿越 G3 三阶段实景帧（对应表 5-2）。"""
    dt = np.load(ROOT / "results" / "trajectories" / "T1.npz", allow_pickle=True)
    gates = dt["gates"]
    p_t1, r_t1, q_t1, t_t1 = dt["qpos"][:, :3], dt["ref"], dt["qpos"], dt["time"]
    g3 = gates[2]
    n3, t3, u3 = axes(g3)

    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 760, 620
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    stages = [
        (2.8421, "(a) 2.842 s 进入门段\n速率 4.63 m/s，夹角 34.0°，误差 3.5 cm"),
        (3.2821, "(b) 3.282 s 临近门平面\n速率 3.16 m/s，夹角 11.0°，误差 9.0 cm"),
        (3.3421, "(c) 3.342 s 精确插值通过\n径偏 20.8 cm（净空 50.2 cm），夹角 4.0°"),
    ]
    ang = np.linspace(0.0, 2.0 * np.pi, 65)
    ring3 = np.array([g3[:3] + 0.71 * (np.cos(a) * t3 + np.sin(a) * u3) for a in ang])
    k0 = int(np.searchsorted(t_t1, 2.2))
    k1 = int(np.searchsorted(t_t1, 3.8))

    imgs = []
    try:
        cam = mj.MjvCamera()
        cam.lookat[:] = g3[:3] + np.array([-0.45, -0.15, 0.0])
        cam.distance = 4.25
        cam.azimuth = 122.0
        cam.elevation = -16.0

        for t_q, _ in stages:
            k = int(np.argmin(np.abs(t_t1 - t_q)))
            data.qpos[:] = q_t1[k]
            mj.mj_forward(model, data)
            renderer.update_scene(data, cam, opt)
            sc = renderer.scene
            _add_polyline(sc, ring3, [0.12, 0.68, 0.30, 0.90], 0.014, skip_alt=True)
            _add_polyline(sc, r_t1[k0:k1], [0.22, 0.22, 0.22, 0.80], 0.014, skip_alt=True)
            _add_polyline(sc, p_t1[k0 : k + 1], [0.00, 0.52, 0.56, 0.98], 0.024)
            if t_q >= 3.34:
                _add_sphere(sc, dt["pass_xyz"][2], 0.058, [0.95, 0.50, 0.08, 0.98])
            imgs.append(renderer.render().copy())
    finally:
        renderer.close()

    fig, axes_arr = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)
    fig.subplots_adjust(wspace=0.05)
    for ax, img, (_, title) in zip(axes_arr, imgs, stages):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.3, pad=6)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.85)

    out_png = FIG_DIR / "ch5_fig0c_g3_three_frames_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第五章 5.2.2 G3 三联实景帧] 已生成: {out_png}")


def render_ch5_video_replay_frames():
    """图 5-2：从正式比赛视频截取片头、关键慢放与总榜四联帧。"""
    mp4 = ROOT / "demo_replay.mp4"
    if not mp4.exists():
        mp4 = ROOT.parent / "demo_replay.mp4"
    tmp_dir = ROOT / "experiments" / "ch5_racing" / "video_frames_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    specs = [
        ("f1", "6", "(a) 正式视频片头：全链路估计—规划—控制实验方法总览"),
        ("f2", "22", "(b) 关键算法慢放（×0.21）：多速率九维 DOB-KF 进门实时滤波"),
        ("f3", "173", "(c) 关键赛段侧视慢放（×0.33）：G8→G9 反向双环 2.4 m 外扩折返"),
        ("f4", "198", "(d) 正式比赛成绩总榜：批次 DEMO-BATCH 全 13/13 完赛"),
    ]
    frames = []
    for key, ts, title in specs:
        out_f = tmp_dir / f"{key}.png"
        subprocess.run(
            [ff, "-y", "-ss", ts, "-i", str(mp4), "-frames:v", "1", str(out_f)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        frames.append((np.asarray(Image.open(out_f)), title))

    fig, axes_arr = plt.subplots(2, 2, figsize=(13.2, 7.9), dpi=300)
    fig.subplots_adjust(wspace=0.05, hspace=0.14)
    for ax, (img, title) in zip(axes_arr.ravel(), frames):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.8, pad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.85)

    out_png = FIG_DIR / "ch5_fig0d_video_replay_frames.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第五章官方录像四联实景图] 已生成: {out_png}")


if __name__ == "__main__":
    render_ch1_openloop_accel_3d()
    render_ch4_lqr_lqt_geom_3d()
    render_ch5_g3_three_frames_3d()
    render_ch5_video_replay_frames()
