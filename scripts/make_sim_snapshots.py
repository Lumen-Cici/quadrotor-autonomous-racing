"""用 MuJoCo 离屏渲染生成各章三维仿真场景截图。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import axes, model_xml
from replay import Flight
from scripts.ch2_kalman import load_log, reconstruct_wind_true, replay_estimator
from src.estimator import AugmentedDOBEstimator9D, KalmanEstimator6D
from src.planner import plan_baseline_quintic, plan_min_snap

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def _add_sphere(scene, pos: np.ndarray, radius: float, rgba: list[float]):
    """向 MuJoCo 场景追加 3D 球体（用于观测散点或 3σ 置信球）。"""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=float),
        np.asarray(pos, dtype=float),
        np.eye(3, dtype=float).ravel(),
        np.array(rgba, dtype="f"),
    )
    scene.ngeom += 1


def _add_arrow(scene, p_from: np.ndarray, p_to: np.ndarray, radius: float, rgba: list[float]):
    """向 MuJoCo 场景追加 3D 矢量箭头（用于真实/估计风扰加速度矢量）。"""
    if scene.ngeom >= scene.maxgeom or np.allclose(p_from, p_to):
        return
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_ARROW,
        np.zeros(3, dtype=float),
        np.zeros(3, dtype=float),
        np.eye(3, dtype=float).ravel(),
        np.array(rgba, dtype="f"),
    )
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, radius, np.asarray(p_from, float), np.asarray(p_to, float))
    scene.ngeom += 1


def _add_polyline(scene, points: np.ndarray, rgba: list[float], radius: float, skip_alt: bool = False):
    """向 MuJoCo 渲染场景追加 3D 胶囊折线（与 replay.py 同源风格）。"""
    zero = np.zeros(3, dtype=float)
    eye = np.eye(3, dtype=float).ravel()
    col = np.array(rgba, dtype="f")
    typ = mj.mjtGeom.mjGEOM_CAPSULE
    for k, (p, q) in enumerate(zip(points, points[1:])):
        if skip_alt and k % 2 == 1:
            continue
        if scene.ngeom >= scene.maxgeom:
            break
        if not (np.isfinite(p).all() and np.isfinite(q).all()) or np.allclose(p, q):
            continue
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, typ, zero, zero, eye, col)
        mj.mjv_connector(geom, typ, radius, p, q)
        scene.ngeom += 1


def _project_world_to_pixel(world_pts: np.ndarray, cam: mj.MjvCamera, width: int, height: int, fovy_deg: float = 45.0):
    """将世界系 3D 点投影到 MuJoCo 自由相机像素坐标 (u, v)。"""
    az = math.radians(cam.azimuth)
    el = math.radians(cam.elevation)
    # MuJoCo 自由相机：相机位于 lookat - forward * distance
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    forward /= np.linalg.norm(forward)
    cam_pos = np.asarray(cam.lookat, dtype=float) - forward * float(cam.distance)
    up_world = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    fy = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    cx, cy = width * 0.5, height * 0.5

    pts = np.atleast_2d(world_pts)
    out = []
    for p in pts:
        d = p - cam_pos
        z = float(np.dot(d, forward))
        x = float(np.dot(d, right))
        y = float(np.dot(d, up))
        if z <= 1e-4:
            out.append((np.nan, np.nan))
        else:
            out.append((cx + fx * x / z, cy - fy * y / z))
    return out


def render_ch1_arena_overview():
    """图 1-1：十二环赛道鸟瞰与穿门净空近景。"""
    practice_root = ROOT / "practice"
    summary = json.loads((practice_root / "summary.json").read_text("utf-8-sig"))
    fl = Flight(practice_root, summary["runs"][0])

    # 使用名义 12 门配置（或 practice 实跑赛门，二者几何拓扑一致）
    w_px, h_px = 1200, 820
    m = mj.MjModel.from_xml_string(model_xml(fl.gates))
    m.vis.global_.offwidth = w_px
    m.vis.global_.offheight = h_px
    m.vis.quality.offsamples = 4
    m.vis.quality.numslices = 24
    m.vis.quality.numstacks = 12
    fovy = float(m.vis.global_.fovy)
    data = mj.MjData(m)
    renderer = mj.Renderer(m, height=h_px, width=w_px, max_geom=3500)

    try:
        # 左图 (a)：赛道全局鸟瞰
        state0, _ = fl.sample(0.0)
        data.qpos[:7] = state0
        mj.mj_forward(m, data)

        bounds = np.vstack((fl.gates[:, :3], fl.pos))
        cam_a = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_a)
        cam_a.type = mj.mjtCamera.mjCAMERA_FREE
        cam_a.lookat[:] = (bounds.max(0) + bounds.min(0)) * 0.5 + np.array([-0.2, 0.2, -0.1])
        cam_a.distance = float(np.ptp(bounds[:, 0])) * 1.06
        cam_a.elevation = -32.0
        cam_a.azimuth = 108.0

        renderer.update_scene(data, camera=cam_a)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0
        # 叠加完整闭环飞行轨迹（青绿色），直观呈现 12 门三维串联拓扑
        _add_polyline(sc, fl.pos[::5], [0.05, 0.55, 0.48, 0.92], 0.055)
        img_a = renderer.render().copy()

        # 右图 (b)：四旋翼倾斜穿门近景
        # 定位穿过 G3（或 G1）前的瞬间：清晰展示机体 4 旋翼倾角与圆环净空
        g_idx = 2  # G3 (0-based = 2)，高低弯处存在明显滚转/俯仰倾角
        where = np.flatnonzero(fl.target == g_idx)
        t_pass = float(fl.time[where[-1]]) if len(where) else 2.5
        t_shot = max(0.0, t_pass - 0.14)
        state_b, idx_b = fl.sample(t_shot)
        data.qpos[:7] = state_b
        mj.mj_forward(m, data)

        g_pos = fl.gates[g_idx, :3]
        p_uav = state_b[:3].copy()
        cam_b = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_b)
        cam_b.type = mj.mjtCamera.mjCAMERA_FREE
        cam_b.lookat[:] = 0.55 * p_uav + 0.45 * g_pos
        cam_b.distance = 3.15
        cam_b.elevation = -14.0
        cam_b.azimuth = float(fl.gates[g_idx, 3]) + 46.0

        renderer.update_scene(data, camera=cam_b)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0
        _add_polyline(sc, np.vstack([fl.pos[max(0, idx_b - 60) : idx_b + 1 : 2], p_uav]), [0.08, 0.60, 0.50, 0.95], 0.016)
        if len(fl.plan) > idx_b and np.isfinite(fl.plan[idx_b]).all():
            _add_polyline(sc, fl.plan[idx_b], [0.85, 0.30, 0.10, 0.95], 0.019, skip_alt=True)
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    # 拼装左右双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.95), dpi=300)
    fig.subplots_adjust(wspace=0.05)

    # 左图 (a)
    ax1.imshow(img_a)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax1.set_title("(a) 十二环三维竞速赛道 MuJoCo 全局鸟瞰与空间拓扑", fontsize=11.0, pad=7)

    # 精准投影并标注关键赛门与起点（确保全部留白于画框内部、互不遮挡）
    key_pts = [
        ("起点 (0,0,1.5)m", np.array([0.0, 0.0, 1.5]), (55, -58)),
        ("G1", fl.gates[0, :3], (0, 44)),
        ("G2", fl.gates[1, :3], (10, 44)),
        ("G3 (2.8m)", fl.gates[2, :3], (-24, 52)),
        ("G4 (1.5m)", fl.gates[3, :3], (18, 42)),
        ("G5 (3.4m)", fl.gates[4, :3], (22, -46)),
        ("G6", fl.gates[5, :3], (46, -34)),
        ("G8 (4.8m)", fl.gates[7, :3], (-52, -46)),
        ("G9 (1.5m)", fl.gates[8, :3], (-105, -2)),
        ("G11", fl.gates[10, :3], (-4, 48)),
        ("G12 (终点)", fl.gates[11, :3], (-66, -54)),
    ]
    proj_a = _project_world_to_pixel(np.array([p for _, p, _ in key_pts]), cam_a, w_px, h_px, fovy)
    for (lbl, _, (dx, dy)), (u, v) in zip(key_pts, proj_a):
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        is_hi = ("G8" in lbl) or ("G9" in lbl) or ("起点" in lbl) or ("终点" in lbl)
        ax1.annotate(
            lbl,
            xy=(u, v),
            xytext=(u + dx, v + dy),
            fontsize=8.0,
            fontweight="bold" if is_hi else "normal",
            color="#111111",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#333333", alpha=0.90, lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.8, shrinkA=2, shrinkB=4),
        )

    # 右图 (b)
    ax2.imshow(img_b)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax2.set_title("(b) 四旋翼倾斜穿门（G3）近景与圆环净空示意", fontsize=11.0, pad=7)

    # 精准投影机体与 G3 圆环右上沿，避免标注框遮挡圆环
    g3_top_r = g_pos + np.array([0.0, -0.58, 0.72])
    proj_b = _project_world_to_pixel(np.vstack([p_uav, g3_top_r, g_pos]), cam_b, w_px, h_px, fovy)
    u_uav, v_uav = proj_b[0]
    u_top, v_top = proj_b[1]

    ax2.annotate(
        "四旋翼机体\n碰撞球半径 $r_{\\mathrm{UAV}} = 0.19\\,\\mathrm{m}$",
        xy=(u_uav - 8, v_uav - 14),
        xytext=(max(210, u_uav - 245), max(110, v_uav - 165)),
        fontsize=8.4,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#222222", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "赛门圆环 G3（净半径 $r = 0.90\\,\\mathrm{m}$）\n最大允许径向偏移 $0.71\\,\\mathrm{m}$",
        xy=(u_top, v_top),
        xytext=(min(w_px - 260, max(u_top + 135, 860)), 96),
        fontsize=8.4,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#222222", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.0, shrinkB=6),
    )
    # 底部简洁图例条
    ax2.text(
        24,
        h_px - 28,
        "青绿实线：真实已飞航迹   |   橙红虚线：在线局部规划轨迹",
        fontsize=8.3,
        color="#111111",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#444444", alpha=0.88, lw=0.7),
    )

    out_png = FIG_DIR / "ch1_fig0_arena_overview.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第一章 3D 实景图] 已生成: {out_png}")


def render_ch2_kf_3d_scene():
    """图 2-3：工况 C 高噪丢测空间滤波近景与 9D DOB-KF 风扰矢量。"""
    log_c = load_log(ROOT / "experiments" / "kf1" / "C.npz")
    res_dob = replay_estimator(log_c, AugmentedDOBEstimator9D(sigma_y=0.04, adaptive_r=True))
    seed = int(np.load(ROOT / "config" / "practice.npz")["seeds"][0])
    times = log_c["time"]
    d_true = reconstruct_wind_true(seed, 0.60, times)
    p_true = res_dob["p_true"]
    p_hat = res_dob["p_hat"]
    d_hat = res_dob["d_hat"]
    y_arr = res_dob["y"]
    p_std = res_dob["p_std"]
    valid_mask = res_dob["valid_mask"]

    w_px, h_px = 1200, 820
    m = mj.MjModel.from_xml_string(model_xml(log_c["gates"]))
    m.vis.global_.offwidth = w_px
    m.vis.global_.offheight = h_px
    m.vis.quality.offsamples = 4
    m.vis.quality.numslices = 24
    m.vis.quality.numstacks = 12
    fovy = float(m.vis.global_.fovy)
    data = mj.MjData(m)
    renderer = mj.Renderer(m, height=h_px, width=w_px, max_geom=4000)

    try:
        # 左图 (a)：工况 C 连续丢测前后空间滤波近景
        # 最长连续丢测区间：prev=77.52 s (k=3876), dropped=77.56/77.60/77.64 s, next=77.68 s (k=3884)
        k_win0 = 3815  # 76.30 s
        k_win1 = 3915  # 78.30 s
        k_shot_a = 3884  # 77.68 s 观测恢复瞬间（盲飞段紧随其后）
        data.qpos[:7] = log_c["qpos"][k_shot_a]
        mj.mj_forward(m, data)

        seg_p = p_true[k_win0 : k_win1 + 1]
        center_a = 0.5 * (seg_p.min(0) + seg_p.max(0))
        cam_a = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_a)
        cam_a.type = mj.mjtCamera.mjCAMERA_FREE
        cam_a.lookat[:] = center_a + np.array([0.0, 0.0, 0.03])
        cam_a.distance = 2.65
        cam_a.elevation = -24.0
        cam_a.azimuth = 142.0

        renderer.update_scene(data, camera=cam_a)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 1) 真实轨迹（深蓝细线）
        _add_polyline(sc, p_true[k_win0 : k_win1 + 1], [0.10, 0.25, 0.62, 0.90], 0.008)
        # 2) 9D DOB-KF 滤波轨迹（青绿主线）
        _add_polyline(sc, p_hat[k_win0 : k_win1 + 1], [0.04, 0.62, 0.50, 0.98], 0.013)
        # 3) 连续 3 次丢测 160 ms 盲飞段（亮红高亮强调，k=3876..3884）
        _add_polyline(sc, p_hat[3876:3885], [0.88, 0.16, 0.14, 1.0], 0.019)
        # 4) 原始含噪 25 Hz 位置观测散点（橙色 3D 球体）
        raw_pts_win = []
        for k in range(k_win0, k_win1 + 1):
            if valid_mask[k]:
                _add_sphere(sc, y_arr[k], 0.022, [0.92, 0.45, 0.08, 0.88])
                raw_pts_win.append((k, y_arr[k]))
        img_a = renderer.render().copy()

        # 右图 (b)：9D DOB-KF 机体风扰矢量与 3σ 置信球
        # 在稳态段 t in [6, 30] s 寻找风扰幅值大、且估计准确、且存在明显原始位置观测跳点的时刻
        best_k = None
        best_score = -1e9
        for k in range(300, 1500):
            if not valid_mask[k]:
                continue
            d_norm = float(np.linalg.norm(d_true[k]))
            d_err = float(np.linalg.norm(d_hat[k] - d_true[k]))
            raw_err = float(np.linalg.norm(y_arr[k] - p_true[k]))
            est_err = float(np.linalg.norm(p_hat[k] - p_true[k]))
            # 期望风扰幅值 > 0.82 m/s^2、风扰估计误差 < 0.12、原始观测偏差明显 (>0.16 m) 且滤波精度高 (<0.04 m)
            if d_norm > 0.82 and d_err < 0.12 and 0.16 < raw_err < 0.28 and est_err < 0.04:
                score = d_norm - 3.0 * d_err + 0.5 * raw_err
                if score > best_score:
                    best_score = score
                    best_k = k
        if best_k is None:
            best_k = 500
        k_shot_b = best_k
        data.qpos[:7] = log_c["qpos"][k_shot_b]
        mj.mj_forward(m, data)

        p_uav_b = p_true[k_shot_b].copy()
        p_hat_b = p_hat[k_shot_b].copy()
        y_raw_b = y_arr[k_shot_b].copy()
        d_true_b = d_true[k_shot_b].copy()
        d_hat_b = d_hat[k_shot_b].copy()
        r_3sig = float(3.0 * np.mean(p_std[k_shot_b]))  # 约 0.08~0.09 m

        # 选一个与风扰矢量近似垂直的侧视方位角，使两支 3D 箭头完整舒展无透视缩短
        wind_az = math.degrees(math.atan2(d_true_b[1], d_true_b[0]))
        cam_b = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_b)
        cam_b.type = mj.mjtCamera.mjCAMERA_FREE
        cam_b.lookat[:] = p_uav_b + 0.18 * (d_true_b / max(np.linalg.norm(d_true_b), 1e-6))
        cam_b.distance = 1.38
        cam_b.elevation = -18.0
        cam_b.azimuth = wind_az + 82.0

        renderer.update_scene(data, camera=cam_b)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 近期滤波轨迹尾迹
        _add_polyline(sc, p_hat[max(0, k_shot_b - 30) : k_shot_b + 1], [0.04, 0.62, 0.50, 0.90], 0.008)
        # 1) ±3σ 位置后验置信球（围绕滤波估计中心 p_hat_b，半透明浅青蓝）
        _add_sphere(sc, p_hat_b, r_3sig, [0.12, 0.55, 0.85, 0.24])
        # 2) 当前拍原始含噪观测点 y_k（橙色球 + 细虚线连向真实质心，突出 18~25 cm 跳变）
        _add_sphere(sc, y_raw_b, 0.022, [0.95, 0.45, 0.05, 0.95])
        _add_polyline(sc, np.vstack([p_uav_b, y_raw_b]), [0.95, 0.45, 0.05, 0.55], 0.004)
        # 3) 真实风扰加速度矢量（深蓝 3D 箭头）与 9D DOB-KF 在线估计矢量（鲜红 3D 箭头）
        vec_scale = 0.48
        tip_true = p_uav_b + vec_scale * d_true_b
        tip_hat = p_uav_b + vec_scale * d_hat_b
        _add_arrow(sc, p_uav_b, tip_true, 0.015, [0.08, 0.36, 0.82, 0.95])
        _add_arrow(sc, p_uav_b, tip_hat, 0.012, [0.88, 0.16, 0.14, 0.95])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    # 拼装左右双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.05), dpi=300)
    fig.subplots_adjust(wspace=0.05)

    # 左图 (a)
    ax1.imshow(img_a)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax1.set_title("(a) 工况 C 高噪丢测三维空间滤波与 160 ms 盲飞近景", fontsize=10.8, pad=7)

    # 找到左半区最偏离路径的橙色散点用于标注“原始含噪观测”，以及盲飞段中点用于标注
    blind_mid = p_hat[3880]
    uav_pos_a = p_true[k_shot_a]
    raw_proj_all = _project_world_to_pixel(np.array([p for _, p in raw_pts_win]), cam_a, w_px, h_px, fovy)
    # 选取左侧区域 (u in [150, 520]) 中偏离真值最大的孤立橙色球，指向更直观
    best_raw_idx = max(
        range(len(raw_pts_win)),
        key=lambda i: (1.0 if 150 <= raw_proj_all[i][0] <= 520 else 0.0) * float(np.linalg.norm(raw_pts_win[i][1] - p_true[raw_pts_win[i][0]])),
    )
    farthest_raw = raw_pts_win[best_raw_idx][1]
    proj_a = _project_world_to_pixel(np.vstack([blind_mid, farthest_raw, uav_pos_a]), cam_a, w_px, h_px, fovy)
    (u_bl, v_bl), (u_rw, v_rw), (u_ua, v_ua) = proj_a

    ax1.annotate(
        "连续 3 次丢测盲飞段\n（77.52~77.68 s, 无观测平滑预测）",
        xy=(u_bl, v_bl - 4),
        xytext=(min(w_px - 230, max(230, u_bl + 145)), max(105, v_bl - 165)),
        fontsize=8.3,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=5),
    )
    ax1.annotate(
        "原始 25 Hz 含噪观测 $\\mathbf{y}_k$\n（$\\sigma_y = 0.09\\,\\mathrm{m}$，3D RMSE 15.6 cm）",
        xy=(u_rw, v_rw + 6),
        xytext=(max(255, min(w_px - 255, u_rw + 135)), min(h_px - 115, max(120, v_rw + 145))),
        fontsize=8.3,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=5),
    )
    ax1.text(
        w_px * 0.5,
        h_px - 24,
        "橙球：原始含噪观测  |  青绿线：9D DOB-KF 滤波  |  蓝细线：真值  |  红粗段：160 ms 盲飞",
        fontsize=7.6,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图 (b)
    ax2.imshow(img_b)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    t_b = float(times[k_shot_b])
    d_true_norm = float(np.linalg.norm(d_true_b))
    d_hat_norm = float(np.linalg.norm(d_hat_b))
    raw_err_cm = float(np.linalg.norm(y_raw_b - p_uav_b) * 100.0)
    est_err_cm = float(np.linalg.norm(p_hat_b - p_uav_b) * 100.0)
    ax2.set_title(f"(b) 9D DOB-KF 机体 3D 风扰矢量与 $\\pm 3\\sigma$ 置信球（$t={t_b:.2f}$ s）", fontsize=10.8, pad=7)

    arrow_vis = p_uav_b + 0.46 * vec_scale * d_hat_b
    proj_b = _project_world_to_pixel(np.vstack([arrow_vis, y_raw_b, p_hat_b]), cam_b, w_px, h_px, fovy)
    (u_av, v_av), (u_yr, v_yr), (u_ph, v_ph) = proj_b

    ax2.annotate(
        f"三维外部风扰矢量对比\n蓝箭：真实 $|\\mathbf{{d}}|={d_true_norm:.2f}\\,\\mathrm{{m/s^2}}$\n红箭：DOB 估计 $|\\hat{{\\mathbf{{d}}}}|={d_hat_norm:.2f}\\,\\mathrm{{m/s^2}}$",
        xy=(u_av + 12, v_av + 4),
        xytext=(925, 340),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#222222", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        f"单帧含噪观测 $\\mathbf{{y}}_k$\n（实测偏离 {raw_err_cm:.1f} cm）",
        xy=(u_yr - 4, v_yr + 6),
        xytext=(215, 445),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        f"半透明球：$\\pm 3\\sigma$ 置信包络\n（半径 {r_3sig*100:.1f} cm，滤波误差 {est_err_cm:.1f} cm）",
        xy=(u_ph - 10, v_ph + 26),
        xytext=(485, 625),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1f77b4", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5,
        h_px - 24,
        "蓝箭：真实风扰（赛后对照）  |  红箭：9D DOB-KF 实时估计  |  浅蓝球：滤波 ±3σ 置信包络",
        fontsize=7.6,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch2_fig0b_kf_3d_scene.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第二章 3D 实景图] 已生成: {out_png} (t_b={t_b:.2f}s, |d|={d_true_norm:.2f}, |d_hat|={d_hat_norm:.2f})")


def render_ch3_planning_3d_scene():
    """图 3-4：G8->G9 反向双环外扩掉头与跨越 G11 顶框避让实景。"""
    nom_gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    traj_base = plan_baseline_quintic(nom_gates)
    traj_opt = plan_min_snap(
        nom_gates,
        max_offset=0.30,
        ext_dist=2.4,
        acc_xy_lim=6.0,
        acc_z_up_lim=5.6,
        acc_z_dn_lim=4.2,
        jerk_lim=24.0,
        tau_lead_budget=0.14,
        eff_xy_lim=6.6,
        eff_z_up_lim=6.4,
        eff_z_dn_lim=4.6,
        use_coord_opt=True,
        name="MinJerk_ApexCut_Opt",
    )
    tb, Pb, _, _, _ = traj_base.sample_dense(0.02)
    to, Po, _, _, _ = traj_opt.sample_dense(0.02)
    mb = tb <= traj_base.finish_gate_time + 1e-9
    mo = to <= traj_opt.finish_gate_time + 1e-9
    Pb_r, Po_r = Pb[mb], Po[mo]

    # 也加载实际飞行的姿态用于放置四旋翼在 G8->G9 折返中段与 G4 切弯处，姿态自然逼真
    practice_root = ROOT / "practice"
    summary = json.loads((practice_root / "summary.json").read_text("utf-8-sig"))
    fl = Flight(practice_root, summary["runs"][0])

    w_px, h_px = 1200, 820
    m = mj.MjModel.from_xml_string(model_xml(nom_gates))
    m.vis.global_.offwidth = w_px
    m.vis.global_.offheight = h_px
    m.vis.quality.offsamples = 4
    m.vis.quality.numslices = 24
    m.vis.quality.numstacks = 12
    fovy = float(m.vis.global_.fovy)
    data = mj.MjData(m)
    renderer = mj.Renderer(m, height=h_px, width=w_px, max_geom=4500)

    try:
        # 左图 (a)：G8->G9 反向双环外扩掉头
        # 将四旋翼放在 G8->G9 外扩折返顶点附近（参考规划航迹上对应时刻）
        t_g8 = traj_opt.cum_times[traj_opt.gate_wp_indices[7]]
        t_g9 = traj_opt.cum_times[traj_opt.gate_wp_indices[8]]
        p_turn_wp = traj_opt.waypoints[traj_opt.gate_wp_indices[7] + 1].copy()
        p_uav_a, v_uav_a, a_uav_a, _ = traj_opt.sample(0.5 * (t_g8 + t_g9))
        # 由期望推力方向构造合理四旋翼姿态四元数
        f_des = a_uav_a + np.array([0.0, 0.0, 9.81])
        z_b = f_des / np.linalg.norm(f_des)
        x_c = np.array([0.0, -1.0, 0.0])
        y_b = np.cross(z_b, x_c); y_b /= np.linalg.norm(y_b)
        x_b = np.cross(y_b, z_b)
        R_a = np.column_stack([x_b, y_b, z_b])
        q_a = np.zeros(4)
        mj.mju_mat2Quat(q_a, R_a.ravel())
        data.qpos[:3] = p_uav_a
        data.qpos[3:7] = q_a
        mj.mj_forward(m, data)

        g8_c = nom_gates[7, :3]
        g9_c = nom_gates[8, :3]
        cam_a = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_a)
        cam_a.type = mj.mjtCamera.mjCAMERA_FREE
        cam_a.lookat[:] = np.array([11.3, 9.0, 3.05])
        cam_a.distance = 8.9
        cam_a.elevation = -14.0
        cam_a.azimuth = 104.0

        renderer.update_scene(data, camera=cam_a)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 截取 G7->G10 区间的两条规划曲线进行 3D 对比
        t7_b, t10_b = traj_base.cum_times[traj_base.gate_wp_indices[6]], traj_base.cum_times[traj_base.gate_wp_indices[9]]
        t7_o, t10_o = traj_opt.cum_times[traj_opt.gate_wp_indices[6]], traj_opt.cum_times[traj_opt.gate_wp_indices[9]]
        mb_u = (tb >= t7_b) & (tb <= t10_b)
        mo_u = (to >= t7_o) & (to <= t10_o)
        _add_polyline(sc, Pb[mb_u][::2], [0.42, 0.44, 0.48, 0.85], 0.022, skip_alt=True)
        _add_polyline(sc, Po[mo_u][::2], [0.04, 0.60, 0.50, 0.98], 0.032)
        # 标记外扩过渡点与切弯过门点（红球）
        _add_sphere(sc, p_turn_wp, 0.085, [0.88, 0.16, 0.14, 0.95])
        p_g8_cut = traj_opt.waypoints[traj_opt.gate_wp_indices[7]]
        p_g9_cut = traj_opt.waypoints[traj_opt.gate_wp_indices[8]]
        _add_sphere(sc, p_g8_cut, 0.065, [0.95, 0.45, 0.05, 0.95])
        _add_sphere(sc, p_g9_cut, 0.065, [0.95, 0.45, 0.05, 0.95])
        img_a = renderer.render().copy()

        # 右图 (b)：G3-G5 切弯与 G5->G6 绕过 G11 顶框
        # 将四旋翼放在 G5->G6 跨越 G11 上方的安全避让弧顶
        t_g5 = traj_opt.cum_times[traj_opt.gate_wp_indices[4]]
        t_g6 = traj_opt.cum_times[traj_opt.gate_wp_indices[5]]
        p_uav_b, _, a_uav_b, _ = traj_opt.sample(0.45 * t_g5 + 0.55 * t_g6)
        f_des_b = a_uav_b + np.array([0.0, 0.0, 9.81])
        z_b2 = f_des_b / np.linalg.norm(f_des_b)
        x_c2 = np.array([0.0, 1.0, 0.0])
        y_b2 = np.cross(z_b2, x_c2); y_b2 /= np.linalg.norm(y_b2)
        x_b2 = np.cross(y_b2, z_b2)
        R_b = np.column_stack([x_b2, y_b2, z_b2])
        q_b = np.zeros(4)
        mj.mju_mat2Quat(q_b, R_b.ravel())
        data.qpos[:3] = p_uav_b
        data.qpos[3:7] = q_b
        mj.mj_forward(m, data)

        g11_c = nom_gates[10, :3]
        g5_c = nom_gates[4, :3]
        g4_c = nom_gates[3, :3]
        g6_c = nom_gates[5, :3]
        cam_b = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_b)
        cam_b.type = mj.mjtCamera.mjCAMERA_FREE
        cam_b.lookat[:] = np.array([23.0, 3.0, 2.55])
        cam_b.distance = 12.2
        cam_b.elevation = -23.0
        cam_b.azimuth = 148.0

        renderer.update_scene(data, camera=cam_b)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 截取 G2->G7 轨迹（展示 G3-G5 切弯与 G5->G6 跨越 G11 顶框）
        t2_b, t7_b2 = traj_base.cum_times[traj_base.gate_wp_indices[1]], traj_base.cum_times[traj_base.gate_wp_indices[6]]
        t2_o, t7_o2 = traj_opt.cum_times[traj_opt.gate_wp_indices[1]], traj_opt.cum_times[traj_opt.gate_wp_indices[6]]
        mb_s = (tb >= t2_b) & (tb <= t7_b2)
        mo_s = (to >= t2_o) & (to <= t7_o2)
        _add_polyline(sc, Pb[mb_s][::2], [0.42, 0.44, 0.48, 0.88], 0.028, skip_alt=True)
        _add_polyline(sc, Po[mo_s][::2], [0.04, 0.60, 0.50, 0.98], 0.036)
        # 标出基准轨迹最贴近 G11 顶框的擦框险点（红球）
        g11_n = np.array([1.0, 0.0, 0.0])
        pts_b_s = Pb[mb_s]
        rel11 = pts_b_s - g11_c[None, :]
        d_par11 = rel11 @ g11_n
        d_perp11 = np.linalg.norm(rel11 - d_par11[:, None] * g11_n[None, :], axis=1)
        clr11 = np.sqrt(d_par11**2 + (d_perp11 - 0.94) ** 2) - 0.23
        pt_graze = pts_b_s[int(np.argmin(clr11))]
        _add_sphere(sc, pt_graze, 0.095, [0.88, 0.16, 0.14, 0.96])
        # 标出 G3/G4/G5 的安全走廊切弯过门点（橙球）
        for gi in (2, 3, 4):
            _add_sphere(sc, traj_opt.waypoints[traj_opt.gate_wp_indices[gi]], 0.075, [0.95, 0.45, 0.05, 0.95])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    # 拼装左右双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.05), dpi=300)
    fig.subplots_adjust(wspace=0.05)

    # 左图 (a)
    ax1.imshow(img_a)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax1.set_title("(a) G8→G9 上下叠置反向双环 3D 外扩掉头与切弯规划", fontsize=10.7, pad=7)

    proj_a = _project_world_to_pixel(np.vstack([g8_c + [0, 0, 0.9], g9_c + [0, 0, -0.9], p_turn_wp, p_g8_cut]), cam_a, w_px, h_px, fovy)
    (u8, v8), (u9, v9), (ut, vt), (uc8, vc8) = proj_a

    ax1.annotate(
        "上环 G8（z=4.8 m，法向 -x）\n内侧竖直切弯 0.30 m 压缩落差",
        xy=(uc8, vc8),
        xytext=(290, 125),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "下环 G9（z=1.5 m，法向 +x）",
        xy=(u9, v9 - 25),
        xytext=(310, 660),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1f77b4", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "自动插入外扩过渡点\n（$d_{\\mathrm{ext}} = 2.4\\,\\mathrm{m}$，平滑 180° 折返）",
        xy=(ut, vt),
        xytext=(925, 360),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax1.text(
        w_px * 0.5,
        h_px - 22,
        "青绿实线：Min-Jerk 切弯优化（15.23 s）  |  灰虚线：基准五次过圆心（25.00 s）",
        fontsize=7.6,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图 (b)
    ax2.imshow(img_b)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax2.set_title("(b) G3–G5 连续 S 弯切弯与 G5→G6 跨越 G11 顶框 3D 避让", fontsize=10.7, pad=7)

    p_g4_cut = traj_opt.waypoints[traj_opt.gate_wp_indices[3]]
    p_g5_cut = traj_opt.waypoints[traj_opt.gate_wp_indices[4]]
    proj_b = _project_world_to_pixel(np.vstack([pt_graze, p_uav_b, p_g4_cut, p_g5_cut, g6_c]), cam_b, w_px, h_px, fovy)
    (ugz, vgz), (uub, vub), (ug4, vg4), (ug5, vg5), (ug6, vg6) = proj_b

    ax2.annotate(
        "基准规划贴擦非相邻门 G11 顶框\n（最小 3D 净空 -0.2 cm，存在撞框风险）",
        xy=(ugz, vgz),
        xytext=(885, 625),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "Min-Jerk 实心圆盘 3D 避让弧\n（全赛道最小 3D 净空 +38.4 cm）",
        xy=(uub, vub - 10),
        xytext=(320, 125),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "G4/G5 安全走廊切弯过门点\n（径向偏移 ≤ 0.30 m，裕量 ≥ 0.41 m）",
        xy=(ug4, vg4),
        xytext=(315, 625),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5,
        h_px - 22,
        "红球：基准擦框险点  |  橙球：切弯过门点  |  青绿实线：安全避框优化轨迹  |  灰虚线：基准轨迹",
        fontsize=7.5,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch3_fig0b_planning_3d_scene.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第三章 3D 实景图] 已生成: {out_png}")


def render_ch3_gate_geometry_3d():
    """图 3-1：赛门局部正交标架与 G8->G9 直连失效对照。"""
    nom_gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    normals, tangents, ups = axes(nom_gates)
    traj_base = plan_baseline_quintic(nom_gates)
    tb, Pb, _, _, _ = traj_base.sample_dense(0.02)

    w_px, h_px = 1200, 820
    m = mj.MjModel.from_xml_string(model_xml(nom_gates))
    m.vis.global_.offwidth = w_px
    m.vis.global_.offheight = h_px
    m.vis.quality.offsamples = 4
    m.vis.quality.numslices = 24
    m.vis.quality.numstacks = 12
    fovy = float(m.vis.global_.fovy)
    data = mj.MjData(m)
    renderer = mj.Renderer(m, height=h_px, width=w_px, max_geom=4500)

    try:
        # 左图 (a)：赛门 G3 局部标架与 0.71 m 净空走廊
        gi = 2  # G3 (14, 2.5, 2.8) 视野开阔
        c_g = nom_gates[gi, :3]
        n_g, t_g, u_g = normals[gi], tangents[gi], ups[gi]
        # 在安全净空内放置一架处于偏移过门点 p* = c + 0.24*t - 0.16*u 的四旋翼，直观对比 0.19 m 与 0.71 m
        alpha_ex, beta_ex = -0.26, -0.18
        p_pass = c_g + alpha_ex * t_g + beta_ex * u_g
        data.qpos[:3] = p_pass
        data.qpos[3:7] = np.array([0.985, 0.08, 0.15, 0.0])
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        mj.mj_forward(m, data)

        cam_a = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_a)
        cam_a.type = mj.mjtCamera.mjCAMERA_FREE
        cam_a.lookat[:] = c_g + 0.18 * n_g + np.array([0.0, 0.0, 0.02])
        cam_a.distance = 2.95
        cam_a.elevation = -14.0
        cam_a.azimuth = float(nom_gates[gi, 3]) + 132.0

        renderer.update_scene(data, camera=cam_a)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 1) 绘制门平面内 r = 0.71 m 绿色有效净空边界环（48 段光滑胶囊）
        ang = np.linspace(0.0, 2.0 * np.pi, 49)
        clr_ring = c_g[None, :] + 0.71 * (np.cos(ang)[:, None] * t_g[None, :] + np.sin(ang)[:, None] * u_g[None, :])
        _add_polyline(sc, clr_ring, [0.10, 0.68, 0.28, 0.95], 0.015)
        # 2) 门心黑球 & 偏移连线 (c_i -> p_i*)
        _add_sphere(sc, c_g, 0.032, [0.12, 0.12, 0.12, 1.0])
        _add_polyline(sc, np.vstack([c_g, p_pass]), [0.92, 0.45, 0.05, 0.95], 0.012)
        # 3) 局部正交三基矢 3D 箭头：红 n_i (法向)、绿 t_i (水平切向)、蓝 u_i (面内上向)
        L_ax = 0.85
        _add_arrow(sc, c_g, c_g + L_ax * n_g, 0.020, [0.88, 0.15, 0.15, 0.98])
        _add_arrow(sc, c_g, c_g + L_ax * t_g, 0.018, [0.10, 0.62, 0.22, 0.98])
        _add_arrow(sc, c_g, c_g + L_ax * u_g, 0.018, [0.10, 0.35, 0.85, 0.98])
        img_a = renderer.render().copy()

        # 右图 (b)：G8->G9 直连失效与基准五次外扩对比
        g8_c, g9_c = nom_gates[7, :3], nom_gates[8, :3]
        n8, n9 = normals[7], normals[8]
        p_turn_base = traj_base.waypoints[traj_base.gate_wp_indices[7] + 1].copy()
        # 将四旋翼放在基准轨迹穿过外扩点之后向 G9 入口俯冲的位置
        t8_b = traj_base.cum_times[traj_base.gate_wp_indices[7]]
        t9_b = traj_base.cum_times[traj_base.gate_wp_indices[8]]
        p_uav_b, v_uav_b, a_uav_b, _ = traj_base.sample(0.62 * t8_b + 0.38 * t9_b)
        data.qpos[:3] = p_uav_b
        data.qpos[3:7] = np.array([0.96, 0.0, 0.28, 0.0])
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        mj.mj_forward(m, data)

        cam_b = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_b)
        cam_b.type = mj.mjtCamera.mjCAMERA_FREE
        cam_b.lookat[:] = np.array([11.2, 9.0, 3.15])
        cam_b.distance = 8.4
        cam_b.elevation = -11.0
        cam_b.azimuth = 102.0

        renderer.update_scene(data, camera=cam_b)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        # 1) 错误直连线（G8 门心直连 G9 门心，亮红粗虚线）及两处穿切门框碰撞点（亮红大球）
        direct_pts = np.linspace(g8_c, g9_c, 22)
        _add_polyline(sc, direct_pts, [0.90, 0.12, 0.12, 0.96], 0.032, skip_alt=True)
        hit_g8_bot = g8_c + np.array([0.0, 0.0, -0.90])
        hit_g9_top = g9_c + np.array([0.0, 0.0, +0.90])
        _add_sphere(sc, hit_g8_bot, 0.11, [0.92, 0.10, 0.10, 0.98])
        _add_sphere(sc, hit_g9_top, 0.11, [0.92, 0.10, 0.10, 0.98])
        # 2) G8 与 G9 正向法向箭头 n8 (-x) 与 n9 (+x)
        _add_arrow(sc, g8_c, g8_c + 1.45 * n8, 0.032, [0.92, 0.42, 0.05, 0.98])
        _add_arrow(sc, g9_c, g9_c + 1.45 * n9, 0.032, [0.10, 0.38, 0.85, 0.98])
        # 3) 任务书基准五次多项式外扩绕行轨迹（青蓝色实线）与外扩点蓝球
        t7_b = traj_base.cum_times[traj_base.gate_wp_indices[6]]
        t10_b = traj_base.cum_times[traj_base.gate_wp_indices[9]]
        mb_seg = (tb >= 0.45 * t7_b + 0.55 * t8_b) & (tb <= 0.65 * t9_b + 0.35 * t10_b)
        _add_polyline(sc, Pb[mb_seg][::2], [0.05, 0.50, 0.72, 0.98], 0.034)
        _add_sphere(sc, p_turn_base, 0.095, [0.05, 0.42, 0.78, 0.98])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    # 拼装左右双图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.05), dpi=300)
    fig.subplots_adjust(wspace=0.05)

    # 左图 (a)
    ax1.imshow(img_a)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax1.set_title("(a) 赛门局部正交标架 $(\\mathbf{n}_i,\\,\\mathbf{t}_i,\\,\\mathbf{u}_i)$ 与 0.71 m 有效净空走廊", fontsize=10.6, pad=7)

    # 精准投影三箭头末端、绿环边界与偏移过门点
    p_n_vis = c_g + 0.52 * L_ax * n_g
    p_t_vis = c_g + 0.52 * L_ax * t_g
    p_u_vis = c_g + 0.52 * L_ax * u_g
    p_clr_edge = c_g + 0.71 * (math.cos(math.radians(38)) * t_g + math.sin(math.radians(38)) * u_g)
    p_rim_edge = c_g + 0.94 * (math.cos(math.radians(145)) * t_g + math.sin(math.radians(145)) * u_g)
    proj_a = _project_world_to_pixel(
        np.vstack([p_n_vis, p_t_vis, p_u_vis, p_clr_edge, p_rim_edge, p_pass]), cam_a, w_px, h_px, fovy
    )
    (un, vn), (ut, vt), (uu, vu), (uc, vc), (ur, vr), (up, vp) = proj_a

    ax1.annotate(
        "正向法向 $\\mathbf{n}_i$\n（须满足 $\\mathbf{n}_i^{\\mathrm{T}}\\mathbf{v}>0$）",
        xy=(un + 14, vn + 6),
        xytext=(965, 610),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "面内上方向 $\\mathbf{u}_i$（$\\beta_i$ 轴）",
        xy=(uu, vu),
        xytext=(575, 118),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1f77b4", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "水平切向 $\\mathbf{t}_i$（$\\alpha_i$ 轴）",
        xy=(ut, vt),
        xytext=(975, 455),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "有效净空边界环\n（$r_{\\mathrm{clr}} = 0.71\\,\\mathrm{m}$）",
        xy=(uc, vc),
        xytext=(980, 210),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "过门点 $\\mathbf{p}_i^* = \\mathbf{c}_i + \\alpha_i\\mathbf{t}_i + \\beta_i\\mathbf{u}_i$\n（机体半径 0.19 m 居中裕量充足）",
        xy=(up, vp + 24),
        xytext=(330, 670),
        fontsize=8.0,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=6),
    )
    ax1.text(
        w_px * 0.5,
        h_px - 20,
        "蓝外环：圆环实体 (净半径 0.90 m)  |  绿内环：允许质心净空 (0.71 m)  |  红/绿/蓝箭：局部正交标架",
        fontsize=7.3,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图 (b)
    ax2.imshow(img_b)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax2.set_title("(b) G8→G9 反向双环直连撞框机理与基准五次外扩绕行", fontsize=10.6, pad=7)

    p_n8_vis = g8_c + 0.55 * 1.45 * n8
    p_n9_vis = g9_c + 0.55 * 1.45 * n9
    proj_b = _project_world_to_pixel(
        np.vstack([hit_g8_bot, hit_g9_top, p_n8_vis, p_n9_vis, p_turn_base]), cam_b, w_px, h_px, fovy
    )
    (uh8, vh8), (uh9, vh9), (un8, vn8), (un9, vn9), (utb, vtb) = proj_b

    ax2.annotate(
        "G8 正向法向 $\\mathbf{n}_8$（$-x$）",
        xy=(un8, vn8),
        xytext=(240, 125),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#c85a00", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "直连 $\\Delta\\mathbf{p}=[0,0,-3.3]^{\\mathrm{T}}$ m 失效：\n与 $\\mathbf{n}_8,\\mathbf{n}_9$ 正交并直撞上下环框",
        xy=(0.5 * (uh8 + uh9) + 6, 0.5 * (vh8 + vh9)),
        xytext=(920, 390),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "G9 正向法向 $\\mathbf{n}_9$（$+x$）",
        xy=(un9, vn9),
        xytext=(925, 650),
        fontsize=8.2,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1f77b4", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "基准五次外扩过渡点 $\\mathbf{p}_{\\mathrm{turn}}$\n（$d_{\\mathrm{ext}} = 2.6\\,\\mathrm{m}$，环外下降掉头）",
        xy=(utb - 6, vtb),
        xytext=(255, 645),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5,
        h_px - 20,
        "红虚线/红球：门心直连穿切撞框位置  |  蓝实线：任务书基准五次外扩绕行轨迹",
        fontsize=7.4,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch3_fig0a_gate_geometry_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第三章基础理论 3D 图] 已生成: {out_png}")


def render_ch2_baseline_kf_scene():
    """图 2-1：0~80 ms 异步采样节奏与 6D KF 两种驱动轨迹对比。"""
    from matplotlib.patches import FancyBboxPatch

    log_c = load_log(ROOT / "experiments" / "kf1" / "C.npz")
    res_acc = replay_estimator(log_c, KalmanEstimator6D(sigma_a=0.22, sigma_y=0.04, use_acc=True))
    res_cmd = replay_estimator(log_c, KalmanEstimator6D(sigma_a=0.50, sigma_y=0.04, use_acc=False))

    p_true = res_acc["p_true"]
    p_acc = res_acc["p_hat"]
    p_cmd = res_cmd["p_hat"]
    y_arr = res_acc["y"]
    valid_mask = res_acc["valid_mask"]

    # 寻找一段 1.5 s 单向机动窗口，使指令驱动 KF-6D 与真实轨迹分离最清晰（避免往返折返遮挡）
    err_cmd = np.linalg.norm(p_cmd - p_true, axis=1)
    best_center = int(np.argmax(err_cmd[200:2500])) + 200
    k0 = max(10, best_center - 40)
    k1 = min(len(p_true) - 1, best_center + 32)

    w_px, h_px = 1100, 860
    m = mj.MjModel.from_xml_string(model_xml(log_c["gates"]))
    m.vis.global_.offwidth = w_px
    m.vis.global_.offheight = h_px
    m.vis.quality.offsamples = 4
    m.vis.quality.numslices = 24
    m.vis.quality.numstacks = 12
    fovy = float(m.vis.global_.fovy)
    data = mj.MjData(m)
    renderer = mj.Renderer(m, height=h_px, width=w_px, max_geom=4000)

    try:
        data.qpos[:7] = log_c["qpos"][best_center]
        mj.mj_forward(m, data)

        seg_p = p_true[k0 : k1 + 1]
        center_b = 0.5 * (seg_p.min(0) + seg_p.max(0))
        cam_b = mj.MjvCamera()
        mj.mjv_defaultCamera(cam_b)
        cam_b.type = mj.mjtCamera.mjCAMERA_FREE
        cam_b.lookat[:] = center_b + np.array([0.0, 0.0, 0.03])
        cam_b.distance = 1.95
        cam_b.elevation = -24.0
        cam_b.azimuth = 140.0

        renderer.update_scene(data, camera=cam_b)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0

        _add_polyline(sc, p_true[k0 : k1 + 1], [0.08, 0.22, 0.58, 0.95], 0.011)
        _add_polyline(sc, p_acc[k0 : k1 + 1], [0.04, 0.64, 0.48, 0.98], 0.014)
        _add_polyline(sc, p_cmd[k0 : k1 + 1], [0.88, 0.16, 0.14, 0.96], 0.015)
        _add_sphere(sc, p_cmd[best_center], 0.028, [0.88, 0.16, 0.14, 1.0])
        _add_polyline(sc, np.vstack([p_true[best_center], p_cmd[best_center]]), [0.88, 0.16, 0.14, 0.85], 0.006)
        # 不再叠加橙色观测球，保持三条 3D 轨迹清晰无遮挡
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig = plt.figure(figsize=(12.4, 4.65), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.07)

    # 左图 (a)：0~80 ms 异步多速率采样与滤波更新节奏（工况 B 真实日志）
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-12, 92)
    ax1.set_ylim(0.15, 4.65)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_xticklabels(["0 ms\n($k=0$)", "20 ms\n($k=1$)", "40 ms\n($k=2$)", "60 ms\n($k=3$)", "80 ms\n($k=4$)"], fontsize=8.8)
    ax1.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax1.set_yticklabels(["滤波动作\n(50 Hz)", "位置观测 $\\mathbf{y}_k$\n(25 Hz 含丢测)", "加速度 $\\mathbf{a}_{\\mathrm{meas}}$\n(50 Hz)", "物理引擎\n(250 Hz)"], fontsize=8.8)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.45, color="#888888")
    ax1.set_title("(a) 异步多速率传感与工况 B 实测 0～80 ms 更新节奏", fontsize=10.5, pad=7)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    for y_row in (1.0, 2.0, 3.0, 4.0):
        ax1.axhline(y_row, color="#cccccc", lw=1.0, zorder=1)

    t_phy = np.arange(0, 84, 4)
    ax1.scatter(t_phy, np.full_like(t_phy, 4.0, dtype=float), s=22, color="#4a5568", marker="|", linewidths=1.8, zorder=3)
    ax1.text(40, 4.26, "每外环周期推进 5 个 RK4 物理步（$\\Delta t = 4\\,\\mathrm{ms}$）", ha="center", va="bottom", fontsize=8.1, color="#222222")

    ax1.scatter([0], [3.0], s=58, facecolors="white", edgecolors="#666666", linewidths=1.4, zorder=4)
    ax1.text(0, 3.23, "空", ha="center", va="bottom", fontsize=7.9, color="#555555")
    t_acc = [20, 40, 60, 80]
    ax1.scatter(t_acc, [3.0] * 4, s=60, color="#1f77b4", zorder=4)
    for ta in t_acc:
        ax1.text(ta, 3.23, "$\\mathbf{a}_{\\mathrm{meas}}$", ha="center", va="bottom", fontsize=8.1, color="#1f77b4")

    ax1.scatter([0, 40], [2.0, 2.0], s=72, color="#2ca02c", zorder=4)
    ax1.text(0, 2.24, "$\\mathbf{y}_0$ 有效", ha="center", va="bottom", fontsize=8.0, color="#1b7a34")
    ax1.text(40, 2.24, "$\\mathbf{y}_2$ 有效", ha="center", va="bottom", fontsize=8.0, color="#1b7a34")
    ax1.scatter([20, 60], [2.0, 2.0], s=42, facecolors="white", edgecolors="#999999", linewidths=1.2, zorder=4)
    ax1.text(20, 2.24, "非采样", ha="center", va="bottom", fontsize=7.6, color="#777777")
    ax1.text(60, 2.24, "非采样", ha="center", va="bottom", fontsize=7.6, color="#777777")
    ax1.scatter([80], [2.0], s=85, color="#d62728", marker="x", linewidths=2.2, zorder=5)
    ax1.text(80, 2.24, "随机丢测", ha="center", va="bottom", fontsize=8.0, color="#c41e1e", fontweight="bold")

    actions = [
        (0, "首帧\n初始化", "#e8f5e9", "#2ca02c"),
        (20, "仅预测\n(P扩张)", "#eef4fa", "#1f77b4"),
        (40, "预测+\nJoseph校正", "#e8f5e9", "#2ca02c"),
        (60, "仅预测\n(P扩张)", "#eef4fa", "#1f77b4"),
        (80, "跳过校正\n仅预测", "#fdecea", "#d62728"),
    ]
    for tx_a, lbl, fc, ec in actions:
        box = FancyBboxPatch(
            (tx_a - 8.8, 0.56), 17.6, 0.86,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, lw=1.05, zorder=4,
        )
        ax1.add_patch(box)
        ax1.text(tx_a, 0.99, lbl, ha="center", va="center", fontsize=7.6, color="#111111", zorder=5, linespacing=1.25)

    # 右图 (b)：MuJoCo 3D 标准 6D KF 实测加速度驱动 vs 指令 u 驱动对比
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img_b)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    peak_cmd_cm = float(err_cmd[best_center] * 100.0)
    peak_acc_cm = float(np.linalg.norm(p_acc[best_center] - p_true[best_center]) * 100.0)
    ax2.set_title("(b) 标准 6D KF：实测加速度驱动 vs 指令驱动（MuJoCo 3D）", fontsize=10.5, pad=7)

    proj_b = _project_world_to_pixel(
        np.vstack([p_cmd[best_center], p_acc[best_center], p_true[best_center]]), cam_b, w_px, h_px, fovy
    )
    (ucm, vcm), (uac, vac), (utr, vtr) = proj_b

    ax2.annotate(
        f"指令 $\\mathbf{{u}}_{{k-1}}$ 驱动 6D KF 明显漂移\n（此处偏离 {peak_cmd_cm:.1f} cm，受 225 ms 滞后与风扰影响）",
        xy=(ucm, vcm - 8),
        xytext=(550, 145),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        f"实测加速度 $\\mathbf{{a}}_{{\\mathrm{{meas}}}}$ 驱动 6D KF\n（紧贴真值，此处误差仅 {peak_acc_cm:.1f} cm）",
        xy=(uac, vac + 12),
        xytext=(540, 690),
        fontsize=8.1,
        color="#111111",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5,
        h_px - 20,
        "深蓝线：真实轨迹  |  青绿线：实测加速度驱动 6D KF  |  红线：指令驱动 6D KF",
        fontsize=7.3,
        color="#111111",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch2_fig0a_multirate_and_kf6_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第二章基础部分 3D+时序图] 已生成: {out_png} (peak_cmd={peak_cmd_cm:.1f}cm, peak_acc={peak_acc_cm:.1f}cm)")


def render_ch4_baseline_lqr_3d():
    """图 4-4：基准 LQR 权重整定（A/B1/B2）在弯道与 G9 处的三维对比。"""
    traj_dir = ROOT / "experiments" / "ch4_control" / "trajectories"
    d_a = np.load(traj_dir / "A_LQR_Nom.npz", allow_pickle=True)
    d_b1 = np.load(traj_dir / "B1_HighQp.npz", allow_pickle=True)
    d_b2 = np.load(traj_dir / "B2_HighR.npz", allow_pickle=True)

    gates = d_a["gates"]
    p_a, r_a, q_a = d_a["qpos"][:, :3], d_a["ref"], d_a["qpos"]
    p_b1, q_b1 = d_b1["qpos"][:, :3], d_b1["qpos"]
    p_b2, q_b2 = d_b2["qpos"][:, :3], d_b2["qpos"]

    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：G4->G5 弯道（k=220..308）
        k0, k1 = 215, 308
        k_peak = 278  # t=5.56 s, A_LQR_Nom 误差 1.655 m
        data.qpos[:] = q_a[k_peak]
        mj.mj_forward(model, data)

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = [21.95, -0.35, 2.55]
        cam_a.distance = 8.0
        cam_a.azimuth = 128.0
        cam_a.elevation = -37.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene
        _add_polyline(sc, r_a[k0:k1:2], [0.22, 0.22, 0.22, 0.90], 0.024, skip_alt=True)
        _add_polyline(sc, p_a[k0:k1:2], [0.12, 0.45, 0.85, 0.95], 0.032)
        _add_polyline(sc, p_b1[k0:k1:2], [0.95, 0.50, 0.08, 0.95], 0.030)
        _add_polyline(sc, p_b2[k0:k1:2], [0.86, 0.14, 0.14, 0.95], 0.030)
        # 误差连接线：k=278 时刻 A_LQR_Nom -> 参考位置
        _add_polyline(sc, np.vstack([p_a[k_peak], r_a[k_peak]]), [0.85, 0.10, 0.10, 0.92], 0.018)
        _add_sphere(sc, r_a[k_peak], 0.085, [0.15, 0.15, 0.15, 0.95])
        img_a = renderer.render().copy()

        # 右图 (b)：G9 穿环净空特写
        g9 = gates[8]
        n9, t9, u9 = axes(g9)
        t_pass_b2 = float(d_b2["passes"][8])
        k_g9_b2 = int(np.argmin(np.abs(d_b2["time"] - t_pass_b2)))
        data.qpos[:] = q_b2[k_g9_b2]
        mj.mj_forward(model, data)

        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = g9[:3] + np.array([0.05, 0.0, 0.05])
        cam_b.distance = 3.55
        cam_b.azimuth = 152.0
        cam_b.elevation = -12.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene

        # 在 G9 平面绘制 0.71 m 有效净空边界虚线圆
        ang = np.linspace(0.0, 2.0 * np.pi, 73)
        clr_ring = np.array([g9[:3] + 0.71 * (np.cos(a) * t9 + np.sin(a) * u9) for a in ang])
        _add_polyline(sc, clr_ring, [0.12, 0.68, 0.30, 0.92], 0.014, skip_alt=True)
        # 绘制三条过门轨迹段（G9 前后 0.6 s）
        for arr_p, arr_t, pass_t, rgba in [
            (p_a, d_a["time"], float(d_a["passes"][8]), [0.12, 0.45, 0.85, 0.95]),
            (p_b1, d_b1["time"], float(d_b1["passes"][8]), [0.95, 0.50, 0.08, 0.95]),
            (p_b2, d_b2["time"], float(d_b2["passes"][8]), [0.86, 0.14, 0.14, 0.96]),
        ]:
            idx = np.where((arr_t >= pass_t - 0.55) & (arr_t <= pass_t + 0.45))[0]
            _add_polyline(sc, arr_p[idx], rgba, 0.022)
        # 标注各自实际过门点 pass_xyz[8] 及 B2 距门心的径向偏移线
        pa9, pb1_9, pb2_9 = d_a["pass_xyz"][8], d_b1["pass_xyz"][8], d_b2["pass_xyz"][8]
        _add_sphere(sc, g9[:3], 0.045, [0.15, 0.15, 0.15, 0.95])
        _add_sphere(sc, pa9, 0.052, [0.12, 0.45, 0.85, 0.98])
        _add_sphere(sc, pb1_9, 0.052, [0.95, 0.50, 0.08, 0.98])
        _add_sphere(sc, pb2_9, 0.060, [0.88, 0.10, 0.10, 0.98])
        _add_polyline(sc, np.vstack([g9[:3], pb2_9]), [0.88, 0.10, 0.10, 0.92], 0.012)
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) G4→G5 弯道：三种 LQR 权重整定受内环滞后的跟踪偏差"),
        (ax2, img_b, "(b) G9 反向双环特写：方案 B2 偏心 56.6 cm（仅余 14.4 cm 净空）"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.3, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    # 左图标注
    pts_a = _project_world_to_pixel(
        np.vstack([gates[3, :3], gates[4, :3], p_a[k_peak], r_a[k_peak], p_b1[262]]), cam_a, w_px, h_px, fovy
    )
    (ug4, vg4), (ug5, vg5), (upa, vpa), (ura, vra), (upb1, vpb1) = pts_a
    ax1.text(ug4 - 22, vg4 - 72, "G4", fontsize=9.0, fontweight="bold", color="#111111",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax1.text(ug5 + 15, vg5 - 78, "G5", fontsize=9.0, fontweight="bold", color="#111111",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))

    ax1.annotate(
        "方案 A（基准 LQR）与 B2（5×R）\n弯道显著滞后（峰值 1.655 m）",
        xy=(upa, vpa + 8),
        xytext=(310, 595),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1f5aa6", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "方案 B1（5×Qp）：滞后缩至 1.01 m\n但限幅率升至 38.1% 仍偏离参考",
        xy=(upb1, vpb1 - 6),
        xytext=(320, 125),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cc6600", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#cc6600", lw=1.0, shrinkB=6),
    )
    ax1.annotate(
        "同时刻规划参考点\n(t = 5.56 s)",
        xy=(ura, vra),
        xytext=(790, 135),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#333333", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0, shrinkB=5),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "灰虚线：参考轨迹  |  蓝线：A 基准  |  橙线：B1(5×Qp)  |  红线：B2(5×R)",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图标注
    pts_b = _project_world_to_pixel(
        np.vstack([g9[:3], pa9, pb1_9, pb2_9, g9[:3] + 0.71 * u9]), cam_b, w_px, h_px, fovy
    )
    (uc9, vc9), (ua9, va9), (ub19, vb19), (ub29, vb29), (uclr, vclr) = pts_b
    ax2.annotate(
        "方案 B2（5×R）过门点\n偏心 56.6 cm，仅余 14.4 cm 净空！",
        xy=(ub29, vb29),
        xytext=(245, 130),
        fontsize=8.1, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.93, lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.05, shrinkB=7),
    )
    ax2.annotate(
        "方案 A（39.3 cm）与 B1（31.7 cm）\n过门仍明显偏移门心",
        xy=((ua9 + ub19) * 0.5, (va9 + vb19) * 0.5),
        xytext=(755, 585),
        fontsize=7.9, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1f5aa6", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "0.71 m 有效净空边界\n(r = 0.90 m 扣除机体 0.19 m)",
        xy=(uclr, vclr),
        xytext=(720, 110),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "绿虚圆：G9 有效净空边界  |  黑点：G9 门心  |  蓝/橙/红球：A/B1/B2 实际过门点",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch4_fig0a_lqr_tuning_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第四章基础 LQR 3D 场景图] 已生成: {out_png}")


def render_ch4_ff_dob_3d():
    """图 4-5：逆动力学前馈弯道贴合效果与 0.60 N 强风 DOB 对消三维对比。"""
    traj_dir = ROOT / "experiments" / "ch4_control" / "trajectories"
    d_a = np.load(traj_dir / "A_LQR_Nom.npz", allow_pickle=True)
    d_d = np.load(traj_dir / "D_Opt_LQR.npz", allow_pickle=True)
    d_nd = np.load(traj_dir / "C_no_dob.npz", allow_pickle=True)
    d_wd = np.load(traj_dir / "C_with_dob.npz", allow_pickle=True)

    gates = d_d["gates"]
    p_a, r_d, p_d, q_d = d_a["qpos"][:, :3], d_d["ref"], d_d["qpos"][:, :3], d_d["qpos"]
    p_nd, p_wd, q_wd, r_wd = d_nd["qpos"][:, :3], d_wd["qpos"][:, :3], d_wd["qpos"], d_wd["ref"]

    # 重建 0.60 N 真实风扰与在线 DOB 估计风扰（seed=754）
    tr = np.load(ROOT / "config" / "practice.npz")
    seed = int(tr["seeds"][0])
    w_true_all = reconstruct_wind_true(seed, 0.60, d_wd["time"])
    # 在线回放 9D DOB-KF 获取精确 d_hat
    est = AugmentedDOBEstimator9D()
    d_hat_all = np.zeros((len(d_wd["time"]), 3))
    for k in range(len(d_wd["time"])):
        y_k = d_wd["y"][k]
        y_in = y_k if np.isfinite(y_k).all() else None
        acc_k = d_wd["acc"][k]
        acc_in = acc_k if (k > 0 and np.isfinite(acc_k).all()) else None
        u_prev = d_wd["control"][k - 1] if k > 0 else np.zeros(3)
        out = est.update(y_in, acc_in, u_prev)
        d_hat_all[k] = out[2]

    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：G4->G5 弯道滞后对比
        k0, k1, k_snap = 215, 308, 278
        data.qpos[:] = q_d[k_snap]
        mj.mj_forward(model, data)

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = [21.95, -0.35, 2.55]
        cam_a.distance = 8.0
        cam_a.azimuth = 128.0
        cam_a.elevation = -37.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene
        _add_polyline(sc, r_d[k0:k1:2], [0.22, 0.22, 0.22, 0.88], 0.022, skip_alt=True)
        _add_polyline(sc, p_a[k0:k1:2], [0.88, 0.16, 0.14, 0.90], 0.028, skip_alt=True)
        _add_polyline(sc, p_d[k0:k1:2], [0.00, 0.52, 0.56, 0.98], 0.034)
        # 绘制 A_LQR_Nom 与 D_Opt_LQR 在同一时刻 t=5.56 s 的空间位置对照
        _add_sphere(sc, p_a[k_snap], 0.09, [0.88, 0.16, 0.14, 0.96])
        _add_polyline(sc, np.vstack([p_a[k_snap], p_d[k_snap]]), [0.88, 0.16, 0.14, 0.88], 0.016)
        img_a = renderer.render().copy()

        # 右图 (b)：0.60 N 强风 G6 门前 DOB 对消特写
        k_w0, k_w1, k_ws = 316, 372, 347  # t = 6.32..7.44 s, peak at 6.94 s
        data.qpos[:] = q_wd[k_ws]
        mj.mj_forward(model, data)

        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = [25.05, 7.25, 3.72]
        cam_b.distance = 4.35
        cam_b.azimuth = 212.0
        cam_b.elevation = -16.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene

        _add_polyline(sc, r_wd[k_w0:k_w1], [0.22, 0.22, 0.22, 0.88], 0.016, skip_alt=True)
        _add_polyline(sc, p_nd[k_w0:k_w1], [0.88, 0.16, 0.14, 0.95], 0.024)
        _add_polyline(sc, p_wd[k_w0:k_w1], [0.00, 0.52, 0.56, 0.98], 0.026)
        _add_sphere(sc, p_nd[k_ws], 0.055, [0.88, 0.16, 0.14, 0.96])
        _add_polyline(sc, np.vstack([r_wd[k_ws], p_nd[k_ws]]), [0.88, 0.16, 0.14, 0.85], 0.010)

        # 在机体上叠加 3D 蓝色真实风扰矢量 d_true 与绿色 DOB 反推对消矢量 u_dob
        p_uav = p_wd[k_ws]
        w_vec = w_true_all[k_ws]
        u_dob_vec = -0.85 * np.clip(d_hat_all[k_ws], -1.2, 1.2)
        arrow_scale = 2.0  # 1 m/s^2 -> 2.0 m 视觉长度（mjGEOM_ARROW 视觉尖端约在 0.46 处）
        p_w_end = p_uav + w_vec * arrow_scale
        p_dob_end = p_uav + u_dob_vec * arrow_scale
        _add_arrow(sc, p_uav, p_w_end, 0.026, [0.10, 0.42, 0.92, 0.96])
        _add_arrow(sc, p_uav, p_dob_end, 0.026, [0.10, 0.72, 0.26, 0.96])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) G4→G5 弯道：逆动力学前馈将瞬时滞后由 1.655 m 压至 5.0 cm"),
        (ax2, img_b, "(b) 0.60 N 强风 G6 进门特写：9D DOB 矢量对消压制吹偏"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.3, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    # 左图标注
    pts_a = _project_world_to_pixel(
        np.vstack([gates[3, :3], gates[4, :3], p_a[k_snap], p_d[k_snap]]), cam_a, w_px, h_px, fovy
    )
    (ug4, vg4), (ug5, vg5), (upa, vpa), (upd, vpd) = pts_a
    ax1.text(ug4 - 22, vg4 - 72, "G4", fontsize=9.0, fontweight="bold", color="#111111",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax1.text(ug5 + 15, vg5 - 78, "G5", fontsize=9.0, fontweight="bold", color="#111111",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))

    ax1.annotate(
        "基准 LQR（无逆前馈）\nt=5.56 s 滞后 1.655 m\n（全赛 RMSE 57.7 cm）",
        xy=(upa, vpa + 8),
        xytext=(300, 590),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=7),
    )
    ax1.annotate(
        "方案 D（逆动力学前馈 + DOB）\n同时刻紧贴参考（误差仅 5.0 cm）\n（全赛 RMSE 6.3 cm，降幅 89.1%）",
        xy=(upd, vpd - 10),
        xytext=(435, 145),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=7),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "灰虚线：参考轨迹  |  红虚线：A 基准 LQR  |  青绿实线：D 逆前馈+DOB 复合控制",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    # 右图标注（mjGEOM_ARROW 视觉尖端约位于 0.46 处）
    p_w_tip = p_uav + 0.46 * (p_w_end - p_uav)
    p_dob_tip = p_uav + 0.46 * (p_dob_end - p_uav)
    pts_b = _project_world_to_pixel(
        np.vstack([gates[5, :3], p_nd[k_ws], p_w_tip, p_dob_tip]), cam_b, w_px, h_px, fovy
    )
    (ug6, vg6), (und, vnd), (uwt, vwt), (udt, vdt) = pts_b
    ax2.text(ug6 + 15, vg6 - 110, "G6", fontsize=9.0, fontweight="bold", color="#111111",
             ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))

    ax2.annotate(
        "关闭 DOB（仅逆前馈）\n强风吹偏 29.2 cm 逼近上框",
        xy=(und, vnd - 4),
        xytext=(300, 115),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.0, shrinkB=6),
    )
    w_norm = float(np.linalg.norm(w_vec))
    u_norm = float(np.linalg.norm(u_dob_vec))
    ax2.annotate(
        f"外部风扰 $\\mathbf{{d}}_{{\\mathrm{{true}}}}$\n（$|\\mathbf{{d}}|={w_norm:.2f}\\,\\mathrm{{m/s^2}}$）",
        xy=(uwt, vwt),
        xytext=(795, 135),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1a5fb4", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1a5fb4", lw=1.0, shrinkB=5),
    )
    ax2.annotate(
        f"DOB 反推对消 $\\mathbf{{u}}_{{\\mathrm{{dob}}}}$\n（$|\\mathbf{{u}}_{{\\mathrm{{dob}}}}|={u_norm:.2f}\\,\\mathrm{{m/s^2}}$，RMSE 降 44.1%）",
        xy=(udt, vdt),
        xytext=(355, 595),
        fontsize=7.9, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#1b7a34", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1b7a34", lw=1.0, shrinkB=5),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "灰虚线：参考  |  红线：关闭 DOB  |  青绿线：开启 DOB  |  蓝/绿箭头：真实风扰 / DOB 补偿",
        fontsize=7.2, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch4_fig0b_ff_dob_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第四章自主优化 3D 场景图] 已生成: {out_png} (|w|={w_norm:.2f}, |u_dob|={u_norm:.2f})")


def render_ch5_official_race_3d():
    """图 5-1：正式标准赛 T1 全程三维实飞全景与 G8->G9 反向双环特写。"""
    dt = np.load(ROOT / "results" / "trajectories" / "T1.npz", allow_pickle=True)
    gates = dt["gates"]
    p_t1, r_t1, q_t1, t_t1 = dt["qpos"][:, :3], dt["ref"], dt["qpos"], dt["time"]
    pass_xyz = dt["pass_xyz"]
    spd = np.linalg.norm(dt["velocity"], axis=1)
    k_maxspd = int(np.argmax(spd))

    model = mj.MjModel.from_xml_string(model_xml(gates))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：T1 全赛场 3D 俯斜全景，机体置于 10.16 m/s 高速冲刺瞬间
        data.qpos[:] = q_t1[k_maxspd]
        mj.mj_forward(model, data)

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = [15.5, 4.2, 2.4]
        cam_a.distance = 29.5
        cam_a.azimuth = 112.0
        cam_a.elevation = -34.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene
        _add_polyline(sc, r_t1[::3], [0.22, 0.22, 0.22, 0.85], 0.032, skip_alt=True)
        _add_polyline(sc, p_t1[::3], [0.00, 0.52, 0.56, 0.98], 0.045)
        for p_pass in pass_xyz:
            _add_sphere(sc, p_pass, 0.11, [0.10, 0.72, 0.26, 0.95])
        img_a = renderer.render().copy()

        # 右图 (b)：T1 正式赛 G8->G9 反向双环特写（k 覆盖 t=10.4..13.2 s）
        k_u0 = int(np.searchsorted(t_t1, 10.4))
        k_u1 = int(np.searchsorted(t_t1, 13.3))
        k_g9 = int(np.argmin(np.abs(t_t1 - float(dt["passes"][8]))))
        data.qpos[:] = q_t1[k_g9]
        mj.mj_forward(model, data)

        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = [10.9, 9.0, 3.15]
        cam_b.distance = 8.4
        cam_b.azimuth = 82.0
        cam_b.elevation = -14.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene
        _add_polyline(sc, r_t1[k_u0:k_u1], [0.22, 0.22, 0.22, 0.85], 0.018, skip_alt=True)
        _add_polyline(sc, p_t1[k_u0:k_u1], [0.00, 0.52, 0.56, 0.98], 0.028)
        # 在 G8 与 G9 平面绘制 0.71 m 有效净空圆与实际过门点
        ang = np.linspace(0.0, 2.0 * np.pi, 65)
        for gi in (7, 8):
            ni, ti, ui = axes(gates[gi])
            ring = np.array([gates[gi, :3] + 0.71 * (np.cos(a) * ti + np.sin(a) * ui) for a in ang])
            _add_polyline(sc, ring, [0.12, 0.68, 0.30, 0.92], 0.014, skip_alt=True)
            _add_sphere(sc, pass_xyz[gi], 0.068, [0.95, 0.50, 0.08, 0.98])
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) 正式标准赛 T1 全程 3D 实飞全景（12/12 完赛，15.229 s）"),
        (ax2, img_b, "(b) T1 关键赛段 G8→G9 反向双环实飞与 0.71 m 净空特写"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.3, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    pts_a = _project_world_to_pixel(
        np.vstack([gates[0, :3], gates[4, :3], gates[7, :3], p_t1[k_maxspd], gates[11, :3]]),
        cam_a, w_px, h_px, fovy,
    )
    (ug1, vg1), (ug5, vg5), (ug8, vg8), (usp, vsp), (ug12, vg12) = pts_a
    for lbl, ux, vx, dy in [("G1 起点", ug1, vg1, -46), ("G5", ug5, vg5, -40), ("G8/G9", ug8, vg8, -42), ("G12 终点", ug12, vg12, 45)]:
        ax1.text(ux, vx + dy, lbl, fontsize=8.3, fontweight="bold", color="#111111", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax1.annotate(
        "G10→G12 冲刺段\n峰值速率 10.16 m/s\n（全程 RMSE 6.42 cm）",
        xy=(usp, vsp - 6),
        xytext=(775, 145),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "灰虚线：规划参考  |  青绿实线：T1 真实轨迹  |  绿球：12 处精确插值过门点",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    pts_b = _project_world_to_pixel(
        np.vstack([pass_xyz[7], pass_xyz[8], np.array([9.4, 9.0, 3.15])]), cam_b, w_px, h_px, fovy
    )
    (u8, v8), (u9, v9), (uturn, vturn) = pts_b
    ax2.annotate(
        "G8 正向穿环（t = 11.01 s）\n偏心 31.0 cm，净空裕量 40.0 cm\n法向夹角仅 3.3°",
        xy=(u8, v8),
        xytext=(290, 125),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "G9 正向穿环（t = 12.92 s）\n偏心 32.0 cm，净空裕量 39.0 cm\n速率拉升至 5.51 m/s 出弯",
        xy=(u9, v9),
        xytext=(300, 585),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cc6600", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#cc6600", lw=1.0, shrinkB=6),
    )
    ax2.annotate(
        "平滑外扩 180° 折返段\n（实时跟踪误差 3.5~7.4 cm）",
        xy=(uturn, vturn),
        xytext=(795, 360),
        fontsize=7.9, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#333333", alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0, shrinkB=6),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "青绿实线：T1 实飞  |  灰虚线：参考  |  绿虚圆：0.71 m 净空  |  橙球：实际过门点",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch5_fig0a_official_race_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第五章正式赛 3D 实景图] 已生成: {out_png}")


def render_ch5_overspeed_and_varied_3d():
    """图 5-4：直道激进提速 G2 撞框反例与正式变化赛 R01~R10 轨线叠合。"""
    ce_dir = ROOT / "experiments" / "ch5_racing" / "counterexample"
    d_ag = np.load(ce_dir / "overspeed_crash.npz", allow_pickle=True)
    d_op = np.load(ce_dir / "adaptive_opt.npz", allow_pickle=True)
    gates_nom = d_op["gates"]

    p_ag = d_ag["qpos"][:, :3]
    p_op = d_op["qpos"][:, :3]
    t_op = d_op["time"]
    q_crash = d_ag["final_qpos"]

    model = mj.MjModel.from_xml_string(model_xml(gates_nom))
    data = mj.MjData(model)
    opt = mj.MjvOption()
    w_px, h_px = 1040, 720
    fovy = 45.0
    renderer = mj.Renderer(model, height=h_px, width=w_px)

    try:
        # 左图 (a)：G1->G2 撞框特写，机体置于激进方案碰撞瞬间 final_qpos
        data.qpos[:] = q_crash
        mj.mj_forward(model, data)

        cam_a = mj.MjvCamera()
        cam_a.lookat[:] = [8.4, 0.25, 1.65]
        cam_a.distance = 5.4
        cam_a.azimuth = 148.0
        cam_a.elevation = -18.0
        renderer.update_scene(data, cam_a, opt)
        sc = renderer.scene

        # 绘制 G2 0.71 m 有效净空边界
        ang = np.linspace(0.0, 2.0 * np.pi, 65)
        n2, t2, u2 = axes(gates_nom[1])
        ring2 = np.array([gates_nom[1, :3] + 0.71 * (np.cos(a) * t2 + np.sin(a) * u2) for a in ang])
        _add_polyline(sc, ring2, [0.12, 0.68, 0.30, 0.92], 0.015, skip_alt=True)

        k_op_end = int(np.searchsorted(t_op, 2.8))
        _add_polyline(sc, p_op[:k_op_end], [0.00, 0.52, 0.56, 0.98], 0.026)
        _add_polyline(sc, p_ag, [0.88, 0.14, 0.14, 0.96], 0.028)
        _add_sphere(sc, q_crash[:3], 0.095, [0.92, 0.10, 0.10, 0.98])
        _add_sphere(sc, d_op["pass_xyz"][1], 0.068, [0.00, 0.62, 0.58, 0.98])
        img_a = renderer.render().copy()

        # 右图 (b)：正式变化赛全部 10 场 R01~R10 实飞轨迹叠合全景
        dt1 = np.load(ROOT / "results" / "trajectories" / "T1.npz", allow_pickle=True)
        data.qpos[:] = dt1["qpos"][350]
        mj.mj_forward(model, data)

        cam_b = mj.MjvCamera()
        cam_b.lookat[:] = [15.2, 4.2, 2.4]
        cam_b.distance = 29.5
        cam_b.azimuth = 112.0
        cam_b.elevation = -34.0
        renderer.update_scene(data, cam_b, opt)
        sc = renderer.scene

        palette = [
            [0.12, 0.47, 0.71, 0.85], [1.00, 0.50, 0.05, 0.85], [0.17, 0.63, 0.17, 0.85],
            [0.84, 0.15, 0.16, 0.85], [0.58, 0.40, 0.74, 0.85], [0.55, 0.34, 0.29, 0.85],
            [0.89, 0.47, 0.76, 0.85], [0.09, 0.75, 0.81, 0.85], [0.74, 0.74, 0.13, 0.85],
            [0.00, 0.45, 0.45, 0.88],
        ]
        for idx in range(1, 11):
            dr = np.load(ROOT / "results" / "trajectories" / f"R{idx:02d}.npz", allow_pickle=True)
            _add_polyline(sc, dr["qpos"][::5, :3], palette[idx - 1], 0.032)
        img_b = renderer.render().copy()
    finally:
        renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=300)
    fig.subplots_adjust(wspace=0.06)

    for ax, img, title in [
        (ax1, img_a, "(a) 直道激进提速反例：G2 撞框失控（collision @ 1.79 s）"),
        (ax2, img_b, "(b) 正式变化赛 R01～R10 全部 10 场实飞轨迹叠合（10/10 完赛）"),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.3, pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.9)

    pts_a = _project_world_to_pixel(
        np.vstack([gates_nom[0, :3], gates_nom[1, :3], q_crash[:3], d_op["pass_xyz"][1]]),
        cam_a, w_px, h_px, fovy,
    )
    (ug1, vg1), (ug2, vg2), (ucr, vcr), (uop, vop) = pts_a
    ax1.text(ug1, vg1 - 45, "G1", fontsize=8.8, fontweight="bold", color="#111111", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#333333", alpha=0.88, lw=0.75))
    ax1.annotate(
        "激进提速方案（0.72× 时长）\nG1 虽快 0.11 s，但饱和率 85.6%\n在 G2 上框撞环（径偏 74.9 cm > 71 cm）",
        xy=(ucr, vcr - 6),
        xytext=(325, 130),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#b22222", alpha=0.93, lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.05, shrinkB=7),
    )
    ax1.annotate(
        "动力学自适应优化方案\n平稳穿 G2（限幅 3.15%，12/12 完赛）",
        xy=(uop, vop + 8),
        xytext=(725, 585),
        fontsize=8.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#006d77", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0, shrinkB=6),
    )
    ax1.text(
        w_px * 0.5, h_px - 18,
        "红线/红球：激进提速撞框  |  青绿线：自适应优化方案  |  绿虚圆：G2 0.71 m 净空",
        fontsize=7.3, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    ax2.text(
        520, 108,
        "批次 EVAL-BATCH：R01～R10 全部 10/10 完赛（120 门零碰撞）\n"
        "用时 13.554～15.426 s，全程跟踪 RMSE 5.31～7.81 cm，最小净空 ≥ 33.4 cm",
        fontsize=8.2, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#006d77", alpha=0.93, lw=0.9),
    )
    ax2.text(
        w_px * 0.5, h_px - 18,
        "10 条彩色实线：R01～R10 真实闭环轨迹（叠加于名义赛道参照以直观呈现门位变化自适应包络）",
        fontsize=7.2, color="#111111", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.90, lw=0.7),
    )

    out_png = FIG_DIR / "ch5_fig0b_overspeed_crash_3d.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第五章反例与变化赛 3D 实景图] 已生成: {out_png}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "ch1", "ch2", "ch3", "ch4", "ch5"], default="all")
    args = ap.parse_args()
    if args.only in ("all", "ch1"):
        render_ch1_arena_overview()
    if args.only in ("all", "ch2"):
        render_ch2_baseline_kf_scene()
        render_ch2_kf_3d_scene()
    if args.only in ("all", "ch3"):
        render_ch3_gate_geometry_3d()
        render_ch3_planning_3d_scene()
    if args.only in ("all", "ch4"):
        render_ch4_baseline_lqr_3d()
        render_ch4_ff_dob_3d()
    if args.only in ("all", "ch5"):
        render_ch5_official_race_3d()
        render_ch5_overspeed_and_varied_3d()
