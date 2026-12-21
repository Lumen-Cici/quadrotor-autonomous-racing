r"""本地 MuJoCo 3D 交互窗口：--mode plan 预览规划轨迹，--mode replay --npz <路径> 回放日志。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import UP, model_xml, unit
from src.planner import plan_baseline_quintic, plan_min_snap


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """将 3×3 旋转矩阵转为 MuJoCo 四元数 [w, x, y, z]。"""
    q = np.zeros(4, dtype=float)
    mj.mju_mat2Quat(q, R.ravel())
    return q


def accel_to_quat(a_net: np.ndarray) -> np.ndarray:
    """由期望净加速度估算机体平衡姿态四元数（与 arena.attitude 朝向定义一致）。"""
    force = np.asarray(a_net, dtype=float) + 9.81 * UP
    z_axis = unit(force)
    y_axis = unit(np.cross(z_axis, np.array([1.0, 0.0, 0.0])))
    x_axis = np.cross(y_axis, z_axis)
    R = np.column_stack((x_axis, y_axis, z_axis))
    return rotmat_to_quat(R)


def draw_trajectory_in_scene(scn: mj.MjvScene, pts: np.ndarray, rgba=(0.05, 0.78, 0.78, 0.9), radius: float = 0.035):
    """在 MuJoCo 3D 场景的 user_scn 中绘制三维轨迹曲线（胶囊线段）。"""
    scn.ngeom = 0
    step = max(1, len(pts) // 240)
    sub = pts[::step]
    if len(sub) < 2:
        return
    # 确保包含最后一个点
    if np.linalg.norm(sub[-1] - pts[-1]) > 1e-4:
        sub = np.vstack([sub, pts[-1:]])
    rgba_arr = np.asarray(rgba, dtype=np.float32)
    for p1, p2 in zip(sub[:-1], sub[1:]):
        if scn.ngeom >= scn.maxgeom:
            break
        if np.linalg.norm(p2 - p1) < 1e-5:
            continue
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(
            g,
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).ravel(),
            rgba=rgba_arr,
        )
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, radius, p1, p2)
        scn.ngeom += 1


def run_plan_preview(planner_name: str, speed: float, use_practice: bool):
    if use_practice:
        gates = np.load(ROOT / "config" / "practice.npz")["maps"][0]
        title = "练习赛道 (practice.npz)"
    else:
        gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
        title = "名义十二环赛道 (map.json)"

    if planner_name == "baseline":
        traj = plan_baseline_quintic(gates)
    else:
        traj = plan_min_snap(gates, max_offset=0.25, ext_dist=2.6)

    info = traj.verify(dt=0.02)
    print(f"[3D预览] {title} | 方案={traj.name} | 过G12用时={info['finish_gate_time_s']:.3f} s | 最小3D环净空={info['min_3d_ring_clearance_m']:.3f} m")
    print("提示：鼠标左键旋转、右键平移、滚轮缩放；关闭窗口退出。将循环播放规划飞行轨迹。")

    m = mj.MjModel.from_xml_string(model_xml(gates))
    d = mj.MjData(m)
    ts_all, P_all, _, _, _ = traj.sample_dense(dt=0.04)
    P_race = P_all[ts_all <= traj.finish_gate_time + 1e-9]

    with mj.viewer.launch_passive(m, d) as viewer:
        # 设置清晰的全景俯斜初始视角
        viewer.cam.lookat[:] = np.array([15.5, 4.2, 2.2])
        viewer.cam.distance = 26.0
        viewer.cam.azimuth = 115.0
        viewer.cam.elevation = -30.0
        draw_trajectory_in_scene(viewer.user_scn, P_race, rgba=(0.05, 0.78, 0.80, 0.92), radius=0.035)

        t_sim = 0.0
        t_wall = time.perf_counter()
        while viewer.is_running():
            now = time.perf_counter()
            dt_real = min(0.05, now - t_wall)
            t_wall = now
            t_sim += dt_real * speed
            if t_sim > traj.finish_gate_time + 1.2:
                t_sim = 0.0

            p, v, a, _ = traj.sample(min(t_sim, traj.finish_gate_time))
            d.qpos[:3] = p
            d.qpos[3:7] = accel_to_quat(a)
            d.qvel[:3] = v
            mj.mj_forward(m, d)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def run_log_replay(npz_path: Path, speed: float):
    with np.load(npz_path) as log:
        gates = log["gates"].copy()
        times = log["time"].copy()
        qpos = log["qpos"].copy()

    print(f"[3D日志回放] 文件={npz_path} | 帧数={len(times)} | 时长={times[-1]:.3f} s")
    m = mj.MjModel.from_xml_string(model_xml(gates))
    d = mj.MjData(m)

    with mj.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = np.array([15.5, 4.2, 2.2])
        viewer.cam.distance = 26.0
        viewer.cam.azimuth = 115.0
        viewer.cam.elevation = -30.0
        draw_trajectory_in_scene(viewer.user_scn, qpos[:, :3], rgba=(0.10, 0.82, 0.45, 0.92), radius=0.035)

        idx = 0
        t_sim = float(times[0])
        t_wall = time.perf_counter()
        while viewer.is_running():
            now = time.perf_counter()
            t_sim += min(0.05, now - t_wall) * speed
            t_wall = now
            if t_sim > float(times[-1]) + 1.2:
                t_sim = float(times[0])
            idx = int(np.searchsorted(times, min(t_sim, float(times[-1])), side="left"))
            idx = min(idx, len(times) - 1)
            d.qpos[:] = qpos[idx]
            mj.mj_forward(m, d)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def main():
    ap = argparse.ArgumentParser(description="MuJoCo 交互式 3D 轨迹预览与日志回放工具")
    ap.add_argument("--mode", choices=["plan", "replay"], default="plan")
    ap.add_argument("--planner", choices=["min_jerk_opt", "baseline"], default="min_jerk_opt")
    ap.add_argument("--practice", action="store_true", help="预览 practice.npz 练习赛道而非名义赛道")
    ap.add_argument("--npz", type=str, default="practice/trajectories/demo.npz", help="replay 模式下的轨迹日志路径")
    ap.add_argument("--speed", type=float, default=1.0, help="播放倍速（如 0.5 慢放，1.5 快放）")
    args = ap.parse_args()

    if args.mode == "plan":
        run_plan_preview(args.planner, args.speed, args.practice)
    else:
        run_log_replay(ROOT / args.npz, args.speed)


if __name__ == "__main__":
    main()
