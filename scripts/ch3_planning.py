"""第三章：五次多项式校验、双环外扩扫描、Min-Jerk 对照与 30 组变化赛压测。"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import START, axes
from src.planner import (
    eval_poly_coeffs,
    plan_baseline_quintic,
    plan_min_snap,
    solve_quintic_segment,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

OUT_DIR = ROOT / "experiments" / "ch3_planning"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def verify_quintic_hand_example():
    """单段五次多项式手算校验、vT=2 过冲检验及两段 C2 拼接验证。"""
    # 情况 1: p(0)=0, v(0)=0, b(0)=0 -> p(2)=4, v(2)=0, b(2)=0
    c1 = solve_quintic_segment([0.0], [0.0], [0.0], [4.0], [0.0], [0.0], 2.0)[:, 0]
    expected_c1 = np.array([0.0, 0.0, 0.0, 5.0, -3.75, 0.75])
    max_coeff_err = float(np.max(np.abs(c1 - expected_c1)))
    assert max_coeff_err < 1e-13, f"五次多项式系数校验失败: {c1}"

    t_check = np.array([0.0, 1.0, 2.0])
    p1, v1, a1, _ = eval_poly_coeffs(c1[:, None], t_check)

    # 情况 2: 终点速度改为 vT = 2 m/s
    c2 = solve_quintic_segment([0.0], [0.0], [0.0], [4.0], [2.0], [0.0], 2.0)[:, 0]
    t_dense = np.linspace(0.0, 2.0, 1001)
    p2, v2, a2, _ = eval_poly_coeffs(c2[:, None], t_dense)
    max_p2 = float(np.max(p2[:, 0]))
    t_max_p2 = float(t_dense[int(np.argmax(p2[:, 0]))])
    overshoot = max(0.0, max_p2 - 4.0)

    # 拼接第二段：从 (p=4, v=2, a=0) 到 (p=9, v=2.5, a=0)，时长 2.0 s，校验 C2 连续
    c2_next = solve_quintic_segment([4.0], [2.0], [0.0], [9.0], [2.5], [0.0], 2.0)[:, 0]
    p_end, v_end, a_end, _ = eval_poly_coeffs(c2[:, None], 2.0)
    p_nxt, v_nxt, a_nxt, _ = eval_poly_coeffs(c2_next[:, None], 0.0)
    splice_jump = {
        "dp": float(abs(p_end[0] - p_nxt[0])),
        "dv": float(abs(v_end[0] - v_nxt[0])),
        "da": float(abs(a_end[0] - a_nxt[0])),
    }

    return {
        "case1_vT0": {
            "coeffs": [round(float(x), 6) for x in c1],
            "expected": expected_c1.tolist(),
            "max_coeff_err": max_coeff_err,
            "samples": [
                {"t": float(t_check[i]), "p": round(float(p1[i, 0]), 6), "v": round(float(v1[i, 0]), 6), "a": round(float(a1[i, 0]), 6)}
                for i in range(3)
            ],
        },
        "case2_vT2": {
            "coeffs": [round(float(x), 6) for x in c2],
            "max_p_m": round(max_p2, 6),
            "t_of_max_p_s": round(t_max_p2, 4),
            "overshoot_m": round(overshoot, 6),
            "has_overshoot": bool(overshoot > 1e-6),
            "max_v_mps": round(float(np.max(v2[:, 0])), 4),
            "max_abs_a_mps2": round(float(np.max(np.abs(a2[:, 0]))), 4),
            "splice_c2_jump": splice_jump,
        },
        "dense_plot": {"t": t_dense, "c1": c1[:, None], "c2": c2[:, None], "c2_next": c2_next[:, None]},
    }


def sweep_uturn_extension(gates: np.ndarray):
    """扫描 G8->G9 反向双环外扩距离，统计时长、加速度和 3D 净空。"""
    ext_values = [1.4, 1.8, 2.2, 2.6, 3.0, 3.5, 4.0]
    rows = []
    trajs = {}
    for ext in ext_values:
        traj = plan_min_snap(gates, max_offset=0.24, ext_dist=ext, use_coord_opt=False, name=f"ext_{ext:.1f}")
        info = traj.verify(dt=0.02)
        t_g8 = info["gate_checks"][7]["t_s"]
        t_g9 = info["gate_checks"][8]["t_s"]
        # 统计 G8->G9 局部区间内的峰值加速度
        ts, P, V, A, _ = traj.sample_dense(dt=0.02)
        m_u = (ts >= t_g8) & (ts <= t_g9)
        a_u_max = float(np.max(np.linalg.norm(A[m_u], axis=1)))
        rows.append({
            "ext_dist_m": ext,
            "finish_time_s": info["finish_gate_time_s"],
            "g8_to_g9_time_s": round(t_g9 - t_g8, 4),
            "uturn_peak_a_mps2": round(a_u_max, 3),
            "global_peak_axy_mps2": info["max_axy_mps2"],
            "min_3d_ring_clearance_m": info["min_3d_ring_clearance_m"],
            "min_v_normal_mps": info["min_v_normal_mps"],
            "feasible": info["feasible"],
        })
        trajs[ext] = traj
    return rows, trajs


def test_variation_generalization(nom_gates: np.ndarray, n_trials: int = 30):
    """30 组随机变化赛门位规划可行率与耗时测试。"""
    rng = np.random.default_rng(2026)
    feasible_cnt = 0
    times_ms = []
    finish_ts = []
    min_clrs = []
    for _ in range(n_trials):
        g = nom_gates.copy()
        # 模拟变化赛：门心位置扰动 ±0.8 m（保证 z >= 1.25 m 不触地），偏航 ±15°，仰角 ±6°
        g[:, :2] += rng.uniform(-0.8, 0.8, (12, 2))
        g[:, 2] = np.clip(g[:, 2] + rng.uniform(-0.5, 0.5, 12), 1.30, 5.50)
        # 保证上下叠置门 G8/G9 保持至少 2.4 m 高度差（符合真实赛道物理约束）
        if g[7, 2] - g[8, 2] < 2.4:
            g[7, 2] = g[8, 2] + 2.6
        g[:, 3] += rng.uniform(-15.0, 15.0, 12)
        g[:, 4] += rng.uniform(-6.0, 6.0, 12)

        t0 = time.perf_counter()
        traj = plan_min_snap(g, use_coord_opt=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        info = traj.verify(dt=0.02)
        times_ms.append(dt_ms)
        finish_ts.append(info["finish_gate_time_s"])
        min_clrs.append(info["min_3d_ring_clearance_m"])
        if info["feasible"]:
            feasible_cnt += 1

    return {
        "n_trials": n_trials,
        "feasible_count": feasible_cnt,
        "feasible_rate_pct": round(feasible_cnt / n_trials * 100.0, 2),
        "avg_plan_time_ms": round(float(np.mean(times_ms)), 2),
        "max_plan_time_ms": round(float(np.max(times_ms)), 2),
        "avg_finish_time_s": round(float(np.mean(finish_ts)), 3),
        "worst_3d_ring_clearance_m": round(float(np.min(min_clrs)), 4),
    }


def save_figure(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ch3_figures(hand: dict, ext_rows: list, ext_trajs: dict, traj_base, traj_center, traj_opt, gates: np.ndarray):
    # 图 1：单段五次多项式校验与 G8->G9 外扩权衡
    fig, axes_arr = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fig.subplots_adjust(wspace=0.28)

    # (a) 3.3.2 手算校验与 vT=2 过冲检验
    ax = axes_arr[0]
    td = hand["dense_plot"]["t"]
    p1, v1, a1, _ = eval_poly_coeffs(hand["dense_plot"]["c1"], td)
    p2, v2, a2, _ = eval_poly_coeffs(hand["dense_plot"]["c2"], td)
    ax.plot(td, p1[:, 0], color="#1f77b4", lw=2.2, label="位置 $p(t)$（$v_T=0$，校验基准）")
    ax.plot(td, p2[:, 0], color="#d62728", lw=2.2, ls="--", label="位置 $p(t)$（$v_T=2$，无过冲）")
    ax.plot(td, v1[:, 0], color="#1f77b4", lw=1.4, alpha=0.6, ls=":", label="速度 $v(t)$（$v_T=0$，峰值 3.75）")
    ax.plot(td, v2[:, 0], color="#d62728", lw=1.4, alpha=0.75, ls="-.", label="速度 $v(t)$（$v_T=2$）")
    ax.axhline(4.0, color="gray", lw=0.9, ls=":")
    ax.scatter([0, 1, 2], [0, 2, 4], color="#1f77b4", s=32, zorder=5)
    ax.set_title("(a) 3.3.2 五次多项式单段校验与过冲检验", fontsize=10.5)
    ax.set_xlabel("段内局部时间 $t$ / s")
    ax.set_ylabel("位置 (m) / 速度 (m/s)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    # (b) 3.6 G8->G9 反向双环不同外扩距离侧视图 (x-z)
    ax = axes_arr[1]
    colors_ext = {1.4: "#d62728", 2.2: "#ff7f0e", 2.6: "#2ca02c", 3.5: "#1f77b4"}
    for ext, col in colors_ext.items():
        tr = ext_trajs[ext]
        ts, P, _, _, _ = tr.sample_dense(dt=0.01)
        t7 = tr.cum_times[tr.gate_wp_indices[6]]
        t9 = tr.cum_times[tr.gate_wp_indices[8]]
        m = (ts >= t7 + 0.4 * (tr.cum_times[tr.gate_wp_indices[7]] - t7)) & (ts <= t9 + 0.5)
        ax.plot(P[m, 0], P[m, 2], lw=2.1, color=col, label=f"外扩 $d={ext:.1f}$ m")
    # 画出 G8 和 G9 的圆环截面（竖直投影，半径 0.90 m）
    for gi, col_g, lbl_g in [(7, "#e66101", "G8 (z=4.8 m, ←)"), (8, "#1f77b4", "G9 (z=1.5 m, →)")]:
        cx, cz = gates[gi, 0], gates[gi, 2]
        ax.plot([cx, cx], [cz - 0.90, cz + 0.90], color=col_g, lw=4.5, alpha=0.75)
        ax.scatter([cx, cx], [cz - 0.90, cz + 0.90], color=col_g, s=36, zorder=6)
        ax.text(cx + 0.25, cz + 0.15, lbl_g, fontsize=8.5, color=col_g, fontweight="bold")
    ax.set_title("(b) G8→G9 反向双环不同外扩距离侧视图 ($x$-$z$)", fontsize=10.5)
    ax.set_xlabel("$x$ / m")
    ax.set_ylabel("$z$ / m")
    ax.set_xlim(7.5, 16.5)
    ax.set_ylim(0.3, 6.1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="lower left")

    # (c) 外扩距离对全赛总用时（U型权衡）与 3D 门框净空的影响
    ax = axes_arr[2]
    exts = [r["ext_dist_m"] for r in ext_rows]
    t_tot = [r["finish_time_s"] for r in ext_rows]
    clr = [r["min_3d_ring_clearance_m"] * 100.0 for r in ext_rows]
    l1 = ax.plot(exts, t_tot, "o-", color="#1f77b4", lw=2.2, label="全赛总完赛时长 (s)")
    best_i = int(np.argmin(t_tot))
    ax.scatter([exts[best_i]], [t_tot[best_i]], color="#d62728", s=65, zorder=6)
    ax.annotate(f"最优外扩 {exts[best_i]:.1f} m\n({t_tot[best_i]:.2f} s)",
                xy=(exts[best_i], t_tot[best_i]), xytext=(exts[best_i] + 0.15, t_tot[best_i] + 0.35),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8.0, color="#d62728")
    ax.set_xlabel("外扩距离 $d_{\\mathrm{ext}}$ / m")
    ax.set_ylabel("全赛完赛用时 / s", color="#1f77b4")
    ax.tick_params(axis="y", colors="#1f77b4")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax_r = ax.twinx()
    l2 = ax_r.plot(exts, clr, "s--", color="#2ca02c", lw=2.0, label="全赛道最小 3D 环框净空 (cm)")
    ax_r.set_ylabel("最小 3D 环框净空 / cm", color="#2ca02c")
    ax_r.tick_params(axis="y", colors="#2ca02c")
    lns = l1 + l2
    ax.legend(lns, [l.get_label() for l in lns], fontsize=7.8, frameon=True, loc="upper left")
    ax.set_title("(c) 外扩距离对总时长与 3D 净空的权衡", fontsize=10.5)

    save_figure(fig, "ch3_fig1_quintic_and_uturn")

    # 图 2：12 环赛道全局俯视、局部 S 弯与高度曲线
    _, Pb, _, _, _ = traj_base.sample_dense(0.02)
    _, Pc, _, _, _ = traj_center.sample_dense(0.02)
    _, Pa, _, _, _ = traj_opt.sample_dense(0.02)
    # 截断到过 G12 时刻用于清晰展示竞速段
    tb_arr, Pb, Vb, Ab, Jb = traj_base.sample_dense(0.02)
    ta_arr, Pa, Va, Aa, Ja = traj_opt.sample_dense(0.02)
    mb = tb_arr <= traj_base.finish_gate_time + 1e-9
    ma = ta_arr <= traj_opt.finish_gate_time + 1e-9

    fig = plt.figure(figsize=(13.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.25)

    # (a) 俯视图对比
    ax0 = fig.add_subplot(gs[0, 0])
    normals, tangents, _ = axes(gates)
    label_offsets = {
        0: (0.0, 1.1), 1: (0.0, 1.1), 2: (0.0, 1.15), 3: (0.0, -1.55),
        4: (-1.4, -1.25), 5: (1.5, 0.5), 6: (0.0, 1.15), 7: (0.0, 1.25),
        9: (0.0, -1.55), 10: (1.5, -1.1), 11: (0.0, 1.15),
    }
    for i in range(len(gates)):
        c = gates[i, :3]
        t_v = tangents[i]
        p_a = c - 0.90 * t_v
        p_b = c + 0.90 * t_v
        col_g = "#e66101" if i in (7, 8) else "#1b4965"
        ax0.plot([p_a[0], p_b[0]], [p_a[1], p_b[1]], color=col_g, lw=3.2, zorder=5)
        lbl = "G8/G9" if i == 7 else ("" if i == 8 else f"G{i+1}")
        if lbl:
            dx, dy = label_offsets.get(i, (0.0, 1.1))
            ax0.text(c[0] + dx, c[1] + dy, lbl, fontsize=8.2, ha="center", color=col_g, fontweight="bold")
    ax0.scatter([START[0]], [START[1]], color="#2ca02c", s=55, zorder=6, label="起点 (0, 0, 1.5)")
    ax0.plot(Pb[mb, 0], Pb[mb, 1], color="#7f7f7f", lw=1.8, ls="--",
             label=f"基准五次过圆心（{traj_base.finish_gate_time:.2f} s）")
    ax0.plot(Pa[ma, 0], Pa[ma, 1], color="#0077b6", lw=2.3,
             label=f"Min-Jerk 切弯优化（{traj_opt.finish_gate_time:.2f} s）")
    ax0.set_title("(a) 十二环赛道俯视轨迹对比 ($x$-$y$)", fontsize=10.8)
    ax0.set_xlabel("$x$ / m")
    ax0.set_ylabel("$y$ / m")
    ax0.set_xlim(-2.0, 33.0)
    ax0.set_ylim(-4.2, 13.5)
    ax0.set_aspect("equal", adjustable="box")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.0, frameon=True, loc="lower right")

    # (b) 局部放大：G2 -> G5 连续交错高低门切弯
    ax1 = fig.add_subplot(gs[0, 1])
    for i in (1, 2, 3, 4):
        c = gates[i, :3]
        t_v = tangents[i]
        ax1.plot([c[0] - 0.90 * t_v[0], c[0] + 0.90 * t_v[0]],
                 [c[1] - 0.90 * t_v[1], c[1] + 0.90 * t_v[1]], color="#1b4965", lw=3.5, zorder=5)
        ax1.scatter([c[0]], [c[1]], color="#1b4965", s=20, zorder=6)
        ax1.text(c[0] - 0.3, c[1] + (1.1 if i != 3 else -1.5), f"G{i+1}(z={c[2]:.1f})", fontsize=8.2, color="#1b4965")
    m_b25 = (tb_arr >= traj_base.cum_times[traj_base.gate_wp_indices[1]]) & (tb_arr <= traj_base.cum_times[traj_base.gate_wp_indices[4]])
    m_a25 = (ta_arr >= traj_opt.cum_times[traj_opt.gate_wp_indices[1]]) & (ta_arr <= traj_opt.cum_times[traj_opt.gate_wp_indices[4]])
    ax1.plot(Pb[m_b25, 0], Pb[m_b25, 1], color="#7f7f7f", lw=1.9, ls="--", label="基准过圆心")
    ax1.plot(Pa[m_a25, 0], Pa[m_a25, 1], color="#0077b6", lw=2.4, label="安全走廊内切弯优化")
    ax1.scatter(traj_opt.waypoints[traj_opt.gate_wp_indices[1:5], 0],
                traj_opt.waypoints[traj_opt.gate_wp_indices[1:5], 1],
                color="#d62728", s=34, zorder=7, label="切弯过门点")
    ax1.set_title("(b) G2–G5 连续 S 弯切弯放大", fontsize=10.8)
    ax1.set_xlabel("$x$ / m")
    ax1.set_ylabel("$y$ / m")
    ax1.set_xlim(7.5, 26.5)
    ax1.set_ylim(-5.0, 6.5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.0, frameon=True, loc="lower left")

    # (c) 高度剖面 z(s) 对比（沿进度对比高度平滑度）
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(tb_arr[mb], Pb[mb, 2], color="#7f7f7f", lw=1.9, ls="--", label="基准方案 $z(t)$")
    ax2.plot(ta_arr[ma], Pa[ma, 2], color="#0077b6", lw=2.3, label="Min-Jerk 切弯优化 $z(t)$")
    for gi in range(12):
        tg_a = traj_opt.cum_times[traj_opt.gate_wp_indices[gi]]
        zg_a = traj_opt.waypoints[traj_opt.gate_wp_indices[gi], 2]
        ax2.scatter([tg_a], [zg_a], color="#e66101" if gi in (7, 8) else "#0077b6", s=24, zorder=6)
    ax2.axhline(0.19, color="#d62728", ls=":", lw=1.3, label="碰撞球地面线 (0.19 m)")
    ax2.set_title("(c) 全程高度曲线 $z(t)$ 与过门高度", fontsize=10.8)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("高度 $z$ / m")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.0, frameon=True, loc="upper right")

    save_figure(fig, "ch3_fig2_3d_trajectory_comparison")

    # 图 3：速率、三轴加速度、Jerk 与推力约束校核
    fig, axes_arr = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.subplots_adjust(hspace=0.32, wspace=0.24)

    # (a) 速率曲线
    ax = axes_arr[0, 0]
    ax.plot(tb_arr[mb], np.linalg.norm(Vb[mb], axis=1), color="#7f7f7f", ls="--", lw=1.9,
            label=f"基准方案（峰值 {np.max(np.linalg.norm(Vb[mb], axis=1)):.2f} m/s）")
    ax.plot(ta_arr[ma], np.linalg.norm(Va[ma], axis=1), color="#0077b6", lw=2.2,
            label=f"Min-Jerk 切弯优化（峰值 {np.max(np.linalg.norm(Va[ma], axis=1)):.2f} m/s）")
    for gi in (7, 8):
        ax.axvline(traj_opt.cum_times[traj_opt.gate_wp_indices[gi]], color="#e66101", ls=":", lw=1.2)
    ax.text(traj_opt.cum_times[traj_opt.gate_wp_indices[7]] + 0.1, 1.0, "G8/G9\n双环减速", fontsize=8.0, color="#e66101")
    ax.set_title("(a) 全程三维飞行速率 $\\|\\mathbf{v}(t)\\|$ 对比", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("速率 / (m/s)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True)

    # (b) 优化方案三轴加速度与限幅红线
    ax = axes_arr[0, 1]
    ax.plot(ta_arr[ma], Aa[ma, 0], color="#1f77b4", lw=1.9, label="$a_x(t)$")
    ax.plot(ta_arr[ma], Aa[ma, 1], color="#2ca02c", lw=1.9, label="$a_y(t)$")
    ax.plot(ta_arr[ma], Aa[ma, 2], color="#ff7f0e", lw=1.9, label="$a_z(t)$")
    ax.axhline(7.0, color="#d62728", ls="--", lw=1.4, label="外环限幅 (+7 / -7 m/s²)")
    ax.axhline(-7.0, color="#d62728", ls="--", lw=1.4)
    ax.axhline(-5.0, color="#9467bd", ls="-.", lw=1.3, label="竖直下限 (-5 m/s²)")
    ax.set_ylim(-7.8, 7.8)
    ax.set_title("(b) Min-Jerk 切弯优化方案三轴参考加速度与限幅校核", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("净加速度 / ($\\mathrm{m/s^2}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, ncol=2, frameon=True, loc="lower right")

    # (c) 加加速度 Jerk 对比（平滑度指标）
    ax = axes_arr[1, 0]
    ax.plot(tb_arr[mb], np.linalg.norm(Jb[mb], axis=1), color="#7f7f7f", ls="--", lw=1.8,
            label=f"基准方案（峰值 {np.max(np.linalg.norm(Jb[mb], axis=1)):.1f} m/s³）")
    ax.plot(ta_arr[ma], np.linalg.norm(Ja[ma], axis=1), color="#0077b6", lw=2.1,
            label=f"Min-Jerk 优化（峰值 {np.max(np.linalg.norm(Ja[ma], axis=1)):.1f} m/s³）")
    ax.set_title("(c) 三维加加速度 $\\|\\mathbf{j}(t)\\|$ 对比（决定姿态角速率冲击）", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("加加速度 / ($\\mathrm{m/s^3}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True)

    # (d) 所需总推力 F(t) 与旋翼饱和安全裕量
    ax = axes_arr[1, 1]
    Fb = np.sqrt(Ab[mb, 0] ** 2 + Ab[mb, 1] ** 2 + (9.81 + Ab[mb, 2]) ** 2)
    Fa = np.sqrt(Aa[ma, 0] ** 2 + Aa[ma, 1] ** 2 + (9.81 + Aa[ma, 2]) ** 2)
    ax.plot(tb_arr[mb], Fb, color="#7f7f7f", ls="--", lw=1.8, label=f"基准方案（峰值 {np.max(Fb):.2f} N）")
    ax.plot(ta_arr[ma], Fa, color="#2ca02c", lw=2.1, label=f"Min-Jerk 优化（峰值 {np.max(Fa):.2f} N）")
    ax.axhline(22.0, color="#d62728", ls="--", lw=1.5, label="四旋翼总推力上限 (22.0 N)")
    ax.axhline(19.0, color="#ff7f0e", ls="-.", lw=1.3, label="含翻滚力矩裕量建议上限 (~19 N)")
    ax.set_ylim(5.0, 23.2)
    ax.set_title("(d) 所需总推力 $F(t)$ 与第一章推力包络安全裕量", fontsize=10.8)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("总推力 $F$ / N")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.1, frameon=True, loc="lower right")

    save_figure(fig, "ch3_fig3_kinematics_constraints")


def main():
    nom_gates = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)

    print("=== 1. 任务书 3.3.2 五次多项式单段手算校验与过冲检验 ===")
    hand = verify_quintic_hand_example()
    print("  Case 1 (vT=0):", json.dumps(hand["case1_vT0"], ensure_ascii=False))
    print("  Case 2 (vT=2):", json.dumps(hand["case2_vT2"], ensure_ascii=False))

    print("\n=== 2. 任务书 3.6 G8->G9 反向双环外扩距离扫描 ===")
    ext_rows, ext_trajs = sweep_uturn_extension(nom_gates)
    print(f"  {'外扩d/m':7s} | {'全赛用时/s':9s} | {'G8->G9/s':8s} | {'双环峰值a':9s} | {'最小3D环净空/m':13s} | {'可行'}")
    for r in ext_rows:
        print(
            f"  {r['ext_dist_m']:7.1f} | {r['finish_time_s']:9.4f} | {r['g8_to_g9_time_s']:8.4f} | "
            f"{r['uturn_peak_a_mps2']:9.3f} | {r['min_3d_ring_clearance_m']:13.4f} | {r['feasible']}"
        )

    print("\n=== 3. 任务书 3.7 表 3-1 轨迹方案系统对照（名义 12 环赛道） ===")
    t0 = time.perf_counter()
    traj_base = plan_baseline_quintic(nom_gates)
    t_base_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    traj_center = plan_min_snap(nom_gates, max_offset=0.0, ext_dist=2.6, use_coord_opt=False, name="MinJerk_Center")
    t_center_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    traj_opt = plan_min_snap(
        nom_gates, max_offset=0.30, ext_dist=2.4,
        acc_xy_lim=6.0, acc_z_up_lim=5.6, acc_z_dn_lim=4.2, jerk_lim=24.0,
        tau_lead_budget=0.14, eff_xy_lim=6.6, eff_z_up_lim=6.4, eff_z_dn_lim=4.6,
        use_coord_opt=True, name="MinJerk_ApexCut_Opt",
    )
    t_opt_ms = (time.perf_counter() - t0) * 1000.0

    v_base = traj_base.verify(dt=0.02)
    v_center = traj_center.verify(dt=0.02)
    v_opt = traj_opt.verify(dt=0.02)
    v_base["plan_time_ms"] = round(t_base_ms, 2)
    v_center["plan_time_ms"] = round(t_center_ms, 2)
    v_opt["plan_time_ms"] = round(t_opt_ms, 2)

    table_3_1 = []
    print(f"  {'方案名称':24s} | {'完赛时长/s':9s} | {'峰值a_xy':8s} | {'峰值a_norm':9s} | {'峰值Jerk':8s} | {'径向裕量/m':9s} | {'3D环净空/m':9s} | {'最小vn':6s} | {'耗时ms':6s}")
    for v in (v_base, v_center, v_opt):
        print(
            f"  {v['name']:24s} | {v['finish_gate_time_s']:9.4f} | {v['max_axy_mps2']:8.3f} | "
            f"{v['max_a_norm_mps2']:9.3f} | {v['max_jerk_norm_mps3']:8.2f} | {v['min_radial_margin_m']:9.4f} | "
            f"{v['min_3d_ring_clearance_m']:9.4f} | {v['min_v_normal_mps']:6.2f} | {v['plan_time_ms']:6.2f}"
        )
        row = {k: val for k, val in v.items() if k != "gate_checks"}
        table_3_1.append(row)

    print("\n  Min-Jerk 切弯优化方案逐门过门速度与净空核对：")
    for g in v_opt["gate_checks"]:
        print(
            f"    G{g['gate']:02d} | t={g['t_s']:6.3f} s | 径向偏移={g['radial_offset_m']:.3f} m "
            f"(裕量 {g['clearance_margin_m']:.3f} m) | 法向速度={g['v_normal_mps']:5.2f} m/s | 总速率={g['v_norm_mps']:5.2f} m/s"
        )

    print("\n=== 4. 30 组随机变化赛门位泛化与耗时压力测试（自主设计优化内容） ===")
    gen = test_variation_generalization(nom_gates, n_trials=30)
    print(" ", json.dumps(gen, indent=2, ensure_ascii=False))

    # 保存 CSV 与 JSON
    with (OUT_DIR / "table_3_1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_3_1[0].keys()))
        w.writeheader()
        w.writerows(table_3_1)

    summary = {
        "hand_check_3_3_2": {k: v for k, v in hand.items() if k != "dense_plot"},
        "uturn_ext_sweep_3_6": ext_rows,
        "table_3_1_comparison": [v_base, v_center, v_opt],
        "variation_30_trials": gen,
    }
    (OUT_DIR / "ch3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")

    # 绘图
    plot_ch3_figures(hand, ext_rows, ext_trajs, traj_base, traj_center, traj_opt, nom_gates)
    print(f"\n第三章图表已保存至: {FIG_DIR}")
    print(f"第三章数据已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
