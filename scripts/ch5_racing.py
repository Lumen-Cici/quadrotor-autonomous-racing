r"""第五章：正式赛成绩汇总、50 场蒙特卡洛压测、直道提速反例与关键赛段分析（加 --official 读 results/）。"""

from __future__ import annotations

import argparse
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
from run import fly, statistics

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

OUT_DIR = ROOT / "experiments" / "ch5_racing"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def generate_variation_map(nom: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """生成高难度随机变化赛 12 环门表（模拟 R01~R10 的门位与姿态变化）。"""
    g = nom.copy()
    g[:, :2] += rng.uniform(-0.85, 0.85, (12, 2))
    g[:, 2] = np.clip(g[:, 2] + rng.uniform(-0.45, 0.45, 12), 1.25, 5.50)
    # 保证 G8/G9 叠置门保留合理垂向间距
    if g[7, 2] - g[8, 2] < 2.4:
        g[7, 2] = g[8, 2] + 2.6
    g[:, 3] += rng.uniform(-15.0, 15.0, 12)
    g[:, 4] += rng.uniform(-6.0, 6.0, 12)
    return g


def extract_traj_stats(npz_path: Path) -> dict:
    with np.load(npz_path) as d:
        times = d["time"].copy()
        p_true = d["qpos"][:, :3].copy()
        vel = d["velocity"].copy()
        ref = d["ref"].copy()
        u = d["control"].copy()
        gates = d["gates"].copy()
        passes = d["passes"].copy()
        pass_xyz = d["pass_xyz"].copy()
    err = np.linalg.norm(p_true - ref, axis=1)
    sat = float(np.mean((np.abs(u[:, 0]) >= 6.999) | (np.abs(u[:, 1]) >= 6.999) | (u[:, 2] >= 6.999) | (u[:, 2] <= -4.999)) * 100.0)
    devs = np.linalg.norm(pass_xyz - gates[: len(pass_xyz), :3], axis=1) if len(pass_xyz) else np.array([])
    return {
        "times": times,
        "p_true": p_true,
        "vel": vel,
        "ref": ref,
        "u": u,
        "gates": gates,
        "passes": passes,
        "pass_xyz": pass_xyz,
        "track_rmse_m": float(np.sqrt(np.mean(err**2))),
        "track_max_m": float(np.max(err)),
        "max_speed_mps": float(np.max(np.linalg.norm(vel, axis=1))),
        "sat_pct": sat,
        "pass_devs": devs,
        "max_pass_dev_m": float(np.max(devs)) if len(devs) else float("nan"),
        "min_clear_margin_m": float(0.71 - np.max(devs)) if len(devs) else float("nan"),
    }


def run_overspeed_counterexample(nom: np.ndarray, base_param: dict):
    """直道激进提速（time_scale=0.72）与正常优化方案的弯道碰撞对照实验。"""
    ce_dir = OUT_DIR / "counterexample"
    ce_dir.mkdir(exist_ok=True)

    # 盲目全局一刀切提速方案：将同一条可行轨迹时长强制压缩至 72%（加速度放大约 1.93 倍）
    # 直道 G1/G2 显著更快，但进入连续高低 S 弯 G3-G5 后触发指令限幅+内环滞后导致外漂碰撞！
    aggr_param = {
        **base_param,
        "time_scale": 0.72,
    }
    r_aggr = fly("overspeed_crash", 101, nom, nom, aggr_param, ce_dir)
    r_safe = fly("adaptive_opt", 101, nom, nom, base_param, ce_dir)
    s_aggr = extract_traj_stats(ce_dir / "overspeed_crash.npz")
    s_safe = extract_traj_stats(ce_dir / "adaptive_opt.npz")
    return (r_aggr, s_aggr), (r_safe, s_safe)


def extract_key_segment_table(t1_stat: dict, run_label: str) -> list[dict]:
    """生成报告表 5-1：关键赛段（G3 高低 S 弯与 G8/G9 反向双环）进入/临近/穿出时刻与物理观测。"""
    times = t1_stat["times"]
    p_true = t1_stat["p_true"]
    vel = t1_stat["vel"]
    ref = t1_stat["ref"]
    gates = t1_stat["gates"]
    passes = t1_stat["passes"]
    pass_xyz = t1_stat["pass_xyz"]
    normals, _, _ = axes(gates)

    rows = []
    for gi in (2, 7, 8):  # G3 (idx=2), G8 (idx=7), G9 (idx=8)
        if gi >= len(passes):
            continue
        t_pass = float(passes[gi])
        t_enter = max(0.0, t_pass - 0.50)
        t_near = max(0.0, t_pass - 0.06)

        for stage_name, t_q, is_pass in [
            ("进入门段", t_enter, False),
            ("临近门平面", t_near, False),
            ("精确插值通过", t_pass, True),
        ]:
            k = min(len(times) - 1, int(round(t_q / TS)))
            v_k = vel[k]
            spd = float(np.linalg.norm(v_k))
            ang = float(np.degrees(np.arccos(np.clip((v_k / max(spd, 1e-6)) @ normals[gi], -1.0, 1.0))))
            err_cm = float(np.linalg.norm(p_true[k] - ref[k]) * 100.0)
            if is_pass:
                rad = float(np.linalg.norm(pass_xyz[gi] - gates[gi, :3]))
                obs = f"正向穿门成功，径向偏移 {rad*100:.1f} cm（净空裕量 {(0.71-rad)*100:.1f} cm），速率 {spd:.2f} m/s，法向夹角 {ang:.1f}°"
            else:
                obs = f"速率 {spd:.2f} m/s，速度-法向夹角 {ang:.1f}°，实时跟踪误差 {err_cm:.1f} cm"
            rows.append({
                "stage": stage_name,
                "run_gate": f"{run_label} / G{gi+1}",
                "time_s": round(t_q, 4),
                "speed_mps": round(spd, 2),
                "angle_deg": round(ang, 1),
                "track_err_cm": round(err_cm, 2),
                "observation": obs,
            })
    return rows


def save_figure(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ch5_figures(
    race13_rows: list[dict],
    race13_stats: dict,
    mc50_rows: list[dict],
    mc50_all_devs: np.ndarray,
    ce_aggr: tuple,
    ce_safe: tuple,
    is_official: bool,
    run_id_str: str,
):
    # 图 1：13 场正式赛成绩与 50 场蒙特卡洛统计
    fig, axes_arr = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.subplots_adjust(hspace=0.34, wspace=0.25)

    # (a) 13 场赛制（T1~T3 + R01~R10）完赛用时柱状图
    ax = axes_arr[0, 0]
    names13 = [r["name"] for r in race13_rows]
    times13 = [r["time_s"] for r in race13_rows]
    cols13 = ["#0077b6" if n.startswith("T") else ("#2ca02c" if r["status"] == "finish" else "#d62728")
              for n, r in zip(names13, race13_rows)]
    bars = ax.bar(np.arange(len(names13)), times13, color=cols13, width=0.65)
    for b, r in zip(bars, race13_rows):
        txt = f"{b.get_height():.2f}" if r["status"] == "finish" else f"FAIL\n({r['passed']})"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, txt, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(names13)))
    ax.set_xticklabels(names13, fontsize=8.4)
    ax.set_ylim(0, max(times13) * 1.18)
    n_ok13 = sum(r["status"] == "finish" for r in race13_rows)
    tag_mode = f"正式赛批次 {run_id_str}" if is_official else "模拟 13 场赛制（3 标准 + 10 变化）"
    ax.set_title(f"(a) {tag_mode}：各场完赛用时（{n_ok13}/13 完赛）", fontsize=10.5)
    ax.set_ylabel("完赛时间 / s")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # (b) 13 场赛制最大过门偏移与跟踪 RMSE
    ax = axes_arr[0, 1]
    max_devs13 = [race13_stats[n]["max_pass_dev_m"] * 100.0 for n in names13]
    rmses13 = [race13_stats[n]["track_rmse_m"] * 100.0 for n in names13]
    x13 = np.arange(len(names13))
    ax.bar(x13 - 0.18, max_devs13, width=0.36, color="#ff7f0e", label="单场 12 门最大径向偏移 (cm)")
    ax.bar(x13 + 0.18, rmses13, width=0.36, color="#1f77b4", label="全程三维跟踪 RMSE (cm)")
    ax.axhline(71.0, color="#d62728", ls="--", lw=1.5, label="最大允许径向偏移红线 (71.0 cm)")
    ax.set_xticks(x13)
    ax.set_xticklabels(names13, fontsize=8.4)
    ax.set_ylim(0, 78.0)
    ax.set_title("(b) 13 场赛制安全净空与闭环跟踪精度统计", fontsize=10.5)
    ax.set_ylabel("距离 / cm")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    # (c) 50 场蒙特卡洛变化赛完赛用时分布
    ax = axes_arr[1, 0]
    mc_ok_times = [r["time_s"] for r in mc50_rows if r["status"] == "finish"]
    mc_wins = len(mc_ok_times)
    ax.hist(mc_ok_times, bins=12, color="#2ca02c", alpha=0.80, edgecolor="white")
    ax.axvline(float(np.mean(mc_ok_times)), color="#d62728", ls="--", lw=1.8,
               label=f"均值 = {np.mean(mc_ok_times):.2f} s（最小 {np.min(mc_ok_times):.2f} / 最大 {np.max(mc_ok_times):.2f} s）")
    ax.set_title(f"(c) 50 场蒙特卡洛高难变化赛压测：完赛率 {mc_wins}/50 ({mc_wins*2:.0f}%)", fontsize=10.5)
    ax.set_xlabel("完赛用时 / s")
    ax.set_ylabel("场次频数")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.1, frameon=True)

    # (d) 50 场 × 12 门 = 600 次过门径向偏移直方图（净空安全边界可视化）
    ax = axes_arr[1, 1]
    devs_cm = mc50_all_devs * 100.0
    ax.hist(devs_cm, bins=24, color="#0077b6", alpha=0.82, edgecolor="white", label=f"全部 {len(devs_cm)} 次过门径向偏移")
    ax.axvline(71.0, color="#d62728", ls="--", lw=2.0, label="裁判净空红线 (71.0 cm)")
    ax.axvline(float(np.max(devs_cm)), color="#ff7f0e", ls="-.", lw=1.8,
               label=f"全部 {len(devs_cm)} 次过门最差偏移 = {np.max(devs_cm):.1f} cm（裕量 {71.0 - np.max(devs_cm):.1f} cm）")
    ax.set_xlim(0, 76.0)
    ax.set_title(f"(d) 50 场蒙特卡洛 {len(devs_cm)} 次真实过门径向偏移分布", fontsize=10.5)
    ax.set_xlabel("过门点距门心径向偏移 / cm")
    ax.set_ylabel("过门次数")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    save_figure(fig, "ch5_fig1_racing_and_montecarlo")

    # 图 2：直道激进提速弯道碰撞反例对比
    (r_aggr, s_aggr), (r_safe, s_safe) = ce_aggr, ce_safe
    gates = s_safe["gates"]
    _, tangents, _ = axes(gates)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # 左图：G1 -> G5 俯视对比（激进提速在直道更快，但在连续弯道失控外漂/碰撞）
    for i in range(5):
        c = gates[i, :3]
        tv = tangents[i]
        ax1.plot([c[0] - 0.90 * tv[0], c[0] + 0.90 * tv[0]],
                 [c[1] - 0.90 * tv[1], c[1] + 0.90 * tv[1]], color="#1b4965", lw=3.2, zorder=5)
        ax1.text(c[0], c[1] + (1.1 if i != 3 else -1.45), f"G{i+1}", ha="center", fontsize=8.5, fontweight="bold", color="#1b4965")
    m_s = s_safe["times"] <= (s_safe["passes"][4] + 0.8)
    ax1.plot(s_safe["p_true"][m_s, 0], s_safe["p_true"][m_s, 1], color="#0077b6", lw=2.4,
             label=f"动力学自适应优化（12/12 完赛，{r_safe['time_s']:.2f} s）")
    ax1.plot(s_aggr["p_true"][:, 0], s_aggr["p_true"][:, 1], color="#d62728", lw=2.2, ls="--",
             label=f"激进一刀切提速（在 G{r_aggr['passed']+1} 处 {r_aggr['status']} @ {r_aggr['time_s']:.2f} s）")
    ax1.scatter([s_aggr["p_true"][-1, 0]], [s_aggr["p_true"][-1, 1]], color="#d62728", marker="X", s=110, zorder=8, label="失控/碰撞终点")
    ax1.set_title("(a) 直道有效提速进入连续 S 弯引发碰撞的实飞轨迹对比", fontsize=10.5)
    ax1.set_xlabel("$x$ / m")
    ax1.set_ylabel("$y$ / m")
    ax1.set_xlim(-1.0, 27.0)
    ax1.set_ylim(-4.5, 6.5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.0, frameon=True, loc="lower left")

    # 右图：跟踪误差与控制指令限幅对比（揭示物理根因：限幅+内环滞后失稳）
    e_aggr = np.linalg.norm(s_aggr["p_true"] - s_aggr["ref"], axis=1) * 100.0
    e_safe = np.linalg.norm(s_safe["p_true"] - s_safe["ref"], axis=1) * 100.0
    ax2.plot(s_aggr["times"], e_aggr, color="#d62728", lw=2.2, ls="--",
             label=f"激进提速误差（限幅 {s_aggr['sat_pct']:.1f}%，误差失控至 {np.max(e_aggr):.0f} cm）")
    m_s2 = s_safe["times"] <= max(s_aggr["times"][-1] + 2.0, 7.0)
    ax2.plot(s_safe["times"][m_s2], e_safe[m_s2], color="#0077b6", lw=2.3,
             label=f"动力学自适应优化（限幅 {s_safe['sat_pct']:.2f}%，全程 RMSE {s_safe['track_rmse_m']*100:.1f} cm）")
    ax2.axhline(71.0, color="#ff7f0e", ls=":", lw=1.5, label="门框净空极限 (71 cm)")
    ax2.set_title("(b) 弯道碰撞根因：指令饱和叠加 225 ms 姿态滞后导致跟踪崩溃", fontsize=10.5)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("真实三维位置跟踪误差 / cm")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.0, frameon=True, loc="upper left")

    save_figure(fig, "ch5_fig2_overspeed_vs_robust")

    # 图 3：T1 关键赛段速率与逐门切弯/跟踪误差分解
    t1 = race13_stats["T1"]
    fig, axes_arr = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.subplots_adjust(wspace=0.26)

    # 左图：全程三维速率与 12 门精确插值过门时刻标注
    ax = axes_arr[0]
    spd = np.linalg.norm(t1["vel"], axis=1)
    ax.plot(t1["times"], spd, color="#0077b6", lw=2.2, label=f"T1 真实飞行速率（峰值 {np.max(spd):.2f} m/s）")
    for gi, tp in enumerate(t1["passes"]):
        k = min(len(spd) - 1, int(round(tp / TS)))
        col = "#e66101" if gi in (7, 8) else "#2ca02c"
        ax.scatter([tp], [spd[k]], color=col, s=36, zorder=6)
        if gi in (0, 2, 4, 7, 8, 9, 11):
            ax.annotate(f"G{gi+1}\n{tp:.2f}s", xy=(tp, spd[k]), xytext=(tp - 0.35, spd[k] + 0.9),
                        fontsize=7.6, color=col, fontweight="bold")
    ax.axvspan(t1["passes"][1], t1["passes"][4], color="#a6cee3", alpha=0.22, label="G2–G5 连续高低 S 弯")
    ax.axvspan(t1["passes"][7], t1["passes"][8], color="#fdbf6f", alpha=0.28, label="G8–G9 反向双环折返")
    ax.set_ylim(0, np.max(spd) * 1.25)
    ax.set_title("(a) T1 标准赛全程速率曲线与 12 门精确插值过门时刻", fontsize=10.5)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("三维飞行速率 / (m/s)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")

    # 右图：T1 12 扇门逐门实际径向偏移 + 跟踪误差柱状剖析
    ax = axes_arr[1]
    g_ids = np.arange(1, len(t1["pass_devs"]) + 1)
    rad_cm = t1["pass_devs"] * 100.0
    # 计算每个过门时刻相对参考点的实时跟踪误差
    ref_err_cm = [
        float(np.linalg.norm(t1["pass_xyz"][i] - t1["ref"][min(len(t1["ref"]) - 1, int(round(t1["passes"][i] / TS)))]) * 100.0)
        for i in range(len(t1["passes"]))
    ]
    ax.bar(g_ids - 0.18, rad_cm, width=0.36, color="#0077b6", label="实际过门距门心偏移（含主动切弯）")
    ax.bar(g_ids + 0.18, ref_err_cm, width=0.36, color="#2ca02c", label="过门时刻闭环跟踪误差（实飞 vs 参考）")
    ax.axhline(71.0, color="#d62728", ls="--", lw=1.5, label="净空上限 (71.0 cm)")
    ax.set_xticks(g_ids)
    ax.set_xticklabels([f"G{i}" for i in g_ids], fontsize=8.5)
    ax.set_ylim(0, 78.0)
    ax.set_title("(b) T1 逐门过门精度剖析：主动切弯量 vs 厘米级跟踪误差", fontsize=10.5)
    ax.set_xlabel("赛门编号")
    ax.set_ylabel("距离 / cm")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    save_figure(fig, "ch5_fig3_key_segment_analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", help="读取 results/ 真实正式赛日志生成第五章报告图表与表格")
    args = ap.parse_args()

    nom = np.asarray(json.loads((ROOT / "config" / "map.json").read_text("utf-8")), float)
    base_param = json.loads((ROOT / "config" / "parameters.yaml").read_text("utf-8"))

    # 1. 加载正式赛 OR 运行模拟 13 场赛制 (T1~T3 + R01~R10)
    race13_stats = {}
    if args.official:
        res_dir = ROOT / "results"
        if not (res_dir / "summary.json").exists():
            sys.exit("未找到 results/summary.json，请先运行 python run.py official")
        summ = json.loads((res_dir / "summary.json").read_text("utf-8"))
        race13_rows = summ["runs"]
        run_id_str = summ["run_id"]
        for r in race13_rows:
            race13_stats[r["name"]] = extract_traj_stats(res_dir / "trajectories" / f"{r['name']}.npz")
        print(f"=== 1. 已加载正式赛批次 {run_id_str}（13 场） ===")
    else:
        sim13_dir = OUT_DIR / "sim_official_13"
        sim13_dir.mkdir(exist_ok=True)
        rng13 = np.random.default_rng(202601)
        race13_rows = []
        run_id_str = "SIM-13-PREVIEW"
        print("=== 1. 运行模拟 13 场正式赛制（T1~T3 标准赛 + R01~R10 变化赛） ===")
        for idx in range(1, 4):
            name = f"T{idx}"
            row = fly(name, 100 + idx, nom, nom, base_param, sim13_dir)
            race13_rows.append(row)
            race13_stats[name] = extract_traj_stats(sim13_dir / f"{name}.npz")
        for idx in range(1, 11):
            name = f"R{idx:02d}"
            g_var = generate_variation_map(nom, rng13)
            wind_v = float(rng13.choice([0.25, 0.35, 0.45, 0.55]))
            row = fly(name, 200 + idx, g_var, nom, {**base_param, "noise": [0.04, 0.10, wind_v]}, sim13_dir)
            race13_rows.append(row)
            race13_stats[name] = extract_traj_stats(sim13_dir / f"{name}.npz")

    stat13 = statistics("P1", race13_rows)
    print("  13 场赛制统计:", stat13)
    for r in race13_rows:
        st = race13_stats[r["name"]]
        print(
            f"    {r['name']:4s} | {r['status']:7s} | {r['passed']:2d}/12 | 用时={r['time_s']:7.3f} s | "
            f"RMSE={st['track_rmse_m']*100:5.2f} cm | 最大过门偏移={st['max_pass_dev_m']*100:5.1f} cm | 限幅={st['sat_pct']:4.2f}%"
        )

    # 2. 50 场随机变化赛蒙特卡洛压力测试
    print("\n=== 2. 50 场高难蒙特卡洛变化赛压力测试（自主设计优化内容） ===")
    mc_dir = OUT_DIR / "mc50"
    mc_dir.mkdir(exist_ok=True)
    rng_mc = np.random.default_rng(202650)
    mc50_rows = []
    all_devs = []
    for i in range(50):
        name = f"MC{i+1:02d}"
        g_var = generate_variation_map(nom, rng_mc)
        sig_y = float(rng_mc.choice([0.04, 0.05, 0.07]))
        loss = float(rng_mc.choice([0.10, 0.12, 0.15]))
        wind = float(rng_mc.choice([0.25, 0.35, 0.45, 0.55]))
        row = fly(name, 5000 + i, g_var, nom, {**base_param, "noise": [sig_y, loss, wind]}, mc_dir)
        st = extract_traj_stats(mc_dir / f"{name}.npz")
        mc50_rows.append({
            **row,
            "sigma_y": sig_y,
            "loss": loss,
            "wind": wind,
            "track_rmse_m": round(st["track_rmse_m"], 5),
            "max_pass_dev_m": round(st["max_pass_dev_m"], 4) if np.isfinite(st["max_pass_dev_m"]) else None,
        })
        if len(st["pass_devs"]):
            all_devs.append(st["pass_devs"])
    mc50_all_devs = np.concatenate(all_devs) if all_devs else np.array([])
    mc_wins = sum(r["status"] == "finish" for r in mc50_rows)
    mc_times = [r["time_s"] for r in mc50_rows if r["status"] == "finish"]
    mc_summary = {
        "total_runs": 50,
        "finishes": mc_wins,
        "finish_rate_pct": round(mc_wins / 50.0 * 100.0, 2),
        "avg_time_s": round(float(np.mean(mc_times)), 3) if mc_times else None,
        "min_time_s": round(float(np.min(mc_times)), 3) if mc_times else None,
        "max_time_s": round(float(np.max(mc_times)), 3) if mc_times else None,
        "total_gates_passed": int(len(mc50_all_devs)),
        "mean_pass_dev_m": round(float(np.mean(mc50_all_devs)), 4),
        "p95_pass_dev_m": round(float(np.percentile(mc50_all_devs, 95)), 4),
        "max_pass_dev_m": round(float(np.max(mc50_all_devs)), 4),
        "worst_clear_margin_m": round(float(0.71 - np.max(mc50_all_devs)), 4),
    }
    print("  50 场蒙特卡洛汇总:", json.dumps(mc_summary, indent=2, ensure_ascii=False))

    # 3. 任务书 5.1 节思考题反例实验
    print("\n=== 3. 任务书 5.1 节反例：盲目直道提速在连续弯道触发碰撞 ===")
    ce_aggr, ce_safe = run_overspeed_counterexample(nom, base_param)
    print(f"  激进方案: status={ce_aggr[0]['status']}, passed={ce_aggr[0]['passed']}/12, time={ce_aggr[0]['time_s']:.3f}s, "
          f"G1={ce_aggr[1]['passes'][0] if len(ce_aggr[1]['passes'])>0 else None}, sat={ce_aggr[1]['sat_pct']:.2f}%")
    print(f"  优化方案: status={ce_safe[0]['status']}, passed={ce_safe[0]['passed']}/12, time={ce_safe[0]['time_s']:.3f}s, "
          f"G1={ce_safe[1]['passes'][0]:.3f}s, sat={ce_safe[1]['sat_pct']:.2f}%")

    # 4. 关键赛段剖析（表 5-1）
    print("\n=== 4. 关键赛段飞行记录（报告表 5-1） ===")
    table_5_1 = extract_key_segment_table(race13_stats["T1"], "T1")
    for tr_row in table_5_1:
        print(f"  {tr_row['run_gate']:8s} | {tr_row['stage']:6s} | t={tr_row['time_s']:7.4f} s | {tr_row['observation']}")

    # 保存表格和汇总 JSON
    with (OUT_DIR / "table_5_1_segments.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_5_1[0].keys()))
        w.writeheader()
        w.writerows(table_5_1)

    with (OUT_DIR / "race13_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        rows_out = []
        for r in race13_rows:
            st = race13_stats[r["name"]]
            rows_out.append({
                "name": r["name"],
                "status": r["status"],
                "passed": r["passed"],
                "time_s": r["time_s"],
                "track_rmse_m": round(st["track_rmse_m"], 5),
                "max_pass_dev_m": round(st["max_pass_dev_m"], 4),
                "min_clear_margin_m": round(st["min_clear_margin_m"], 4),
                "max_speed_mps": round(st["max_speed_mps"], 2),
                "sat_pct": round(st["sat_pct"], 2),
            })
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    summary = {
        "is_official": bool(args.official),
        "run_id": run_id_str,
        "race13_statistics": stat13,
        "race13_details": rows_out,
        "mc50_summary": mc_summary,
        "counterexample_aggr": {
            "row": ce_aggr[0],
            "passes": ce_aggr[1]["passes"].tolist(),
            "sat_pct": round(ce_aggr[1]["sat_pct"], 2),
            "track_max_m": round(ce_aggr[1]["track_max_m"], 4),
        },
        "counterexample_opt": {
            "row": ce_safe[0],
            "passes": ce_safe[1]["passes"].tolist(),
            "sat_pct": round(ce_safe[1]["sat_pct"], 2),
            "track_rmse_m": round(ce_safe[1]["track_rmse_m"], 4),
        },
        "table_5_1": table_5_1,
    }
    (OUT_DIR / "ch5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")

    # 绘图
    plot_ch5_figures(race13_rows, race13_stats, mc50_rows, mc50_all_devs, ce_aggr, ce_safe, args.official, run_id_str)
    print(f"\n第五章图表已保存至: {FIG_DIR}")
    print(f"第五章数据已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
