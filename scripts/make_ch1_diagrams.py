"""绘制第一章级联控制架构框图与建模流程图（PNG + SVG）。"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimSun", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def draw_box(ax, cx, cy, w, h, text, fontsize=10.0, bold=False, lw=1.15, ls="-", rounding=0.08):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor="white",
        edgecolor="black",
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="black",
        linespacing=1.48,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, text="", tx=None, ty=None, fontsize=9.0, ha="center", va="bottom", lw=1.1):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color="black",
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(arr)
    if text:
        mx = (x1 + x2) / 2 if tx is None else tx
        my = (y1 + y2) / 2 if ty is None else ty
        ax.text(mx, my, text, ha=ha, va=va, fontsize=fontsize, color="black", zorder=5)


def make_cascade_block_diagram():
    """图 1-2：位置外环—姿态内环级联控制与多速率传感框图。"""
    fig, ax = plt.subplots(figsize=(10.7, 4.4), dpi=300)
    ax.set_xlim(0, 10.7)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    # 外虚线分组框：平台内置底层物理与内环（不可修改）
    inner_grp = FancyBboxPatch(
        (4.15, 1.55),
        6.10,
        2.45,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="white",
        edgecolor="black",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(inner_grp)
    ax.text(7.20, 3.84, "仿真平台内置：姿态内环与 MuJoCo 6-DOF 刚体物理引擎（Δt = 4 ms）",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="black")

    # 顶排主前向链路
    draw_box(ax, 1.45, 2.65, 2.35, 1.15,
             "外环轨迹规划与\n离散最优控制器\n（50 Hz, $T_s=20$ ms）", fontsize=9.8, bold=True)
    draw_box(ax, 5.45, 2.65, 2.25, 1.15,
             "$SO(3)$ 姿态内环 PD\n重力补偿 + 混控分配\n单旋翼限幅 [0, 5.5] N", fontsize=9.5)
    draw_box(ax, 8.85, 2.65, 2.25, 1.15,
             "MuJoCo 6-DOF 刚体\n平动与转动动力学\n（RK4, 5 步/控制周期）", fontsize=9.5)

    # 外部扰动输入箭头
    ax.text(8.85, 3.55, "未知外部风扰 $\\mathbf{d}(t)$", ha="center", va="bottom", fontsize=9.0, color="black")
    draw_arrow(ax, 8.85, 3.53, 8.85, 3.25)

    # 主链箭头
    draw_arrow(ax, 2.65, 2.65, 4.30, 2.65,
               text="期望净加速度 $\\mathbf{u}_k$\n(ZOH 保持与限幅)", tx=3.47, ty=2.76, fontsize=8.8, va="bottom")
    draw_arrow(ax, 6.60, 2.65, 7.70, 2.65,
               text="4 旋翼推力\n$f_1\\sim f_4$", tx=7.15, ty=2.76, fontsize=8.8, va="bottom")

    # 底部传感反馈链路
    draw_box(ax, 7.15, 0.72, 3.55, 0.88,
             "多速率含噪传感模型\n25 Hz 位置测量 $\\mathbf{y}_k$（含约 10% 丢测）\n50 Hz 世界系平均净加速度 $\\mathbf{a}_{\\mathrm{meas}}$",
             fontsize=9.2)
    draw_box(ax, 2.15, 0.72, 3.15, 0.88,
             "离散状态估计器（第二章）\n6 维 KF / 9 维增广 DOB-KF\n输出 $\\hat{\\mathbf{p}}_k,\\,\\hat{\\mathbf{v}}_k,\\,\\hat{\\mathbf{d}}_k$",
             fontsize=9.2)

    # 反馈连线（折线，清晰走虚线框外侧）
    # MuJoCo -> 传感器
    ax.plot([9.98, 10.42, 10.42, 9.00], [2.65, 2.65, 0.72, 0.72], color="black", lw=1.1, zorder=2)
    draw_arrow(ax, 9.15, 0.72, 8.95, 0.72)
    ax.text(10.34, 1.18, "真实位姿\n$\\mathbf{p},\\mathbf{v},\\mathbf{R}$", ha="right", va="center",
            fontsize=8.5, color="black", bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    # 传感器 -> 状态估计器
    draw_arrow(ax, 5.35, 0.72, 3.75, 0.72, text="观测值", tx=4.55, ty=0.80, fontsize=8.8, va="bottom")

    # 状态估计器 -> 外环控制器（简洁垂直上箭头）
    draw_arrow(ax, 1.45, 1.18, 1.45, 2.05, text="状态反馈\n$\\hat{\\mathbf{x}}_k,\\,\\hat{\\mathbf{d}}_k$",
               tx=1.58, ty=1.60, fontsize=8.8, ha="left", va="center")

    plt.tight_layout(pad=0.25)
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"ch1_fig0a_cascade_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_modeling_flowchart():
    """图 1-3：第一章建模、内环辨识与开环验证流程图。"""
    fig, ax = plt.subplots(figsize=(9.2, 6.1), dpi=300)
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    steps = [
        ("给定平台物理参数（$m=1.0\\,\\mathrm{kg},\\,g=9.81\\,\\mathrm{m/s^2},\\,T_s=20\\,\\mathrm{ms}$）\n与十二环赛门几何约束（净半径 $r=0.90\\,\\mathrm{m}$，有效净空 $0.71\\,\\mathrm{m}$）", 5.62, 0.64),
        ("建立四旋翼六自由度牛顿-欧拉连续动力学模型\n推导横向加速保高总推力非线性关系 $F = m\\sqrt{g^2 + a_{xy}^2}$", 4.72, 0.68),
        ("外环零阶保持（ZOH）精确积分离散化\n得到六维状态空间模型 $\\mathbf{x}_{k+1} = \\mathbf{A}\\mathbf{x}_k + \\mathbf{B}\\mathbf{u}_k + \\mathbf{w}_k$ 与观测阵 $\\mathbf{H}$", 3.82, 0.64),
        ("可控性与可观性严格校验\n显式求解 $\\mathcal{C}_{1\\mathrm{D}},\\,\\mathcal{O}_{1\\mathrm{D}}$ 行列式与秩（单轴满秩 2，六维满秩 6）", 2.94, 0.62),
        ("姿态内环阶跃响应辨识与推力-力矩耦合饱和包络分析（自主设计优化内容）\n辨识二阶特性（$\\omega_n=8.086\\,\\mathrm{rad/s},\\,\\zeta=0.8562,\\,\\tau_a=0.2253\\,\\mathrm{s}$）与单旋翼 [0, 5.5] N 边界", 2.04, 0.68),
        ("MuJoCo 无碰撞 2.0 s 开环对比与多采样周期分析\n悬停 / 0.25 N 风扰 / $u_x=3,7\\,\\mathrm{m/s^2}$ 加速 / $T_s \\in \\{20,40,100,200\\}\\,\\mathrm{ms}$", 1.14, 0.64),
        ("输出验证后的离散对象模型、内环滞后参数与推力安全裕量\n为第 2 章状态估计、第 3 章轨迹规划与第 4 章最优控制提供物理依据", 0.32, 0.56),
    ]

    cx = 4.60
    w = 8.60
    for idx, (txt, cy, h) in enumerate(steps):
        is_opt = "自主设计优化内容" in txt
        draw_box(ax, cx, cy, w, h, txt, fontsize=9.5, bold=False, lw=1.2 if is_opt else 1.05,
                 ls="-", rounding=0.09)
        if idx < len(steps) - 1:
            next_cy, next_h = steps[idx + 1][1], steps[idx + 1][2]
            draw_arrow(ax, cx, cy - h / 2 - 0.02, cx, next_cy + next_h / 2 + 0.03, lw=1.1)

    plt.tight_layout(pad=0.15)
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"ch1_fig0b_modeling_flowchart.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_cascade_block_diagram()
    make_modeling_flowchart()
    print("第一章黑白架构图与流程图已生成至:", FIG_DIR)
