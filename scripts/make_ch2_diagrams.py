"""绘制第二章 9D DOB-KF 滤波流程图（PNG + SVG）。"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimSun", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def draw_box(ax, cx, cy, w, h, text, fontsize=9.3, bold=False, lw=1.1, ls="-", rounding=0.08):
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
        linespacing=1.42,
        zorder=4,
    )


def draw_diamond(ax, cx, cy, w, h, text, fontsize=8.9, lw=1.1):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=lw, zorder=3)
    ax.add_patch(poly)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="black",
        linespacing=1.35,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, lw=1.08):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color="black",
        linewidth=lw,
        mutation_scale=1.0,
        zorder=4,
    )
    ax.add_patch(arr)


def make_dob_kf_flowchart():
    """图 2-2：异步多速率 9D DOB-KF 单周期流程图。"""
    fig, ax = plt.subplots(figsize=(10.4, 7.6), dpi=300)
    ax.set_xlim(0.0, 10.4)
    ax.set_ylim(-0.42, 7.62)
    ax.axis("off")

    # 1. 顶部输入
    draw_box(
        ax, 5.00, 7.12, 9.20, 0.72,
        "50 Hz 外环采样周期（第 $k$ 拍，$T_s = 20\\,\\mathrm{ms}$）\n"
        "输入：上一拍指令 $\\mathbf{u}_{k-1}$、50 Hz 实测加速度 $\\mathbf{a}_{\\mathrm{meas}}$、25 Hz 位置观测 $\\mathbf{y}_k$（含约 10% 丢测）",
        fontsize=9.3, lw=1.2,
    )

    # 2. 首帧判断
    draw_arrow(ax, 5.00, 6.74, 5.00, 6.42)
    draw_diamond(ax, 5.00, 6.06, 2.70, 0.72, "首帧 $k = 0$ ？", fontsize=9.2)

    # 首帧 Yes -> 右侧初始化分支
    ax.plot([6.35, 8.20], [6.06, 6.06], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 8.20, 6.06, 8.20, 5.64)
    ax.text(7.25, 6.13, "是", ha="center", va="bottom", fontsize=8.8)

    draw_box(
        ax, 8.20, 5.10, 3.55, 1.00,
        "首帧初始化\n"
        "若 $\\mathbf{y}_0$ 有效：$\\hat{\\mathbf{p}}_0=\\mathbf{y}_0,\\,\\hat{\\mathbf{v}}_0=\\mathbf{0},\\,\\hat{\\mathbf{d}}_0=\\mathbf{0}$\n"
        "若 $\\mathbf{y}_0$ 缺失：取名义起点与大先验 $\\mathbf{P}_0$",
        fontsize=8.6,
    )
    # 首帧初始化后经右侧绕行汇入最底部输出框右端 (5.00 + 9.20/2 = 9.60)
    ax.plot([8.20, 8.20, 10.12, 10.12], [4.58, 4.28, 4.28, -0.02], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 10.12, -0.02, 9.62, -0.02)

    # 非首帧 No -> 主链 (x = 3.25)
    ax.plot([3.65, 3.25], [6.06, 6.06], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 3.25, 6.06, 3.25, 5.62)
    ax.text(3.45, 6.13, "否", ha="center", va="bottom", fontsize=8.8)

    # 3. 姿态内环名义加速度推演
    draw_box(
        ax, 3.25, 5.20, 5.85, 0.78,
        "姿态内环二阶名义动力学推演（5 个 4 ms 子步）\n"
        "由 $\\mathbf{u}_{k-1}$ 积分得无风名义平均净加速度 $\\mathbf{a}_{\\mathrm{nom}}$（$\\omega_n=8.086\\,\\mathrm{rad/s},\\,\\zeta=0.8562$）",
        fontsize=8.9,
    )

    # 4. 50 Hz 加速度残差校正
    draw_arrow(ax, 3.25, 4.79, 3.25, 4.50)
    draw_box(
        ax, 3.25, 4.09, 5.85, 0.78,
        "50 Hz 加速度残差校正（DOB 扰动观测更新）\n"
        "构造残差 $\\mathbf{z}_d = \\mathbf{a}_{\\mathrm{meas}} - \\mathbf{a}_{\\mathrm{nom}}$，经 $\\mathbf{H}_a$ 与 Joseph 形式更新 9 维状态与 $\\mathbf{P}$",
        fontsize=8.9,
    )

    # 5. 9 维增广状态一步预测
    draw_arrow(ax, 3.25, 3.68, 3.25, 3.39)
    draw_box(
        ax, 3.25, 2.98, 5.85, 0.78,
        "9 维增广状态一步预测（不重复叠加指令与实测加速度）\n"
        "$\\hat{\\mathbf{x}}_{k|k-1} = \\mathbf{A}_9\\hat{\\mathbf{x}} + \\mathbf{B}_9\\mathbf{a}_{\\mathrm{nom}},\\quad "
        "\\mathbf{P}_{k|k-1} = \\mathbf{A}_9\\mathbf{P}\\mathbf{A}_9^{\\mathrm{T}} + \\mathbf{Q}_9$",
        fontsize=8.9,
    )

    # 6. 25 Hz 位置观测有效判断（居中 x = 4.95）
    ax.plot([3.25, 3.25, 4.95], [2.57, 2.40, 2.40], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 4.95, 2.40, 4.95, 2.25)
    draw_diamond(ax, 4.95, 1.82, 4.35, 0.86, "收到有效位置观测 $\\mathbf{y}_k$ ？\n（25 Hz 偶数拍且未丢测）", fontsize=8.7)

    # 左支：有效观测 -> Joseph 校正 + 自适应 R
    ax.plot([2.775, 2.42], [1.82, 1.82], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 2.42, 1.82, 2.42, 1.44)
    ax.text(2.58, 1.88, "是", ha="center", va="bottom", fontsize=8.8)

    draw_box(
        ax, 2.42, 1.08, 4.30, 0.68,
        "25 Hz 位置校正（Joseph 形式）+ 在线自适应 $R_p$\n"
        "求新息 $\\boldsymbol{\\nu}_k$、增益 $\\mathbf{K}_k$ 与 $\\mathrm{NIS}_k$，指数平滑更新 $\\mathbf{R}_p$",
        fontsize=8.5,
    )

    # 右支：奇数拍或丢测 -> 仅预测
    ax.plot([7.125, 7.50], [1.82, 1.82], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 7.50, 1.82, 7.50, 1.44)
    ax.text(8.15, 1.88, "否（丢测/奇数拍）", ha="center", va="bottom", fontsize=8.4)

    draw_box(
        ax, 7.50, 1.08, 4.25, 0.68,
        "跳过位置校正（仅保留预测均值与协方差）\n"
        "$\\hat{\\mathbf{x}}_{k|k}=\\hat{\\mathbf{x}}_{k|k-1},\\;\\mathbf{P}_{k|k}=\\mathbf{P}_{k|k-1}$（不确定度自然扩张）",
        fontsize=8.5,
    )

    # 两支汇合至底部输出框顶边 (y = -0.02 + 0.68/2 + 0.02 = 0.34)
    ax.plot([2.42, 2.42, 4.95], [0.72, 0.52, 0.52], color="black", lw=1.08, zorder=2)
    ax.plot([7.50, 7.50, 4.95], [0.72, 0.52, 0.52], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 4.95, 0.52, 4.95, 0.34)

    # 底部最终输出
    draw_box(
        ax, 5.00, -0.02, 9.20, 0.68,
        "协方差对称化保障（$\\max|\\mathbf{P}-\\mathbf{P}^{\\mathrm{T}}|<10^{-18}$）并输出实时估计\n"
        "位置与速度 $[\\hat{\\mathbf{p}}_k,\\,\\hat{\\mathbf{v}}_k]$（反馈控制）与三轴外部风扰 $\\hat{\\mathbf{d}}_k$（第 4 章前馈抗扰）",
        fontsize=9.1, lw=1.2,
    )

    plt.tight_layout(pad=0.16)
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"ch2_fig0_dob_kf_flowchart.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_dob_kf_flowchart()
    print("第二章黑白流程图已重新生成至:", FIG_DIR)
