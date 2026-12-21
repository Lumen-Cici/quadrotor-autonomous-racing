"""绘制第四章 LQR/LQT 复合闭环控制架构框图（PNG + SVG）。"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimSun", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def draw_box(ax, cx, cy, w, h, text, fontsize=8.8, lw=1.12, ls="-", rounding=0.08):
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
        color="black",
        linespacing=1.38,
        zorder=4,
    )


def draw_sum(ax, cx, cy, r=0.22):
    circ = Circle((cx, cy), r, facecolor="white", edgecolor="black", linewidth=1.15, zorder=4)
    ax.add_patch(circ)
    ax.text(cx, cy, r"$\Sigma$", ha="center", va="center", fontsize=10.5, color="black", zorder=5)


def draw_arrow(ax, x1, y1, x2, y2, lw=1.08, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.0",
        color="black",
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


def make_control_block_diagram():
    """图 4-3：LQR/LQT 叠加逆动力学与 DOB 前馈控制框图。"""
    fig, ax = plt.subplots(figsize=(12.6, 6.55), dpi=300)
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.0, 6.55)
    ax.axis("off")

    # 50 Hz 离散外环虚线边界（置于最底层，留足底部标注留白）
    outer_frame = FancyBboxPatch(
        (2.85, 0.22), 7.25, 6.08,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="none", edgecolor="#555555", linewidth=0.95, linestyle=":", zorder=1,
    )
    ax.add_patch(outer_frame)
    ax.text(
        3.02, 0.34,
        "50 Hz 离散外环状态估计与最优控制（$T_s = 0.02\\,\\mathrm{s}$）",
        fontsize=8.2, color="#222222", ha="left", va="bottom", zorder=2,
    )

    # 1. 左侧：Min-Jerk 参考轨迹发生器
    draw_box(
        ax, 1.12, 3.92, 2.04, 1.18,
        "全局 Min-Jerk\n参考轨迹发生器\n$(\\mathbf{p}_r, \\mathbf{v}_r, \\mathbf{a}_r, \\mathbf{j}_r, \\mathbf{s}_r)$",
        fontsize=8.5, lw=1.18,
    )

    # 2. 上支路：二阶姿态内环逆动力学前馈
    draw_box(
        ax, 5.18, 5.58, 3.70, 0.98,
        "姿态内环逆动力学前馈（仅水平轴）\n"
        "$\\mathbf{u}_{\\mathrm{ff},xy} = \\mathbf{a}_{r,xy} + k_j\\mathbf{j}_{r,xy} + k_s\\mathbf{s}_{r,xy}$\n"
        "$u_{\\mathrm{ff},z} = a_{r,z}$（$k_j=0.19\\,\\mathrm{s},\\, k_s=0.012\\,\\mathrm{s}^2$）",
        fontsize=8.2, lw=1.08,
    )

    # 3. 中支路：误差求和点 + 离散 LQR / LQT 状态反馈
    draw_sum(ax, 3.32, 3.92, r=0.22)
    ax.text(2.96, 4.12, r"$-$", fontsize=10.2, ha="center", va="center", color="black")
    ax.text(3.52, 3.55, r"$+$", fontsize=10.0, ha="center", va="center", color="black")

    draw_box(
        ax, 5.45, 3.92, 2.72, 1.02,
        "离散 LQR / LQT 状态反馈\n"
        "$\\delta\\mathbf{u}_{\\mathrm{fb}} = -\\mathbf{K}_p\\mathbf{e}_p - \\mathbf{K}_v\\mathbf{e}_v$\n"
        "横/竖非对称 Bryson 权阵",
        fontsize=8.3, lw=1.12,
    )

    # 4. 复合指令求和点
    draw_sum(ax, 7.62, 3.92, r=0.22)
    ax.text(7.84, 4.24, r"$+$", fontsize=9.8, ha="center", va="center", color="black")
    ax.text(7.28, 4.14, r"$+$", fontsize=9.8, ha="center", va="center", color="black")
    ax.text(7.84, 3.55, r"$+$", fontsize=9.8, ha="center", va="center", color="black")

    # 5. 外环饱和限幅 + 250 Hz 内环与 MuJoCo 6-DOF 物理对象
    draw_box(
        ax, 9.08, 3.92, 1.82, 1.02,
        "外环指令饱和限幅\n$|u_x|,|u_y|\\leq 7$\n$u_z\\in[-5,7]\\,\\mathrm{m/s^2}$",
        fontsize=8.1, lw=1.12,
    )

    draw_box(
        ax, 11.48, 3.92, 1.84, 1.34,
        "250 Hz SO(3)\n姿态内环与\nMuJoCo 六自由度\n刚体物理对象",
        fontsize=8.2, lw=1.20,
    )

    # 外部未知风扰注入
    draw_box(
        ax, 11.48, 5.74, 1.72, 0.58,
        "未知气动风扰\n$\\mathbf{d}(t)$",
        fontsize=8.2, lw=1.02, ls="--",
    )
    draw_arrow(ax, 11.48, 5.43, 11.48, 4.62)

    # 6. 底部反馈支路：多速率传感器 -> 九维 DOB-KF -> DOB 前馈 & 状态反馈
    draw_box(
        ax, 11.20, 1.30, 2.38, 0.98,
        "异步多速率传感器\n25 Hz 含噪/丢测位置 $\\mathbf{y}_k$\n50 Hz 实测净加速度 $\\mathbf{a}_{\\mathrm{meas}}$",
        fontsize=8.0, lw=1.08,
    )

    draw_box(
        ax, 6.72, 1.30, 3.12, 1.04,
        "九维增广状态扰动观测器 DOB-KF\n"
        "在线新息自适应 $\\hat{\\mathbf{R}}_k$ + Joseph 更新\n"
        "输出估计状态 $(\\hat{\\mathbf{p}}_k,\\hat{\\mathbf{v}}_k)$ 与风扰 $\\hat{\\mathbf{d}}_k$",
        fontsize=8.1, lw=1.15,
    )

    draw_box(
        ax, 7.62, 2.74, 2.40, 0.64,
        "风扰前馈对消（DOB）\n$\\mathbf{u}_{\\mathrm{dob}} = -\\gamma_{\\mathrm{dob}}\\mathrm{clip}(\\hat{\\mathbf{d}}_k,\\pm 1.2)$",
        fontsize=8.0, lw=1.05,
    )

    # 连线与信号标注
    # 参考发生器 -> 中间求和点 (x_k^ref)
    draw_arrow(ax, 2.16, 3.92, 3.08, 3.92)
    ax.text(2.58, 3.74, "$\\mathbf{x}_k^{\\mathrm{ref}}$", fontsize=8.4, ha="center", va="top")

    # 参考发生器 -> 上支路逆前馈 (a_r, j_r, s_r)
    ax.plot([2.42, 2.42], [3.92, 5.58], color="black", lw=1.08, zorder=3)
    draw_arrow(ax, 2.42, 5.58, 3.31, 5.58)
    ax.text(2.42, 5.74, "$\\mathbf{a}_r, \\mathbf{j}_r, \\mathbf{s}_r$", fontsize=8.3, ha="center", va="bottom")

    # 逆前馈 -> 复合求和点
    ax.plot([7.05, 7.62], [5.58, 5.58], color="black", lw=1.08, zorder=3)
    draw_arrow(ax, 7.62, 5.58, 7.62, 4.16)
    ax.text(7.78, 4.92, "$\\mathbf{u}_{\\mathrm{ff}}$", fontsize=8.6, ha="left", va="center")

    # 误差求和点 -> LQR/LQT
    draw_arrow(ax, 3.56, 3.92, 4.07, 3.92)
    ax.text(3.81, 4.09, "$\\mathbf{e}_k$", fontsize=8.5, ha="center", va="bottom")

    # LQR/LQT -> 复合求和点
    draw_arrow(ax, 6.83, 3.92, 7.38, 3.92)
    ax.text(7.06, 3.72, "$\\delta\\mathbf{u}_{\\mathrm{fb}}$", fontsize=8.3, ha="center", va="top")

    # 复合求和点 -> 限幅 -> 物理对象
    draw_arrow(ax, 7.86, 3.92, 8.15, 3.92)
    draw_arrow(ax, 10.01, 3.92, 10.54, 3.92)
    ax.text(10.30, 4.10, "$\\mathbf{u}_k$", fontsize=8.6, ha="center", va="bottom")

    # 物理对象 -> 传感器
    ax.plot([11.98, 11.98], [3.23, 1.81], color="black", lw=1.08, zorder=3)
    draw_arrow(ax, 11.98, 2.05, 11.98, 1.81)
    ax.text(12.08, 2.55, "真实状态\n$\\mathbf{p},\\mathbf{v},\\mathbf{a}$", fontsize=8.0, ha="left", va="center")

    # 传感器 -> DOB-KF
    draw_arrow(ax, 9.99, 1.30, 8.30, 1.30)
    ax.text(9.15, 1.44, "$\\mathbf{y}_k,\\,\\mathbf{a}_{\\mathrm{meas}}$", fontsize=8.0, ha="center", va="bottom")

    # 外环指令 u_{k-1} 虚线引入 DOB-KF（在 DOB 框下方净空通道水平走线）
    ax.plot([10.30, 10.30], [3.92, 2.12], color="black", lw=0.95, ls="--", zorder=3)
    ax.plot([10.30, 6.18], [2.12, 2.12], color="black", lw=0.95, ls="--", zorder=3)
    draw_arrow(ax, 6.18, 2.12, 6.18, 1.84, lw=0.95, ls="--")
    ax.text(9.32, 2.22, "上一拍指令 $\\mathbf{u}_{k-1}$", fontsize=7.9, ha="center", va="bottom")

    # DOB-KF -> 风扰前馈对消 -> 复合求和点
    draw_arrow(ax, 7.62, 1.84, 7.62, 2.40)
    ax.text(7.74, 2.02, "$\\hat{\\mathbf{d}}_k$", fontsize=8.5, ha="left", va="center")
    draw_arrow(ax, 7.62, 3.08, 7.62, 3.68)
    ax.text(7.76, 3.32, "$\\mathbf{u}_{\\mathrm{dob}}$", fontsize=8.5, ha="left", va="center")

    # DOB-KF -> 误差求和点 (hat p, hat v)
    ax.plot([5.14, 3.32], [1.30, 1.30], color="black", lw=1.08, zorder=3)
    draw_arrow(ax, 3.32, 1.30, 3.32, 3.68)
    ax.text(4.22, 1.45, "估计状态 $\\hat{\\mathbf{x}}_k = [\\hat{\\mathbf{p}}_k^{\\mathrm{T}},\\, \\hat{\\mathbf{v}}_k^{\\mathrm{T}}]^{\\mathrm{T}}$",
            fontsize=8.1, ha="center", va="bottom")

    for ext in ("png", "svg"):
        out = FIG_DIR / f"ch4_fig0_control_block.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[第四章黑白框图] 已生成: {FIG_DIR / 'ch4_fig0_control_block.png'}")


if __name__ == "__main__":
    make_control_block_diagram()
