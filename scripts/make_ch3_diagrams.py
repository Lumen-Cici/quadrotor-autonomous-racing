"""绘制第三章 Min-Jerk 轨迹规划流程图（PNG + SVG）。"""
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


def draw_box(ax, cx, cy, w, h, text, fontsize=9.1, lw=1.1, rounding=0.08):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor="white",
        edgecolor="black",
        linewidth=lw,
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
        linespacing=1.42,
        zorder=4,
    )


def draw_diamond(ax, cx, cy, w, h, text, fontsize=8.7, lw=1.1):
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
        linespacing=1.32,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, lw=1.08):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color="black",
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(arr)


def make_planning_flowchart():
    """图 3-3：全局 Min-Jerk 切弯、三维避框与时间优化流程图。"""
    fig, ax = plt.subplots(figsize=(10.4, 7.6), dpi=300)
    ax.set_xlim(0.0, 10.4)
    ax.set_ylim(-0.35, 7.65)
    ax.axis("off")

    cx = 3.70
    bw = 6.75

    # 1. 输入赛门门表
    draw_box(
        ax, cx, 7.18, bw, 0.68,
        "输入本场 12 道赛门精确门表（门心 $\\mathbf{c}_i$、偏航 $\\psi_i$、仰角 $\\theta_{g,i}$）\n"
        "构建各赛门局部右手正交标架 $(\\mathbf{n}_i,\\,\\mathbf{t}_i,\\,\\mathbf{u}_i)$ 与有效净空 $r_{\\mathrm{clr}} = 0.71\\,\\mathrm{m}$",
        fontsize=8.9, lw=1.18,
    )
    draw_arrow(ax, cx, 6.82, cx, 6.54)

    # 2. 安全净空走廊自动切弯
    draw_box(
        ax, cx, 6.14, bw, 0.72,
        "安全净空走廊内自动切弯（Apex Cutting）\n"
        "在 $\\alpha_i^2 + \\beta_i^2 \\leq r_{\\mathrm{off}}^2 \\leq (0.71 - \\delta)^2$ 内沿弯道内侧角平分线计算过门点 $\\mathbf{p}_i^*$",
        fontsize=8.9,
    )
    draw_arrow(ax, cx, 5.76, cx, 5.48)

    # 3. 反向双环拓扑检测与穿出段
    draw_box(
        ax, cx, 5.08, bw, 0.72,
        "自适应几何拓扑解析与航点构造\n"
        "检测反向双环（$\\mathbf{n}_{i-1}^{\\mathrm{T}}\\mathbf{n}_i < -0.25$）插入外扩过渡点，G12 后追加穿出减速段",
        fontsize=8.9,
    )
    draw_arrow(ax, cx, 4.70, cx, 4.42)

    # 4. 闭式 QP 全局 Min-Jerk 求解
    draw_box(
        ax, cx, 4.00, bw, 0.76,
        "全局最小加加速度（Minimum-Jerk）闭式二次规划求解\n"
        "归一化组装海森阵 $\\mathbf{H}_{\\mathrm{global}}$，线性求解自由节点导数 $\\mathbf{d}_P^* = -\\mathbf{R}_{PP}^{-1}\\mathbf{R}_{PF}\\mathbf{d}_F$",
        fontsize=8.9,
    )
    draw_arrow(ax, cx, 3.60, cx, 3.32)

    # 5. 耦合总时间坐标下降优化
    draw_box(
        ax, cx, 2.90, bw, 0.76,
        "耦合总时间坐标下降优化（Coupled Coordinate Descent）\n"
        "单段缩放 + 相邻两段耦合交换，协同校核加速度、Jerk 与内环滞后前馈裕量 $\\mathbf{a} + \\tau_a\\mathbf{j}$",
        fontsize=8.9,
    )
    draw_arrow(ax, cx, 2.50, cx, 2.20)

    # 6. 安全与几何约束校核菱形
    draw_diamond(
        ax, cx, 1.66, 5.40, 1.00,
        "通过全量三维安全校核？\n"
        "（非相邻禁入圆盘避让、离地净空、正向速度锥）",
        fontsize=8.6,
    )

    # 右侧“否”分支 -> 自动安全修复并反馈回步骤 4
    ax.plot([6.40, 8.68], [1.66, 1.66], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 8.68, 1.66, 8.68, 2.58)
    ax.text(7.45, 1.72, "否（最多 10 轮）", ha="center", va="bottom", fontsize=8.4)

    draw_box(
        ax, 8.68, 3.32, 2.90, 1.42,
        "自动三维安全修复\n"
        "• 非相邻门实心盘避让插点\n"
        "• 过门正向速度锥/直穿约束\n"
        "• 低空下潜离地抬高修正",
        fontsize=8.4,
    )
    ax.plot([8.68, 8.68], [4.05, 4.18], color="black", lw=1.08, zorder=2)
    ax.plot([8.68, 8.68, 7.12], [4.05, 4.18, 4.18], color="black", lw=1.08, zorder=2)
    # 更干净的反馈折线：从修复框顶部回到步骤 4 右侧 (3.70 + 6.75/2 = 7.075)
    for ln in list(ax.lines)[-2:]:
        ln.remove()
    ax.plot([8.68, 8.68], [4.05, 4.24], color="black", lw=1.08, zorder=2)
    ax.plot([8.68, 7.22], [4.24, 4.24], color="black", lw=1.08, zorder=2)
    draw_arrow(ax, 7.30, 4.24, 7.10, 4.24)

    # 向下“是”分支 -> 最终输出
    draw_arrow(ax, cx, 1.16, cx, 0.72)
    ax.text(cx + 0.18, 0.94, "是", ha="left", va="center", fontsize=8.8)

    draw_box(
        ax, 5.15, 0.28, 9.65, 0.76,
        "最终单段限幅保底校验并输出 $C^2$ 连续分段多项式轨迹（含 0～4 阶导数查询）\n"
        "为第 4 章离散最优控制与逆动力学前馈提供实时参考 $(\\mathbf{p}_r,\\,\\mathbf{v}_r,\\,\\mathbf{a}_r,\\,\\mathbf{j}_r,\\,\\mathbf{s}_r)$",
        fontsize=9.0, lw=1.18,
    )

    plt.tight_layout(pad=0.16)
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"ch3_fig0_planning_flowchart.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_planning_flowchart()
    print("第三章黑白流程图已生成至:", FIG_DIR)
