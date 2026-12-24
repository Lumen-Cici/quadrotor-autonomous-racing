<div align="center">

<h1>Quadrotor Autonomous Racing: Discrete State Estimation, Trajectory Planning &amp; Optimal Control</h1>

<p>
  <a href="https://github.com/Lumen-Cici/quadrotor-autonomous-racing/actions/workflows/ci.yml"><img src="https://github.com/Lumen-Cici/quadrotor-autonomous-racing/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://mujoco.org/"><img src="https://img.shields.io/badge/Simulator-MuJoCo%204.0-EA580C" alt="MuJoCo 4.0"/></a>
  <img src="https://img.shields.io/badge/Official%20Race-13%2F13%20(100%25)-22C55E" alt="13/13 Finish"/>
  <img src="https://img.shields.io/badge/Monte%20Carlo-49%2F50%20(98%25)-10B981" alt="49/50 Monte Carlo"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B" alt="MIT License"/></a>
  <a href="https://github.com/Lumen-Cici/quadrotor-autonomous-racing/stargazers"><img src="https://img.shields.io/github/stars/Lumen-Cici/quadrotor-autonomous-racing?style=flat&color=38BDF8" alt="GitHub Stars"/></a>
</p>

<p>
  <b>简体中文</b> · <a href="./README_EN.md">English</a> · <a href="./CHANGELOG.md">更新日志</a> · <a href="https://github.com/Lumen-Cici/quadrotor-neural-wind-control">续作 Part 2：随机风场神经网络抗扰竞速</a>
</p>

</div>

基于 **MuJoCo 6-DOF 刚体物理引擎** 与纯 **NumPy** 实现的四旋翼无人机三维自主竞速全链路控制系统，覆盖 **离散动力学建模与内环辨识 → 多速率 9 维扰动观测卡尔曼滤波（DOB-KF）→ 全局 Minimum-Jerk 切弯避框规划 → 离散 LQR 叠加逆动力学与风扰前馈复合控制**。

<p align="center">
  <img src="figures/ch1_fig0_arena_overview.png" width="96%" alt="MuJoCo 十二环三维竞速赛道全景与穿门净空近景"/>
</p>

---

## 核心特性与实测表现

| 模块 | 核心算法（纯 NumPy 在线运行） | 关键实测指标 |
|---|---|---|
| **建模与辨识** | 6-DOF 刚体动力学 + ZOH 离散状态空间 + $SO(3)$ 姿态内环二阶滞后辨识 + 单旋翼推力—力矩耦合包络 | 辨识出姿态内环 $\omega_n = 8.086\,\mathrm{rad/s}$、$\zeta = 0.8562$、等效滞后 $\tau_a = 0.2253\,\mathrm{s}$；补入滞后后直线加速开环峰值误差降幅 **95.4%–95.8%** |
| **状态估计** | 25 Hz 含噪丢测位置 + 50 Hz 实测加速度异步融合 + Joseph 形式 **9 维增广状态 DOB-KF** + 新息自适应噪声估计 | 常规位置 RMSE 降至 **2.14–2.26 cm**（降幅 **69.2%**），稳健扛住 **160 ms** 连续丢测；未知强风高噪下 **1.5 s** 内自动辨识噪声、NIS 均值从 **14.73** 恢复至 **3.06**，在线估计三轴风扰 |
| **轨迹规划** | 闭式二次规划全局 **Minimum-Jerk** + 安全走廊自动切弯 + 非相邻门实心圆盘 **3D 避框** + 耦合总时间坐标下降优化 | 自动识别并平滑绕飞 `G8→G9` 反向双环、排除 `G5→G6` 擦碰 `G11` 顶框隐患；规划完赛用时相对基准五次方案缩短 **39.1%**，3D 环净空达 **+38.37 cm** |
| **最优控制** | 横/竖非对称 Bryson 权重离散 **LQR / LQT** + 四阶耦合内环失稳边界分析 + **二阶内环逆动力学前馈** + **DOB 风扰对消** | 常规闭环全程跟踪 RMSE 从 **57.66 cm** 压至 **6.30 cm**（降幅 **89.1%**），指令限幅占比从 **34.48%** 降至 **7.67%**；0.60 N 强风下开启 DOB 误差再降 **44.1%** |
| **综合竞速与压测** | 统一代码与参数全流程在线闭环（动态门表自适应重规划） | 13 场赛制测试 **13/13（100%）零碰撞完赛**（标准赛最快 **15.229 s**，变化赛 10/10 均时 **14.686 s**、峰值速率 **11.00 m/s**）；额外 **50 场**高难随机变化赛蒙特卡洛压测 **49/50（98.0%）完赛**，593 次过门最差净空裕量仍达 **28.37 cm** |

---

## 系统控制架构

<p align="center">
  <img src="figures/ch4_fig0_control_block.png" width="96%" alt="离散 LQR/LQT 与逆动力学/DOB 复合前馈闭环控制架构框图"/>
</p>

1. **多速率状态估计（`src/estimator.py`）**：外环以 50 Hz（$T_s = 20\,\mathrm{ms}$）运行，底层 MuJoCo 物理步长 $4\,\mathrm{ms}$（250 Hz）。内置姿态内环二阶名义推演模型，利用 `50 Hz` 实测加速度与名义加速度残差实时观测三轴未知风扰 $\hat{\mathbf{d}}_k$，结合 Joseph 形式协方差更新（非对称误差 $< 10^{-18}$）与基于归一化新息平方（NIS）的在线自适应观测方差估计。
2. **三维平滑轨迹规划（`src/planner.py`）**：起飞前读取本场精确 12 门表，在 $0.71\,\mathrm{m}$ 有效净空走廊内沿弯道内侧切弯，自动检测反向双环并插入外扩折返点，通过闭式 QP 求解全局 $C^2$ 连续 Minimum-Jerk 多项式，并迭代执行非相邻门实心圆盘 3D 避框修复与耦合时间坐标下降优化。
3. **复合最优控制（`src/controller.py`）**：针对水平通道 225 ms 姿态内环滞后构建二阶逆动力学超前前馈 $\mathbf{u}_{\mathrm{ff},xy} = \mathbf{a}_{r,xy} + k_j\mathbf{j}_{r,xy} + k_s\mathbf{s}_{r,xy}$，叠加非对称离散 LQR 状态反馈与限幅 DOB 抗风对消，兼顾高速弯道贴合与强风鲁棒性。

---

## 三维仿真与实验结果展示

### 1. 多速率 9D DOB-KF 状态估计与三维风扰观测
<p align="center">
  <img src="figures/ch2_fig0b_kf_3d_scene.png" width="96%" alt="工况 C 高噪丢测三维空间滤波近景与 9D DOB-KF 风扰矢量"/>
</p>

### 2. 全局 Minimum-Jerk 安全切弯、双环折返与跨门避框
<p align="center">
  <img src="figures/ch3_fig0b_planning_3d_scene.png" width="96%" alt="G8->G9 反向双环外扩掉头与跨越 G11 顶框避让对比"/>
</p>

### 3. 逆动力学前馈滞后压制与 0.60 N 强风 DOB 对消
<p align="center">
  <img src="figures/ch4_fig0b_ff_dob_3d.png" width="96%" alt="逆动力学前馈贴合与 0.60 N 强风 DOB 矢量对消实景"/>
</p>

### 4. 综合竞速实飞、直道激进提速碰撞反例与 50 场蒙特卡洛压测
<p align="center">
  <img src="figures/ch5_fig0a_official_race_3d.png" width="96%" alt="标准赛全程三维实飞全景与 G8->G9 反向双环净空特写"/>
</p>
<p align="center">
  <img src="figures/ch5_fig0b_overspeed_crash_3d.png" width="96%" alt="直道激进提速 G2 撞框反例与 10 场随机变化赛轨线叠合"/>
</p>
<p align="center">
  <img src="figures/ch5_fig1_racing_and_montecarlo.png" width="96%" alt="13 场赛制统计与 50 场蒙特卡洛变化赛压力测试结果"/>
</p>

---

## 目录结构

```text
quadrotor-autonomous-racing/
├── src/                        # 在线算法核心源码（纯 NumPy）
│   ├── pilot.py                # 飞控统一入口（初始化、规划、50 Hz 闭环步进）
│   ├── estimator.py            # 6D Joseph-KF 与 9D 增广自适应 DOB-KF
│   ├── planner.py              # 归一化五次多项式基准、全局 Min-Jerk 切弯与 3D 避框
│   └── controller.py           # 离散 LQR/LQT、四阶耦合稳定性分析与逆前馈/DOB 复合控制
├── config/                     # 赛道名义地图、控制器参数与练习配置
│   ├── map.json                # 12 环三维赛道名义门表
│   ├── parameters.yaml         # 控制器与规划器参数配置
│   └── practice.npz            # 练习赛仿真配置
├── scripts/                    # 各阶段离线分析、对照实验、3D 渲染与可视化脚本
│   ├── ch1_modeling.py         # 建模验证、姿态内环辨识与推力包络
│   ├── ch2_kalman.py           # 多滤波器重放对照、丢测恢复、NIS 与 2×2 因子剥离
│   ├── ch3_planning.py         # 五次多项式校验、双环外扩扫描、方案对照与 30 组泛化测试
│   ├── ch4_control.py          # 离散化残差、LQT 收敛、四阶失稳边界与闭环消融对照
│   ├── ch5_racing.py           # 综合竞速统计、50 场蒙特卡洛压测与超速碰撞反例
│   ├── make_ch1..4_diagrams.py # 架构框图与算法流程图生成脚本
│   ├── make_sim_snapshots.py   # MuJoCo 离屏 3D 场景可视化脚本
│   ├── make_extra_3d_figs.py   # 开环倾转、误差矢量几何与三帧过门实景渲染
│   └── view_3d.py              # 交互式 MuJoCo 3D 实时观察窗口
├── figures/                    # 精选 300 DPI 实验曲线与 MuJoCo 3D 仿真实景图
├── arena.py / run.py / replay.py / verify.py / experiments.py
└── requirements.txt
```

---

## 快速复现

环境要求：Python 3.10+（推荐 Python 3.14），Windows / Linux / macOS 均可运行（离屏视频渲染需支持 OpenGL）。

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -r requirements.txt matplotlib
# Linux/macOS: .venv/bin/python -m pip install -r requirements.txt matplotlib

# 2. 物理与裁判环境自检
python verify.py

# 3. 运行练习赛道闭环仿真并生成回放视频
python run.py practice
python replay.py --results practice --run demo --output demo.mp4

# 4. 启动交互式 MuJoCo 3D 观察窗口（预览规划轨迹或回放闭环日志）
python scripts/view_3d.py --mode plan
python scripts/view_3d.py --mode replay --npz practice/trajectories/demo.npz

# 5. 复现各阶段离线对照实验（建模 / 状态估计 / 轨迹规划 / 最优控制）
python experiments.py kf1
python scripts/ch1_modeling.py
python scripts/ch2_kalman.py
python scripts/ch3_planning.py
python scripts/ch4_control.py
```

---

## 系列项目

- **Part 1 — 本仓库（quadrotor-autonomous-racing）**：MuJoCo 12 环三维自主竞速（多速率 9D DOB-KF + 全局 Minimum-Jerk 切弯避框 + 离散 LQR 叠加二阶内环逆动力学与 DOB 前馈）。
- **Part 2 — [quadrotor-neural-wind-control](https://github.com/Lumen-Cici/quadrotor-neural-wind-control)**：升级至复杂随机阵风与 16 道矩形门/三层叠置塔门赛道，引入 $D_4$ 群等变 DAgger + 集成蒸馏纯 NumPy 神经网络前瞻预测与执行器抗饱和在线时间缩放。

---

## License

[MIT](./LICENSE) — 欢迎交流四旋翼离散建模、扰动观测器（DOB-KF）、Minimum-Jerk 轨迹规划及内环逆动力学前馈控制思路；如果项目对你有参考价值，欢迎点个 ⭐ Star！
