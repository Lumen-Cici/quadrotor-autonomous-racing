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
  <b>English</b> · <a href="./README.md">简体中文</a> · <a href="./CHANGELOG.md">Changelog</a> · <a href="https://github.com/Lumen-Cici/quadrotor-neural-wind-control">Part 2: Neural Wind-Disturbance Racing</a>
</p>

</div>

A full-stack **MuJoCo 6-DOF** & pure-**NumPy** autonomous quadrotor 3D racing system covering **discrete dynamics & inner-loop identification → multi-rate 9D Disturbance-Observer Kalman Filter (DOB-KF) → global Minimum-Jerk apex-cutting & 3D ring-avoidance planning → discrete LQR + inner-loop inverse-dynamics & DOB feedforward control**.

<p align="center">
  <img src="figures/ch1_fig0_arena_overview.png" width="96%" alt="MuJoCo 12-Ring 3D Racing Arena Overview"/>
</p>

---

## Key Results

| Module | Core Algorithm (Pure NumPy Online) | Measured Performance |
| :--- | :--- | :--- |
| **System ID** | 6-DOF ZOH state space + 2nd-order $SO(3)$ attitude inner-loop lag ID | Identified $\omega_n = 8.086\,\mathrm{rad/s}$, $\zeta = 0.8562$, $\tau_a = 0.2253\,\mathrm{s}$; open-loop peak error reduced **95.4%–95.8%** |
| **State Estimation** | 25 Hz drop-prone position + 50 Hz accel async fusion + Joseph **9D DOB-KF** + NIS adaptive $R$ | Nominal RMSE **2.14–2.26 cm** (**-69.2%**); survives **160 ms** dropouts; NIS restored from **14.73 → 3.06** within 1.5 s under unknown wind & noise |
| **Trajectory Planning** | Closed-form global **Minimum-Jerk QP** + corridor apex cutting + non-adjacent **3D solid-disk ring avoidance** + coordinate-descent time allocation | Automatically clears `G8→G9` reverse hairpin & avoids `G11` rim; **-39.1%** lap time vs quintic baseline with **+38.37 cm** minimum ring clearance |
| **Optimal Control** | Asymmetric Bryson **discrete LQR/LQT** + 4th-order coupled inner-loop stability boundary + **2nd-order inverse-dynamics FF** + **DOB cancellation** | Tracking RMSE **57.66 cm → 6.30 cm** (**-89.1%**); saturation ratio **34.48% → 7.67%**; **-44.1%** additional error drop under 0.60 N wind |
| **Racing & Stress Test** | Unified online pipeline with dynamic course replanning | **13/13 (100%)** zero-collision official finishes (**15.229 s** best standard, **14.686 s** avg randomized, **11.00 m/s** peak); **49/50 (98.0%)** Monte Carlo finishes with **28.37 cm** worst-case clearance across 593 gate passes |

---

## Quick Start

```bash
git clone https://github.com/Lumen-Cici/quadrotor-autonomous-racing.git
cd quadrotor-autonomous-racing

python -m venv .venv
pip install -r requirements.txt matplotlib

# 1. Verify MuJoCo physics & 12-ring judge geometry
python verify.py

# 2. Run practice race & render 3D replay video
python run.py practice
python replay.py --results practice --run demo --output demo.mp4

# 3. Interactive MuJoCo 3D viewer
python scripts/view_3d.py --mode plan
python scripts/view_3d.py --mode replay --npz practice/trajectories/demo.npz
```

---

## Companion Series

- **Part 1 — This Repository (`quadrotor-autonomous-racing`)**: 12-ring 3D racing with 9D DOB-KF, apex-cutting Minimum-Jerk QP, and discrete LQR + inner-loop inverse-dynamics FF.
- **Part 2 — [quadrotor-neural-wind-control](https://github.com/Lumen-Cici/quadrotor-neural-wind-control)**: Stochastic wind fields & 16-gate stacked-tower racing with $D_4$-equivariant DAgger + ensemble-distilled pure-NumPy neural wind prediction and anti-saturation online time-scaling.

---

## License

[MIT](./LICENSE) — If you found the modeling, DOB-KF, or Minimum-Jerk racing pipeline helpful, consider giving it a ⭐!
