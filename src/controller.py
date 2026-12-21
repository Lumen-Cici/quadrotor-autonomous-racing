"""离散最优跟踪控制器：LQR/LQT 反馈、二阶内环逆动力学前馈与风扰前馈补偿。"""

import numpy as np


def ab_1d(ts=0.02):
    A = np.array([[1.0, ts], [0.0, 1.0]])
    B = np.array([[0.5 * ts * ts], [ts]])
    return A, B


def solve_dlqr_1d(ts, q_p, q_v, r_u, max_iter=4000, tol=1e-12):
    """不动点迭代求解单轴 DARE，返回稳态增益 K、P 及闭环特征值。"""
    A, B = ab_1d(ts)
    Q = np.diag([float(q_p), float(q_v)])
    R = np.array([[float(r_u)]])
    P = Q.copy()
    K = np.zeros((1, 2))

    for _ in range(max_iter):
        S = R + B.T @ P @ B
        K = np.linalg.solve(S, B.T @ P @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        P_next = 0.5 * (P_next + P_next.T)
        if float(np.max(np.abs(P_next - P))) < tol:
            P = P_next
            break
        P = P_next

    eigs = np.linalg.eigvals(A - B @ K)
    return K, P, eigs


def solve_finite_lqt_1d(ts, horizon, q_p, q_v, r_u, pf_scale=5.0):
    """有限时域离散 Riccati 逆向递推，返回时变增益序列 (horizon, 2)。"""
    A, B = ab_1d(ts)
    Q = np.diag([float(q_p), float(q_v)])
    R = np.array([[float(r_u)]])
    P = pf_scale * Q.copy()
    K_seq = np.zeros((horizon, 2))

    for k in range(horizon - 1, -1, -1):
        S = R + B.T @ P @ B
        K_k = np.linalg.solve(S, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K_k)
        P = 0.5 * (P + P.T)
        K_seq[k] = K_k[0]
    return K_seq


def analyze_coupled_stability_1d(ts, kp, kv, wn=8.086, zeta=0.8562):
    """把二阶姿态内环并入单轴闭环，按 5 步 RK4 构造 4 维转移矩阵并求谱半径。"""
    substeps = 5
    dt = ts / substeps

    def step_4d(x):
        u = -kp * x[0] - kv * x[1]
        st = x.copy()
        for _ in range(substeps):
            def f(s):
                return np.array([
                    s[1],
                    s[2],
                    s[3],
                    (wn**2) * (u - s[2]) - 2.0 * zeta * wn * s[3],
                ])
            k1 = f(st)
            k2 = f(st + 0.5 * dt * k1)
            k3 = f(st + 0.5 * dt * k2)
            k4 = f(st + dt * k3)
            st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return st

    Phi_cl = np.zeros((4, 4))
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1.0
        Phi_cl[:, i] = step_4d(e)
    eigs = np.linalg.eigvals(Phi_cl)
    rho = float(np.max(np.abs(eigs)))
    return eigs, rho


class OptimalTrackController:
    """三轴离散 LQR/LQT 跟踪控制器，水平轴带二阶逆动力学前馈，三轴带 DOB 补偿。"""

    def __init__(
        self,
        ts=0.02,
        q_pos_xy=28.0,
        q_vel_xy=6.5,
        r_xy=1.0,
        q_pos_z=95.0,
        q_vel_z=12.0,
        r_z=1.0,
        mode="lqr",
        horizon=1000,
        pf_scale=6.0,
        use_inner_ff=True,
        ff_jerk_gain=0.19,
        ff_snap_gain=0.012,
        use_dob_ff=True,
        dob_gain=0.85,
        dob_clip=1.2,
    ):
        self.ts = float(ts)
        self.mode = mode
        self.use_inner_ff = bool(use_inner_ff)
        self.ff_jerk_gain = float(ff_jerk_gain)
        self.ff_snap_gain = float(ff_snap_gain)
        self.use_dob_ff = bool(use_dob_ff)
        self.dob_gain = float(dob_gain)
        self.dob_clip = float(dob_clip)

        K_xy, _, eigs_xy = solve_dlqr_1d(ts, q_pos_xy, q_vel_xy, r_xy)
        K_z, _, eigs_z = solve_dlqr_1d(ts, q_pos_z, q_vel_z, r_z)
        self.K_xy = K_xy[0]
        self.K_z = K_z[0]
        self.eigs_xy = eigs_xy
        self.eigs_z = eigs_z

        self.K_seq_xy = None
        self.K_seq_z = None
        if mode == "lqt":
            self.K_seq_xy = solve_finite_lqt_1d(ts, horizon, q_pos_xy, q_vel_xy, r_xy, pf_scale=pf_scale)
            self.K_seq_z = solve_finite_lqt_1d(ts, horizon, q_pos_z, q_vel_z, r_z, pf_scale=pf_scale)

        self.u_min = np.array([-7.0, -7.0, -5.0])
        self.u_max = np.array([7.0, 7.0, 7.0])
        self.total_steps = 0
        self.sat_steps = 0

    def _get_gains(self, step_idx):
        if self.mode == "lqt" and self.K_seq_xy is not None:
            k = min(max(step_idx, 0), len(self.K_seq_xy) - 1)
            kxy, kz = self.K_seq_xy[k], self.K_seq_z[k]
        else:
            kxy, kz = self.K_xy, self.K_z
        kp = np.array([kxy[0], kxy[0], kz[0]])
        kv = np.array([kxy[1], kxy[1], kz[1]])
        return kp, kv

    def compute(self, step_idx, p_hat, v_hat, p_ref, v_ref, a_ref, j_ref=None, s_ref=None, d_hat=None):
        kp, kv = self._get_gains(step_idx)
        e_p = p_hat - p_ref
        e_v = v_hat - v_ref

        # 标称加速度前馈 + 水平轴内环滞后逆补偿
        u_ff = np.asarray(a_ref, float).copy()
        if self.use_inner_ff and j_ref is not None:
            u_ff[:2] += self.ff_jerk_gain * np.asarray(j_ref[:2], float)
            if s_ref is not None:
                u_ff[:2] += self.ff_snap_gain * np.asarray(s_ref[:2], float)

        u_fb = -kp * e_p - kv * e_v

        u_dob = np.zeros(3)
        if self.use_dob_ff and d_hat is not None:
            u_dob = -self.dob_gain * np.clip(np.asarray(d_hat, float), -self.dob_clip, self.dob_clip)

        u_raw = u_ff + u_fb + u_dob
        u_clipped = np.clip(u_raw, self.u_min, self.u_max)

        self.total_steps += 1
        if np.any(np.abs(u_raw - u_clipped) > 1e-9):
            self.sat_steps += 1
        return u_clipped
