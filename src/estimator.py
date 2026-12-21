"""离散卡尔曼滤波器（6D）与增广扰动观测器（9D DOB-KF）。"""

import numpy as np


def build_kinematic_ab(ts=0.02):
    i3 = np.eye(3)
    z3 = np.zeros((3, 3))
    A = np.block([[i3, ts * i3], [z3, i3]])
    B = np.block([[0.5 * ts * ts * i3], [ts * i3]])
    H = np.block([i3, z3])
    return A, B, H


def build_process_q6(ts, sigma_a):
    s2 = sigma_a * sigma_a
    i3 = np.eye(3)
    return np.block([
        [0.25 * (ts**4) * s2 * i3, 0.5 * (ts**3) * s2 * i3],
        [0.5 * (ts**3) * s2 * i3, (ts**2) * s2 * i3],
    ])


class InnerLoopNominalModel:
    """水平轴二阶姿态内环近似模型（wn=8.086 rad/s, zeta=0.8562），竖直轴推力直达。"""

    def __init__(self, ts=0.02, wn=8.086, zeta=0.8562):
        self.ts = float(ts)
        self.substeps = 5
        self.dt = self.ts / self.substeps
        self.wn2 = float(wn * wn)
        self.two_zeta_wn = float(2.0 * zeta * wn)
        self.a_xy = np.zeros(2)
        self.adot_xy = np.zeros(2)

    def reset(self):
        self.a_xy[:] = 0.0
        self.adot_xy[:] = 0.0

    def step(self, u_prev):
        u = np.clip(np.asarray(u_prev, float), [-7.0, -7.0, -5.0], [7.0, 7.0, 7.0])
        a_sum = np.zeros(2)
        for _ in range(self.substeps):
            a_ddot = self.wn2 * (u[:2] - self.a_xy) - self.two_zeta_wn * self.adot_xy
            self.adot_xy += self.dt * a_ddot
            self.a_xy += self.dt * self.adot_xy
            a_sum += self.a_xy
        avg_xy = a_sum / self.substeps
        return np.array([avg_xy[0], avg_xy[1], u[2]], float)


class KalmanEstimator6D:
    """6 维离散卡尔曼滤波，支持 Joseph 协方差更新与可选在线自适应 R。"""

    def __init__(
        self,
        ts=0.02,
        sigma_a=0.22,
        sigma_y=0.04,
        p0_pos_std=0.05,
        p0_vel_std=0.15,
        start_pos=None,
        use_acc=True,
        adaptive_r=False,
        r_alpha=0.06,
        r_min_std=0.035,
        r_max_std=0.25,
    ):
        self.ts = float(ts)
        self.A, self.B, self.H = build_kinematic_ab(self.ts)
        self.I6 = np.eye(6)
        self.Q = build_process_q6(self.ts, sigma_a)
        self.R = (sigma_y**2) * np.eye(3)
        self.sigma_y_init = float(sigma_y)
        self.p0_pos_std = float(p0_pos_std)
        self.p0_vel_std = float(p0_vel_std)
        self.start_pos = np.array([0.0, 0.0, 1.5]) if start_pos is None else np.asarray(start_pos, float).copy()
        self.use_acc = bool(use_acc)
        self.adaptive_r = bool(adaptive_r)
        self.r_alpha = float(r_alpha)
        self.r_min = float(r_min_std**2)
        self.r_max = float(r_max_std**2)

        self.x = np.concatenate([self.start_pos, np.zeros(3)])
        self.P = np.diag([0.5**2] * 3 + [self.p0_vel_std**2] * 3)
        self.initialized = False
        self.step_count = 0
        self.last_nis = float("nan")
        self.last_innov = np.full(3, np.nan)
        self.last_updated = False
        self.max_asym = 0.0
        self.min_diag = float(np.min(np.diag(self.P)))

    def _init_from_first_obs(self, y):
        self.x = np.concatenate([np.asarray(y, float).copy(), np.zeros(3)])
        self.P = np.diag([self.p0_pos_std**2] * 3 + [self.p0_vel_std**2] * 3)
        self.initialized = True
        self.last_updated = True
        self.last_nis = 0.0
        self.last_innov = np.zeros(3)

    def update(self, y, acc, u_prev=None):
        self.last_updated = False
        self.last_nis = float("nan")
        self.last_innov = np.full(3, np.nan)

        if self.step_count == 0:
            self.step_count += 1
            if y is not None:
                self._init_from_first_obs(y)
            return self.x[:3].copy(), self.x[3:].copy()

        self.step_count += 1

        # 预测输入只在实测加速度 acc 和指令 u_prev 之间二选一，不重复叠加
        if self.use_acc and acc is not None:
            a_in = np.asarray(acc, float)
        elif u_prev is not None:
            a_in = np.clip(np.asarray(u_prev, float), [-7.0, -7.0, -5.0], [7.0, 7.0, 7.0])
        else:
            a_in = np.zeros(3)

        x_pred = self.A @ self.x + self.B @ a_in
        P_pred = self.A @ self.P @ self.A.T + self.Q

        if y is not None:
            y_vec = np.asarray(y, float)
            if not self.initialized:
                self.initialized = True
            innov = y_vec - self.H @ x_pred
            HPH = self.H @ P_pred @ self.H.T
            S = HPH + self.R
            K = np.linalg.solve(S, self.H @ P_pred).T
            x_post = x_pred + K @ innov
            IKH = self.I6 - K @ self.H
            P_post = IKH @ P_pred @ IKH.T + K @ self.R @ K.T

            asym = float(np.max(np.abs(P_post - P_post.T)))
            if asym > self.max_asym:
                self.max_asym = asym
            P_post = 0.5 * (P_post + P_post.T)

            nis = float(innov @ np.linalg.solve(S, innov))
            self.last_nis = nis
            self.last_innov = innov.copy()
            self.last_updated = True

            # 利用新息方差在线估计观测噪声 R
            if self.adaptive_r and self.step_count > 6:
                r_emp = float(np.mean(innov**2) - np.mean(np.diag(HPH)))
                r_target = float(np.clip(r_emp, self.r_min, self.r_max))
                r_cur = float(np.mean(np.diag(self.R)))
                r_new = (1.0 - self.r_alpha) * r_cur + self.r_alpha * r_target
                self.R = r_new * np.eye(3)

            self.x = x_post
            self.P = P_post
        else:
            self.x = x_pred
            self.P = 0.5 * (P_pred + P_pred.T)

        min_d = float(np.min(np.diag(self.P)))
        if min_d < self.min_diag:
            self.min_diag = min_d
        return self.x[:3].copy(), self.x[3:].copy()

    @property
    def pos(self):
        return self.x[:3].copy()

    @property
    def vel(self):
        return self.x[3:].copy()

    @property
    def x2x3(self):
        return np.vstack([self.x[:3], self.x[3:]])


class AugmentedDOBEstimator9D:
    """9 维增广状态 [p; v; d] 卡尔曼滤波与风扰观测器。"""

    def __init__(
        self,
        ts=0.02,
        sigma_a_meas=0.18,
        sigma_y=0.04,
        sigma_d_rw=1.6,
        sigma_kin=0.10,
        p0_pos_std=0.05,
        p0_vel_std=0.15,
        p0_dist_std=0.60,
        start_pos=None,
        adaptive_r=True,
        r_alpha=0.06,
        r_min_std=0.035,
        r_max_std=0.25,
    ):
        self.ts = float(ts)
        i3 = np.eye(3)
        z3 = np.zeros((3, 3))

        self.A = np.block([
            [i3, ts * i3, 0.5 * ts * ts * i3],
            [z3, i3, ts * i3],
            [z3, z3, i3],
        ])
        self.B = np.block([[0.5 * ts * ts * i3], [ts * i3], [z3]])
        self.Hp = np.block([i3, z3, z3])
        self.Ha = np.block([z3, z3, i3])
        self.I9 = np.eye(9)

        self.Q = np.zeros((9, 9))
        self.Q[:6, :6] = build_process_q6(ts, sigma_kin)
        self.Q[6:, 6:] = (sigma_d_rw**2) * ts * i3

        self.Rp = (sigma_y**2) * i3
        self.Ra = (sigma_a_meas**2) * i3

        self.p0_pos_std = float(p0_pos_std)
        self.p0_vel_std = float(p0_vel_std)
        self.p0_dist_std = float(p0_dist_std)
        self.start_pos = np.array([0.0, 0.0, 1.5]) if start_pos is None else np.asarray(start_pos, float).copy()
        self.adaptive_r = bool(adaptive_r)
        self.r_alpha = float(r_alpha)
        self.r_min = float(r_min_std**2)
        self.r_max = float(r_max_std**2)

        self.inner_model = InnerLoopNominalModel(ts=ts)
        self.x = np.concatenate([self.start_pos, np.zeros(6)])
        self.P = np.diag([0.5**2] * 3 + [p0_vel_std**2] * 3 + [p0_dist_std**2] * 3)
        self.initialized = False
        self.step_count = 0
        self.last_nis = float("nan")
        self.last_innov = np.full(3, np.nan)
        self.last_updated = False
        self.max_asym = 0.0
        self.min_diag = float(np.min(np.diag(self.P)))

    def _joseph_update(self, x_bar, P_bar, H, R, z):
        innov = z - H @ x_bar
        HPH = H @ P_bar @ H.T
        S = HPH + R
        K = np.linalg.solve(S, H @ P_bar).T
        x_post = x_bar + K @ innov
        IKH = self.I9 - K @ H
        P_post = IKH @ P_bar @ IKH.T + K @ R @ K.T
        asym = float(np.max(np.abs(P_post - P_post.T)))
        if asym > self.max_asym:
            self.max_asym = asym
        P_post = 0.5 * (P_post + P_post.T)
        nis = float(innov @ np.linalg.solve(S, innov))
        return x_post, P_post, innov, HPH, nis

    def update(self, y, acc, u_prev=None):
        self.last_updated = False
        self.last_nis = float("nan")
        self.last_innov = np.full(3, np.nan)

        if self.step_count == 0:
            self.step_count += 1
            if y is not None:
                self.x = np.concatenate([np.asarray(y, float).copy(), np.zeros(6)])
                self.P = np.diag([self.p0_pos_std**2] * 3 + [self.p0_vel_std**2] * 3 + [self.p0_dist_std**2] * 3)
                self.initialized = True
                self.last_updated = True
                self.last_nis = 0.0
                self.last_innov = np.zeros(3)
            return self.x[:3].copy(), self.x[3:6].copy(), self.x[6:].copy()

        self.step_count += 1

        # 推演上一拍名义内环净加速度，并用加速度残差修正风扰估计
        u_cmd = np.zeros(3) if u_prev is None else np.asarray(u_prev, float)
        a_nom = self.inner_model.step(u_cmd)

        x_cur, P_cur = self.x, self.P
        if acc is not None:
            z_d = np.asarray(acc, float) - a_nom
            x_cur, P_cur, _, _, _ = self._joseph_update(x_cur, P_cur, self.Ha, self.Ra, z_d)

        x_pred = self.A @ x_cur + self.B @ a_nom
        P_pred = self.A @ P_cur @ self.A.T + self.Q

        if y is not None:
            self.initialized = True
            y_vec = np.asarray(y, float)
            x_post, P_post, innov, HPH, nis = self._joseph_update(x_pred, P_pred, self.Hp, self.Rp, y_vec)
            self.last_nis = nis
            self.last_innov = innov.copy()
            self.last_updated = True

            if self.adaptive_r and self.step_count > 6:
                r_emp = float(np.mean(innov**2) - np.mean(np.diag(HPH)))
                r_target = float(np.clip(r_emp, self.r_min, self.r_max))
                r_cur = float(np.mean(np.diag(self.Rp)))
                r_new = (1.0 - self.r_alpha) * r_cur + self.r_alpha * r_target
                self.Rp = r_new * np.eye(3)

            self.x = x_post
            self.P = P_post
        else:
            self.x = x_pred
            self.P = 0.5 * (P_pred + P_pred.T)

        min_d = float(np.min(np.diag(self.P)))
        if min_d < self.min_diag:
            self.min_diag = min_d
        return self.x[:3].copy(), self.x[3:6].copy(), self.x[6:].copy()

    @property
    def pos(self):
        return self.x[:3].copy()

    @property
    def vel(self):
        return self.x[3:6].copy()

    @property
    def dist(self):
        return self.x[6:].copy()

    @property
    def x2x3(self):
        return np.vstack([self.x[:3], self.x[3:6]])
