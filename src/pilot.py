"""在线飞控入口：串联状态估计、三维轨迹规划与最优跟踪控制。"""

import numpy as np

from src.controller import OptimalTrackController
from src.estimator import AugmentedDOBEstimator9D, KalmanEstimator6D
from src.planner import PiecewiseTrajectory, plan_baseline_quintic, plan_min_snap


class Pilot:
    def __init__(self, gates, params):
        self.gates = np.asarray(gates, float).copy()
        self.params = dict(params)
        self.ts = 0.02
        p = self.params

        # 状态估计器，默认用 9 维 DOB-KF
        est_type = p.get("estimator", "dob9")
        sigma_y = float(p.get("kf_sigma_y", 0.04))
        adaptive_r = bool(p.get("kf_adaptive_r", True))
        if est_type == "dob9":
            self.estimator = AugmentedDOBEstimator9D(
                ts=self.ts,
                sigma_y=sigma_y,
                sigma_d_rw=float(p.get("dob_sigma_d_rw", 1.0)),
                adaptive_r=adaptive_r,
            )
        else:
            self.estimator = KalmanEstimator6D(
                ts=self.ts,
                sigma_a=float(p.get("kf_sigma_a", 0.22)),
                sigma_y=sigma_y,
                adaptive_r=adaptive_r,
            )

        # 按本场门表规划参考轨迹
        if p.get("planner", "min_jerk_opt") == "baseline":
            self.traj = plan_baseline_quintic(self.gates, ext_dist=float(p.get("ext_dist", 2.6)))
        else:
            self.traj = plan_min_snap(
                self.gates,
                max_offset=float(p.get("max_offset", 0.25)),
                ext_dist=float(p.get("ext_dist", 2.6)),
                acc_xy_lim=float(p.get("acc_xy_lim", 5.3)),
                acc_z_up_lim=float(p.get("acc_z_up_lim", 5.0)),
                acc_z_dn_lim=float(p.get("acc_z_dn_lim", 3.8)),
                jerk_lim=float(p.get("jerk_lim", 18.0)),
                tau_lead_budget=float(p.get("tau_lead_budget", 0.15)),
                eff_xy_lim=float(p.get("eff_xy_lim", 6.2)),
                eff_z_up_lim=float(p.get("eff_z_up_lim", 6.0)),
                eff_z_dn_lim=float(p.get("eff_z_dn_lim", 4.4)),
                use_coord_opt=bool(p.get("use_coord_opt", True)),
            )

        # 第五章做超速反例实验时用，正常比赛默认为 1.0
        t_scale = float(p.get("time_scale", 1.0))
        if abs(t_scale - 1.0) > 1e-6:
            scaled_c = []
            for c in self.traj.coeffs_list:
                s_vec = np.array([t_scale**k for k in range(c.shape[0])], float)[:, None]
                scaled_c.append(c / s_vec)
            self.traj = PiecewiseTrajectory(
                scaled_c,
                self.traj.durations * t_scale,
                self.traj.waypoints,
                self.traj.gate_wp_indices,
                self.gates,
                name=f"{self.traj.name}_x{t_scale:.2f}",
            )

        # 离散最优跟踪控制器
        horizon_steps = int(np.ceil(self.traj.total_time / self.ts)) + 5
        self.controller = OptimalTrackController(
            ts=self.ts,
            q_pos_xy=float(p.get("q_pos_xy", 28.0)),
            q_vel_xy=float(p.get("q_vel_xy", 6.5)),
            r_xy=float(p.get("r_xy", 1.0)),
            q_pos_z=float(p.get("q_pos_z", 95.0)),
            q_vel_z=float(p.get("q_vel_z", 12.0)),
            r_z=float(p.get("r_z", 1.0)),
            mode=str(p.get("ctrl_mode", "lqr")),
            horizon=horizon_steps,
            pf_scale=float(p.get("pf_scale", 6.0)),
            use_inner_ff=bool(p.get("use_inner_ff", True)),
            ff_jerk_gain=float(p.get("ff_jerk_gain", 0.19)),
            ff_snap_gain=float(p.get("ff_snap_gain", 0.012)),
            use_dob_ff=bool(p.get("use_dob_ff", True)),
            dob_gain=float(p.get("dob_gain", 0.85)),
        )

        self.u_prev = np.zeros(3)
        self.step_idx = 0

        # 供平台日志记录的估计状态与参考位置
        self.x = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 0.0]])
        self.ref = np.array([0.0, 0.0, 1.5])

    def preview(self, t):
        return self.traj.preview(float(t), n_pts=12, horizon=1.8)

    def step(self, t, j, y, acc, frame):
        y_in = None if y is None else np.asarray(y, float).copy()
        acc_in = None if acc is None else np.asarray(acc, float).copy()

        est = self.estimator.update(y_in, acc_in, self.u_prev)
        p_hat, v_hat = est[0], est[1]
        d_hat = est[2] if len(est) == 3 else None
        self.x = np.vstack([p_hat, v_hat])

        p_ref, v_ref, a_ref, j_ref, s_ref = self.traj.sample_with_snap(float(t))
        self.ref = p_ref.copy()

        u = self.controller.compute(
            step_idx=self.step_idx,
            p_hat=p_hat,
            v_hat=v_hat,
            p_ref=p_ref,
            v_ref=v_ref,
            a_ref=a_ref,
            j_ref=j_ref,
            s_ref=s_ref,
            d_hat=d_hat,
        )

        self.u_prev = u.copy()
        self.step_idx += 1
        return u
