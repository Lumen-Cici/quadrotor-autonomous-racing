"""三维多赛门平滑轨迹规划：归一化五次多项式基准、全局 Min-Jerk 切弯避框与时间分配。"""

import numpy as np

from arena import START, axes, unit

GATE_CLEAR_RADIUS = 0.71   # 0.90 m 净半径减去 0.19 m 碰撞球半径
GATE_RING_RADIUS = 0.94    # 圆环胶囊中心线半径
GATE_TUBE_PLUS_UAV = 0.23  # 0.04 m 管半径 + 0.19 m 机体半径


def solve_quintic_segment(p0, v0, a0, pT, vT, aT, T):
    """在归一化区间 s=t/T in [0, 1] 解五次多项式边界方程，返回物理时间系数 (6, D)。"""
    T = float(T)
    p0 = np.atleast_1d(np.asarray(p0, float))
    v0 = np.atleast_1d(np.asarray(v0, float))
    a0 = np.atleast_1d(np.asarray(a0, float))
    pT = np.atleast_1d(np.asarray(pT, float))
    vT = np.atleast_1d(np.asarray(vT, float))
    aT = np.atleast_1d(np.asarray(aT, float))

    M = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [0.0, 0.0, 2.0, 6.0, 12.0, 20.0],
    ])
    rhs = np.vstack([p0, v0 * T, a0 * (T**2), pT, vT * T, aT * (T**2)])
    c_norm = np.linalg.solve(M, rhs)
    scales = np.array([T**k for k in range(6)], float)[:, None]
    return c_norm / scales


def eval_poly_coeffs(coeffs, t):
    """计算多项式在局部时间 t 处的 (p, v, a, j)。"""
    n_coeff = coeffs.shape[0]
    scalar = np.ndim(t) == 0
    ts = np.atleast_1d(np.asarray(t, float))
    m = len(ts)
    d = coeffs.shape[1]

    pows = np.vstack([ts**k for k in range(n_coeff)])
    p = pows.T @ coeffs

    v = np.zeros((m, d))
    a = np.zeros((m, d))
    j = np.zeros((m, d))
    for k in range(1, n_coeff):
        v += k * (ts ** (k - 1))[:, None] * coeffs[k][None, :]
    for k in range(2, n_coeff):
        a += k * (k - 1) * (ts ** (k - 2))[:, None] * coeffs[k][None, :]
    for k in range(3, n_coeff):
        j += k * (k - 1) * (k - 2) * (ts ** (k - 3))[:, None] * coeffs[k][None, :]

    if scalar:
        return p[0], v[0], a[0], j[0]
    return p, v, a, j


def min_ring_clearance_3d(pts, gates):
    """计算轨迹点集到 12 个门框圆环实体的最小 3D 净空及对应门序号。"""
    centers = gates[:, :3]
    normals, _, _ = axes(gates)
    min_clear = 1e9
    worst_gate = -1
    for i in range(len(gates)):
        rel = pts - centers[i][None, :]
        d_par = rel @ normals[i]
        rel_perp = rel - d_par[:, None] * normals[i][None, :]
        d_perp = np.linalg.norm(rel_perp, axis=1)
        d_ring = np.sqrt(d_par**2 + (d_perp - GATE_RING_RADIUS) ** 2)
        clear_i = float(np.min(d_ring) - GATE_TUBE_PLUS_UAV)
        if clear_i < min_clear:
            min_clear = clear_i
            worst_gate = i
    return min_clear, worst_gate


class PiecewiseTrajectory:
    """分段多项式轨迹封装，支持按时刻采样、预览和约束校核。"""

    def __init__(self, coeffs_list, durations, waypoints, gate_wp_indices, gates, name="traj"):
        self.coeffs_list = [np.asarray(c, float) for c in coeffs_list]
        self.durations = np.asarray(durations, float)
        self.cum_times = np.concatenate([[0.0], np.cumsum(self.durations)])
        self.total_time = float(self.cum_times[-1])
        self.waypoints = np.asarray(waypoints, float)
        self.gate_wp_indices = list(gate_wp_indices)
        self.gates = np.asarray(gates, float)
        self.name = name
        self.finish_gate_time = float(self.cum_times[self.gate_wp_indices[-1]])

    def sample(self, t):
        if t <= 0.0:
            return eval_poly_coeffs(self.coeffs_list[0], 0.0)
        if t <= self.total_time + 1e-9:
            idx = int(np.searchsorted(self.cum_times, t, side="right") - 1)
            idx = min(max(idx, 0), len(self.coeffs_list) - 1)
            tau = min(max(float(t - self.cum_times[idx]), 0.0), float(self.durations[idx]))
            return eval_poly_coeffs(self.coeffs_list[idx], tau)
        p_end, _, _, _ = eval_poly_coeffs(self.coeffs_list[-1], self.durations[-1])
        z = np.zeros(3)
        return p_end, z, z, z

    def sample_with_snap(self, t):
        p, v, a, j = self.sample(t)
        if t <= 0.0 or t > self.total_time + 1e-9:
            return p, v, a, j, np.zeros(3)
        idx = int(np.searchsorted(self.cum_times, t, side="right") - 1)
        idx = min(max(idx, 0), len(self.coeffs_list) - 1)
        tau = min(max(float(t - self.cum_times[idx]), 0.0), float(self.durations[idx]))
        c = self.coeffs_list[idx]
        s = np.zeros(3)
        for k in range(4, c.shape[0]):
            s += k * (k - 1) * (k - 2) * (k - 3) * (tau ** (k - 4)) * c[k]
        return p, v, a, j, s

    def preview(self, t, n_pts=12, horizon=1.8):
        ts = np.linspace(t, min(t + horizon, self.total_time), n_pts)
        out = np.zeros((n_pts, 3))
        for i, ti in enumerate(ts):
            out[i] = self.sample(float(ti))[0]
        return out

    def sample_dense(self, dt=0.02):
        n_steps = int(np.floor(self.total_time / dt)) + 1
        times = np.linspace(0.0, self.total_time, n_steps)
        P = np.zeros((n_steps, 3))
        V = np.zeros((n_steps, 3))
        A = np.zeros((n_steps, 3))
        J = np.zeros((n_steps, 3))
        for k, tk in enumerate(times):
            P[k], V[k], A[k], J[k] = self.sample(float(tk))
        return times, P, V, A, J

    def verify(self, dt=0.02):
        # 检查拼接点 C0/C1/C2 连续性
        max_dp = max_dv = max_da = 0.0
        for m in range(len(self.coeffs_list) - 1):
            p1, v1, a1, _ = eval_poly_coeffs(self.coeffs_list[m], self.durations[m])
            p2, v2, a2, _ = eval_poly_coeffs(self.coeffs_list[m + 1], 0.0)
            max_dp = max(max_dp, float(np.linalg.norm(p1 - p2)))
            max_dv = max(max_dv, float(np.linalg.norm(v1 - v2)))
            max_da = max(max_da, float(np.linalg.norm(a1 - a2)))

        times, P, V, A, J = self.sample_dense(dt=dt)
        mask_race = times <= self.finish_gate_time + 1e-9
        P_r, V_r, A_r, J_r = P[mask_race], V[mask_race], A[mask_race], J[mask_race]

        speed = np.linalg.norm(V_r, axis=1)
        ax_max = float(np.max(np.abs(A_r[:, 0])))
        ay_max = float(np.max(np.abs(A_r[:, 1])))
        az_max = float(np.max(A_r[:, 2]))
        az_min = float(np.min(A_r[:, 2]))
        axy_max = float(np.max(np.hypot(A_r[:, 0], A_r[:, 1])))
        a_norm_max = float(np.max(np.linalg.norm(A_r, axis=1)))
        j_norm_max = float(np.max(np.linalg.norm(J_r, axis=1)))
        F_req_max = float(np.max(np.sqrt(A_r[:, 0] ** 2 + A_r[:, 1] ** 2 + (9.81 + A_r[:, 2]) ** 2)))

        normals, _, _ = axes(self.gates)
        gate_checks = []
        min_v_normal = 1e9
        max_radial_offset = 0.0
        for g_idx, wp_idx in enumerate(self.gate_wp_indices):
            tg = float(self.cum_times[wp_idx])
            pg, vg, _, _ = self.sample(tg)
            vn = float(normals[g_idx] @ vg)
            rel = pg - self.gates[g_idx, :3]
            radial = float(np.linalg.norm(rel - (rel @ normals[g_idx]) * normals[g_idx]))
            min_v_normal = min(min_v_normal, vn)
            max_radial_offset = max(max_radial_offset, radial)
            gate_checks.append({
                "gate": g_idx + 1,
                "t_s": round(tg, 4),
                "radial_offset_m": round(radial, 4),
                "clearance_margin_m": round(GATE_CLEAR_RADIUS - radial, 4),
                "v_normal_mps": round(vn, 3),
                "v_norm_mps": round(float(np.linalg.norm(vg)), 3),
            })

        min_ring_clr, worst_gate = min_ring_clearance_3d(P_r, self.gates)
        min_floor_clr = float(np.min(P_r[:, 2]) - 0.19)

        within_limits = (
            ax_max <= 7.0 + 1e-6
            and ay_max <= 7.0 + 1e-6
            and az_max <= 7.0 + 1e-6
            and az_min >= -5.0 - 1e-6
            and min_v_normal > 0.0
            and max_radial_offset <= GATE_CLEAR_RADIUS
            and min_ring_clr > 0.0
            and min_floor_clr > 0.0
        )

        return {
            "name": self.name,
            "finish_gate_time_s": round(self.finish_gate_time, 4),
            "total_time_s": round(self.total_time, 4),
            "n_segments": len(self.coeffs_list),
            "max_c0_jump_m": float(max_dp),
            "max_c1_jump_mps": float(max_dv),
            "max_c2_jump_mps2": float(max_da),
            "max_speed_mps": round(float(np.max(speed)), 3),
            "max_abs_ax_mps2": round(ax_max, 3),
            "max_abs_ay_mps2": round(ay_max, 3),
            "max_az_mps2": round(az_max, 3),
            "min_az_mps2": round(az_min, 3),
            "max_axy_mps2": round(axy_max, 3),
            "max_a_norm_mps2": round(a_norm_max, 3),
            "max_jerk_norm_mps3": round(j_norm_max, 3),
            "max_thrust_N": round(F_req_max, 3),
            "min_v_normal_mps": round(min_v_normal, 3),
            "max_radial_offset_m": round(max_radial_offset, 4),
            "min_radial_margin_m": round(GATE_CLEAR_RADIUS - max_radial_offset, 4),
            "min_3d_ring_clearance_m": round(min_ring_clr, 4),
            "worst_clearance_gate": worst_gate + 1,
            "min_floor_clearance_m": round(min_floor_clr, 4),
            "feasible": bool(within_limits),
            "gate_checks": gate_checks,
        }


def _insert_reversal_guides(pass_pts, gates, ext_dist=2.6, two_point_loop=False):
    """检测反向双环或大回头弯，自动在外侧插入折返过渡点。"""
    normals, _, _ = axes(gates)
    wps = [START.copy()]
    gate_wp_idx = []
    wp_types = ["start"]

    for i in range(len(gates)):
        if i > 0:
            prev_n, cur_n = normals[i - 1], normals[i]
            chord_dir = unit(pass_pts[i] - pass_pts[i - 1])
            if (prev_n @ cur_n) < -0.25 or (prev_n @ chord_dir) < 0.15:
                out_dir = unit(prev_n - cur_n) if np.linalg.norm(prev_n - cur_n) > 1e-6 else prev_n
                mid = 0.5 * (pass_pts[i - 1] + pass_pts[i])
                if two_point_loop:
                    p_upper = pass_pts[i - 1] + ext_dist * prev_n + 0.22 * (pass_pts[i] - pass_pts[i - 1])
                    p_lower = pass_pts[i] - ext_dist * cur_n + 0.22 * (pass_pts[i - 1] - pass_pts[i])
                    wps.extend([p_upper, p_lower])
                    wp_types.extend(["guide", "guide"])
                else:
                    wps.append(mid + ext_dist * out_dir)
                    wp_types.append("guide")
        gate_wp_idx.append(len(wps))
        wps.append(pass_pts[i].copy())
        wp_types.append(f"G{i + 1}")

    return np.asarray(wps, float), gate_wp_idx, wp_types


def plan_baseline_quintic(
    gates,
    v_cruise=3.2,
    v_gate_straight=3.0,
    v_gate_turn=2.0,
    ext_dist=2.6,
    acc_limit_xy=5.5,
    acc_limit_z_up=5.5,
    acc_limit_z_dn=4.0,
):
    """基准逐段五次多项式规划：过圆心、沿法向定速、超限则拉长该段时长。"""
    gates = np.asarray(gates, float)
    normals, _, _ = axes(gates)
    pass_pts = gates[:, :3].copy()
    wps, gate_wp_idx, _ = _insert_reversal_guides(pass_pts, gates, ext_dist=ext_dist, two_point_loop=False)

    n_wp = len(wps)
    v_wps = np.zeros((n_wp, 3))
    a_wps = np.zeros((n_wp, 3))

    gate_idx_by_wp = {wp_i: g_i for g_i, wp_i in enumerate(gate_wp_idx)}
    for k in range(1, n_wp):
        if k in gate_idx_by_wp:
            gi = gate_idx_by_wp[k]
            if gi == len(gates) - 1:
                spd = 2.0
            else:
                turn_cos = float(normals[gi] @ normals[min(gi + 1, len(gates) - 1)])
                prev_cos = float(normals[max(gi - 1, 0)] @ normals[gi])
                spd = v_gate_straight if min(turn_cos, prev_cos) > 0.85 else v_gate_turn
            v_wps[k] = spd * normals[gi]
        else:
            v_wps[k] = v_gate_turn * unit(wps[k + 1] - wps[k - 1])

    coeffs_list = []
    durations = []
    for m in range(n_wp - 1):
        dist = float(np.linalg.norm(wps[m + 1] - wps[m]))
        T = max(0.8, dist / v_cruise)
        for _ in range(30):
            c = solve_quintic_segment(wps[m], v_wps[m], a_wps[m], wps[m + 1], v_wps[m + 1], a_wps[m + 1], T)
            ts = np.linspace(0.0, T, max(25, int(np.ceil(T / 0.02)) + 1))
            _, _, A, _ = eval_poly_coeffs(c, ts)
            rx = float(np.max(np.abs(A[:, 0]))) / acc_limit_xy
            ry = float(np.max(np.abs(A[:, 1]))) / acc_limit_xy
            rz_up = max(0.0, float(np.max(A[:, 2]))) / acc_limit_z_up
            rz_dn = max(0.0, -float(np.min(A[:, 2]))) / acc_limit_z_dn
            ratio = max(rx, ry, rz_up, rz_dn)
            if ratio <= 1.0:
                break
            T *= float(np.sqrt(ratio) * 1.03)
        coeffs_list.append(c)
        durations.append(T)

    return PiecewiseTrajectory(coeffs_list, np.asarray(durations), wps, gate_wp_idx, gates, name="Baseline_Quintic")


def _min_deriv_segment_matrices(T, order=7, deriv_obj=4):
    """构造单段归一化多项式的代价海森阵 Q 和端点映射阵 A。"""
    n_c = order + 1
    half = n_c // 2
    Q = np.zeros((n_c, n_c))
    for i in range(deriv_obj, n_c):
        ci = 1.0
        for d in range(deriv_obj):
            ci *= (i - d)
        for j in range(deriv_obj, n_c):
            cj = 1.0
            for d in range(deriv_obj):
                cj *= (j - d)
            Q[i, j] = (ci * cj) / (i + j - 2 * deriv_obj + 1)
    Q /= T ** (2 * deriv_obj - 1)

    A = np.zeros((n_c, n_c))
    for r in range(half):
        fact = 1.0
        for d in range(r):
            fact *= (r - d)
        A[r, r] = fact / (T**r)
        for i in range(r, n_c):
            coef = 1.0
            for d in range(r):
                coef *= (i - d)
            A[half + r, i] = coef / (T**r)
    return Q, A


def solve_global_min_snap(
    waypoints,
    durations,
    v0=None,
    a0=None,
    v_end=None,
    a_end=None,
    order=7,
    deriv_obj=4,
    fixed_vel_map=None,
):
    """闭式 QP 求解全局 Minimum-Jerk(5次) 或 Minimum-Snap(7次) 分段多项式系数。"""
    wps = np.asarray(waypoints, float)
    Ts = np.asarray(durations, float)
    M = len(Ts)
    n_c = order + 1
    half = n_c // 2
    n_nodes = M + 1

    n_total_d = n_nodes * half
    H_global = np.zeros((n_total_d, n_total_d))

    A_inv_list = []
    for m in range(M):
        Qm, Am = _min_deriv_segment_matrices(float(Ts[m]), order=order, deriv_obj=deriv_obj)
        Am_inv = np.linalg.solve(Am, np.eye(n_c))
        A_inv_list.append(Am_inv)
        Rm = Am_inv.T @ Qm @ Am_inv

        idx = list(range(m * half, (m + 1) * half)) + list(range((m + 1) * half, (m + 2) * half))
        H_global[np.ix_(idx, idx)] += Rm

    H_global = 0.5 * (H_global + H_global.T)

    fixed_idx, fixed_vals = [], []
    v0 = np.zeros(3) if v0 is None else np.asarray(v0, float)
    a0 = np.zeros(3) if a0 is None else np.asarray(a0, float)
    v_end = np.zeros(3) if v_end is None else np.asarray(v_end, float)
    a_end = np.zeros(3) if a_end is None else np.asarray(a_end, float)
    fixed_vel_map = {} if fixed_vel_map is None else fixed_vel_map

    for k in range(n_nodes):
        fixed_idx.append(k * half)
        fixed_vals.append(wps[k])
        if k == 0:
            fixed_idx.extend([k * half + 1, k * half + 2])
            fixed_vals.extend([v0, a0])
            if half >= 4:
                fixed_idx.append(k * half + 3)
                fixed_vals.append(np.zeros(3))
        elif k == n_nodes - 1:
            fixed_idx.extend([k * half + 1, k * half + 2])
            fixed_vals.extend([v_end, a_end])
            if half >= 4:
                fixed_idx.append(k * half + 3)
                fixed_vals.append(np.zeros(3))
        elif k in fixed_vel_map:
            fixed_idx.append(k * half + 1)
            fixed_vals.append(np.asarray(fixed_vel_map[k], float))

    fixed_set = set(fixed_idx)
    free_idx = [i for i in range(n_total_d) if i not in fixed_set]

    d_F = np.asarray(fixed_vals, float)
    d_all = np.zeros((n_total_d, 3))
    d_all[fixed_idx] = d_F

    if free_idx:
        R_PP = H_global[np.ix_(free_idx, free_idx)]
        R_PF = H_global[np.ix_(free_idx, fixed_idx)]
        reg = 1e-11 * max(1.0, float(np.max(np.diag(R_PP))))
        d_P = np.linalg.solve(R_PP + reg * np.eye(len(free_idx)), -R_PF @ d_F)
        d_all[free_idx] = d_P

    coeffs_list = []
    for m in range(M):
        idx = list(range(m * half, (m + 1) * half)) + list(range((m + 1) * half, (m + 2) * half))
        c_norm = A_inv_list[m] @ d_all[idx]
        scales = np.array([float(Ts[m]) ** k for k in range(n_c)], float)[:, None]
        coeffs_list.append(c_norm / scales)
    return coeffs_list


def compute_apex_cut_pass_points(gates, max_offset=0.26):
    """在门平面安全半径 max_offset 内沿弯道内侧切弯，减小转弯曲率。"""
    gates = np.asarray(gates, float)
    centers = gates[:, :3].copy()
    normals, tangents, ups = axes(gates)
    n_g = len(gates)
    pass_pts = centers.copy()
    offsets_ab = np.zeros((n_g, 2))

    if max_offset <= 1e-6:
        return pass_pts, offsets_ab

    for i in range(n_g):
        p_prev = START if i == 0 else centers[i - 1]
        p_cur = centers[i]
        d_in = unit(p_cur - p_prev)
        d_out = unit(centers[i + 1] - p_cur) if i < n_g - 1 else normals[i]

        bisect = d_out - d_in
        # 反向双环优先沿上下门心连线往内收，压缩落差
        if i < n_g - 1 and (normals[i] @ normals[i + 1]) < -0.25:
            bisect = unit(centers[i + 1] - p_cur)
        elif i > 0 and (normals[i - 1] @ normals[i]) < -0.25:
            bisect = unit(centers[i - 1] - p_cur)

        a_proj = float(bisect @ tangents[i])
        b_proj = float(bisect @ ups[i])
        norm_ab = float(np.hypot(a_proj, b_proj))
        if norm_ab > 0.08:
            scale = min(1.0, norm_ab / 0.85) * max_offset
            alpha = (a_proj / norm_ab) * scale
            beta = (b_proj / norm_ab) * scale
            pass_pts[i] = p_cur + alpha * tangents[i] + beta * ups[i]
            offsets_ab[i] = [alpha, beta]

    return pass_pts, offsets_ab


def _check_segment_ring_conflicts(coeffs_list, durations, gate_wp_idx, gates, min_safe_clr=0.28):
    """检测轨迹各段与非相邻门实心圆盘或本门门框侧缘的干涉。"""
    centers = gates[:, :3]
    normals, _, _ = axes(gates)
    gate_by_wp = {wp_i: g_i for g_i, wp_i in enumerate(gate_wp_idx)}
    conflicts = []
    for m, (c, T) in enumerate(zip(coeffs_list, durations)):
        ts = np.linspace(0.0, float(T), max(22, int(np.ceil(T / 0.02)) + 1))
        P, _, _, _ = eval_poly_coeffs(c, ts)
        adj_gates = set()
        if m in gate_by_wp:
            adj_gates.add(gate_by_wp[m])
        if (m + 1) in gate_by_wp:
            adj_gates.add(gate_by_wp[m + 1])

        for gi in range(len(gates)):
            rel = P - centers[gi][None, :]
            d_par = rel @ normals[gi]
            rel_perp = rel - d_par[:, None] * normals[gi][None, :]
            d_perp = np.linalg.norm(rel_perp, axis=1)
            if gi not in adj_gates:
                # 非相邻门按实心禁入圆盘算净空，同时防擦框和误穿
                radial_out = np.maximum(0.0, d_perp - GATE_RING_RADIUS)
                clr = np.sqrt(d_par**2 + radial_out**2) - GATE_TUBE_PLUS_UAV
                k_min = int(np.argmin(clr))
                if float(clr[k_min]) < min_safe_clr:
                    conflicts.append((m, gi, float(clr[k_min]), P[k_min].copy()))
            else:
                clr = np.sqrt(d_par**2 + (d_perp - GATE_RING_RADIUS) ** 2) - GATE_TUBE_PLUS_UAV
                k_min = int(np.argmin(clr))
                if float(clr[k_min]) < 0.20:
                    conflicts.append((m, gi, float(clr[k_min]), P[k_min].copy()))
                sign_changes = int(np.sum((d_par[:-1] < 0.0) != (d_par[1:] < 0.0)))
                if sign_changes >= 2:
                    conflicts.append((m, gi, -0.5, P[len(P) // 2].copy()))
    return conflicts


def _estimate_safe_gate_velocities(wps, gate_wp_idx, gates, Ts, strict_gates=None):
    """估算各门安全过门速度（限制与法向夹角 <= 35°），极端门按法向直穿。"""
    normals, _, _ = axes(gates)
    strict_gates = set() if strict_gates is None else strict_gates
    vel_map = {}
    for gi, wi in enumerate(gate_wp_idx):
        n_g = normals[gi]
        if wi in strict_gates:
            spd_s = 3.2 if gates[gi, 2] < 1.55 else 4.2
            vel_map[wi] = spd_s * n_g
            continue
        v_in = (wps[wi] - wps[wi - 1]) / max(float(Ts[wi - 1]), 0.2)
        spd_in = float(np.linalg.norm(v_in))
        if wi < len(wps) - 1:
            v_out = (wps[wi + 1] - wps[wi]) / max(float(Ts[wi]), 0.2)
            spd_out = float(np.linalg.norm(v_out))
            d_in, d_out = unit(v_in), unit(v_out)
            v_dir = unit(d_in + d_out) if np.linalg.norm(d_in + d_out) > 1e-4 else n_g
            turn_cos = float(np.clip(d_in @ d_out, -1.0, 1.0))
            turn_factor = 0.65 + 0.35 * max(0.0, turn_cos)
            spd = float(np.clip(0.5 * (spd_in + spd_out) * turn_factor, 2.2, 9.5))
        else:
            v_dir = unit(v_in) if spd_in > 1e-6 else n_g
            spd = float(np.clip(spd_in, 2.5, 9.5))

        cos_a = float(v_dir @ n_g)
        min_cos = float(np.cos(np.deg2rad(35.0)))
        if cos_a < min_cos:
            v_perp = v_dir - cos_a * n_g
            n_perp = float(np.linalg.norm(v_perp))
            sin_lim = float(np.sin(np.deg2rad(35.0)))
            v_dir = min_cos * n_g + sin_lim * (v_perp / n_perp) if n_perp > 1e-6 else n_g
        vel_map[wi] = spd * v_dir
    return vel_map


def plan_min_snap(
    gates,
    max_offset=0.25,
    ext_dist=2.6,
    two_point_loop=False,
    acc_xy_lim=5.3,
    acc_z_up_lim=5.0,
    acc_z_dn_lim=3.8,
    jerk_lim=18.0,
    tau_lead_budget=0.15,
    eff_xy_lim=6.2,
    eff_z_up_lim=6.0,
    eff_z_dn_lim=4.4,
    post_finish_dist=4.5,
    n_iters=18,
    order=5,
    use_coord_opt=True,
    name="MinJerk_ApexCut_Opt",
):
    """全局 Minimum-Jerk/Snap 轨迹规划：安全切弯、反向双环外扩、时间优化与三维避框。"""
    gates = np.asarray(gates, float)
    normals, _, _ = axes(gates)
    deriv_obj = 3 if order == 5 else 4
    pass_pts, _ = compute_apex_cut_pass_points(gates, max_offset=max_offset)
    wps, gate_wp_idx, _ = _insert_reversal_guides(
        pass_pts, gates, ext_dist=ext_dist, two_point_loop=two_point_loop
    )

    # 终点门后追加延伸减速段，避免冲线前提前降速
    if post_finish_dist > 0.1:
        p_after = pass_pts[-1] + post_finish_dist * normals[-1]
        p_after[2] = max(0.8, p_after[2])
        wps = np.vstack([wps, p_after[None, :]])

    def _optimize_times_and_solve(cur_wps, cur_gate_wp_idx, fixed_vel_gates, strict_vel_gates):
        M = len(cur_wps) - 1
        seg_lens = np.linalg.norm(np.diff(cur_wps, axis=0), axis=1)
        Ts = np.maximum(0.40, seg_lens / 5.5)
        for m in range(M):
            turn_pen = 1.0
            if m > 0:
                c_prev = float(unit(cur_wps[m] - cur_wps[m - 1]) @ unit(cur_wps[m + 1] - cur_wps[m]))
                turn_pen = max(turn_pen, 1.0 + 0.35 * max(0.0, 1.0 - c_prev))
            if m < M - 1:
                c_next = float(unit(cur_wps[m + 1] - cur_wps[m]) @ unit(cur_wps[m + 2] - cur_wps[m + 1]))
                turn_pen = max(turn_pen, 1.0 + 0.35 * max(0.0, 1.0 - c_next))
            Ts[m] *= turn_pen
        Ts[0] = max(0.85, float(np.sqrt(2.0 * seg_lens[0] / 4.2)))

        coeffs = None
        for it in range(n_iters):
            fvel = {}
            if fixed_vel_gates:
                all_safe_v = _estimate_safe_gate_velocities(
                    cur_wps, cur_gate_wp_idx, gates, Ts, strict_gates=strict_vel_gates
                )
                for wi in fixed_vel_gates:
                    if wi in all_safe_v:
                        fvel[wi] = all_safe_v[wi]

            coeffs = solve_global_min_snap(
                cur_wps, Ts, order=order, deriv_obj=deriv_obj, fixed_vel_map=fvel
            )
            ratios = np.ones(M)
            for m in range(M):
                n_samp = max(14, int(np.ceil(Ts[m] / 0.035)) + 1)
                ts_local = np.linspace(0.0, Ts[m], n_samp)
                _, _, A, J = eval_poly_coeffs(coeffs[m], ts_local)
                r_ax = float(np.max(np.abs(A[:, 0]))) / acc_xy_lim
                r_ay = float(np.max(np.abs(A[:, 1]))) / acc_xy_lim
                r_az_u = max(0.0, float(np.max(A[:, 2]))) / acc_z_up_lim
                r_az_d = max(0.0, -float(np.min(A[:, 2]))) / acc_z_dn_lim
                r_j = (float(np.max(np.linalg.norm(J, axis=1))) / jerk_lim) ** (2.0 / 3.0)
                U_eff = A + tau_lead_budget * J
                r_ux = float(np.max(np.abs(U_eff[:, 0]))) / eff_xy_lim
                r_uy = float(np.max(np.abs(U_eff[:, 1]))) / eff_xy_lim
                r_uz_u = max(0.0, float(np.max(U_eff[:, 2]))) / eff_z_up_lim
                r_uz_d = max(0.0, -float(np.min(U_eff[:, 2]))) / eff_z_dn_lim
                ratios[m] = max(r_ax, r_ay, r_az_u, r_az_d, r_j, r_ux, r_uy, r_uz_u, r_uz_d, 0.30)

            if it < n_iters - 4:
                exp_step = 0.40 if it < 8 else 0.28
                Ts = np.maximum(0.28, Ts * np.clip(ratios**exp_step, 0.76, 1.28))
                v_avg = seg_lens / Ts
                if M >= 2 and v_avg[0] < 0.38 * v_avg[1]:
                    Ts[0] = seg_lens[0] / (0.42 * v_avg[1])
                for m in range(1, M - 1):
                    v_nb = 0.5 * (v_avg[m - 1] + v_avg[m + 1])
                    if v_avg[m] < 0.36 * v_nb:
                        Ts[m] = seg_lens[m] / (0.42 * v_nb)
            else:
                over = np.maximum(1.0, ratios)
                if np.max(over) <= 1.005:
                    break
                Ts = Ts * (over**0.52)

        fvel = {}
        if fixed_vel_gates:
            all_safe_v = _estimate_safe_gate_velocities(
                cur_wps, cur_gate_wp_idx, gates, Ts, strict_gates=strict_vel_gates
            )
            for wi in fixed_vel_gates:
                if wi in all_safe_v:
                    fvel[wi] = all_safe_v[wi]
        coeffs = solve_global_min_snap(
            cur_wps, Ts, order=order, deriv_obj=deriv_obj, fixed_vel_map=fvel
        )
        return coeffs, Ts

    def _coord_descent_refine(cur_wps, cur_gate_wp_idx, Ts_init, fixed_vel_gates, strict_vel_gates):
        """坐标下降压缩过门总时长，含单段缩放与相邻段耦合交换。"""
        Ts = Ts_init.copy()
        M = len(Ts)
        race_end = cur_gate_wp_idx[-1]

        def eval_T(T_vec):
            fvel = {}
            if fixed_vel_gates:
                all_safe_v = _estimate_safe_gate_velocities(
                    cur_wps, cur_gate_wp_idx, gates, T_vec, strict_gates=strict_vel_gates
                )
                for wi in fixed_vel_gates:
                    if wi in all_safe_v:
                        fvel[wi] = all_safe_v[wi]
            c_list = solve_global_min_snap(
                cur_wps, T_vec, order=order, deriv_obj=deriv_obj, fixed_vel_map=fvel
            )
            max_ov = 0.0
            for m in range(M):
                ts_s = np.linspace(0.0, float(T_vec[m]), 14)
                P, _, A, J = eval_poly_coeffs(c_list[m], ts_s)
                U = A + tau_lead_budget * J
                ov = max(
                    float(np.max(np.abs(A[:, 0]))) / acc_xy_lim,
                    float(np.max(np.abs(A[:, 1]))) / acc_xy_lim,
                    max(0.0, float(np.max(A[:, 2]))) / acc_z_up_lim,
                    max(0.0, -float(np.min(A[:, 2]))) / acc_z_dn_lim,
                    float(np.max(np.abs(U[:, 0]))) / eff_xy_lim,
                    float(np.max(np.abs(U[:, 1]))) / eff_xy_lim,
                    max(0.0, float(np.max(U[:, 2]))) / eff_z_up_lim,
                    max(0.0, -float(np.min(U[:, 2]))) / eff_z_dn_lim,
                    float(np.max(np.linalg.norm(J, axis=1))) / jerk_lim,
                )
                if float(np.min(P[:, 2])) < 0.65:
                    ov = max(ov, 2.0)
                if ov > max_ov:
                    max_ov = ov
            t_fin = float(np.sum(T_vec[:race_end]))
            pen = 0.0 if max_ov <= 1.0 else 50.0 * (max_ov - 1.0) ** 2 + 6.0 * (max_ov - 1.0)
            return t_fin + pen, c_list

        best_cost, best_c = eval_T(Ts)
        for step_frac in (0.15, 0.075, 0.035):
            for _ in range(3):
                improved = False
                cand = np.maximum(0.28, Ts * (1.0 - step_frac))
                c_val, c_poly = eval_T(cand)
                if c_val < best_cost - 5e-4:
                    Ts, best_cost, best_c = cand, c_val, c_poly
                    improved = True
                for m in range(M):
                    for mult in (1.0 - step_frac, 1.0 + step_frac):
                        cand = Ts.copy()
                        cand[m] = max(0.28, cand[m] * mult)
                        c_val, c_poly = eval_T(cand)
                        if c_val < best_cost - 5e-4:
                            Ts, best_cost, best_c = cand, c_val, c_poly
                            improved = True
                            break
                for m in range(M - 1):
                    for d1, d2 in ((1.0 + step_frac, 1.0 - 1.5 * step_frac), (1.0 - 1.5 * step_frac, 1.0 + step_frac)):
                        cand = Ts.copy()
                        cand[m] = max(0.28, cand[m] * d1)
                        cand[m + 1] = max(0.28, cand[m + 1] * d2)
                        c_val, c_poly = eval_T(cand)
                        if c_val < best_cost - 5e-4:
                            Ts, best_cost, best_c = cand, c_val, c_poly
                            improved = True
                            break
                if not improved:
                    break
        return best_c, Ts

    cur_wps = wps.copy()
    cur_gate_wp_idx = list(gate_wp_idx)
    fixed_vel_gates = set()
    strict_vel_gates = set()
    avoid_wp_by_gate = {}

    coeffs, Ts = _optimize_times_and_solve(cur_wps, cur_gate_wp_idx, fixed_vel_gates, strict_vel_gates)
    if use_coord_opt:
        coeffs, Ts = _coord_descent_refine(cur_wps, cur_gate_wp_idx, Ts, fixed_vel_gates, strict_vel_gates)
    traj = PiecewiseTrajectory(coeffs, Ts, cur_wps, cur_gate_wp_idx, gates, name=name)

    # 最多 10 轮几何安全修复（过门角、离地高度、非相邻门圆盘避让）
    for _repair in range(10):
        need_rerun = False
        for gi, wi in enumerate(cur_gate_wp_idx):
            tg = float(traj.cum_times[wi])
            _, vg, _, _ = traj.sample(tg)
            v_norm = float(np.linalg.norm(vg))
            vn = float(normals[gi] @ vg)
            if vn < 1.2 or (v_norm > 1e-6 and vn / v_norm < 0.75):
                if wi not in fixed_vel_gates:
                    fixed_vel_gates.add(wi)
                    need_rerun = True

        gate_by_wp = {wp_i: g_i for g_i, wp_i in enumerate(cur_gate_wp_idx)}
        floor_fixed = False
        for seg_m, (cm, Tm) in enumerate(zip(coeffs, Ts)):
            ts_f = np.linspace(0.0, float(Tm), max(16, int(np.ceil(Tm / 0.03)) + 1))
            Pf, _, _, _ = eval_poly_coeffs(cm, ts_f)
            if float(np.min(Pf[:, 2])) < 0.65:
                added_vel = False
                for cand_w in (seg_m, seg_m + 1):
                    if cand_w in gate_by_wp and cand_w not in strict_vel_gates:
                        fixed_vel_gates.add(cand_w)
                        strict_vel_gates.add(cand_w)
                        added_vel = True
                if not added_vel:
                    k_low = int(np.argmin(Pf[:, 2]))
                    lift_pt = Pf[k_low].copy()
                    lift_pt[2] = max(1.05, float(min(cur_wps[seg_m, 2], cur_wps[seg_m + 1, 2])) - 0.05)
                    ins_idx = seg_m + 1
                    cur_wps = np.vstack([cur_wps[:ins_idx], lift_pt[None, :], cur_wps[ins_idx:]])
                    cur_gate_wp_idx = [w + 1 if w >= ins_idx else w for w in cur_gate_wp_idx]
                    fixed_vel_gates = {w + 1 if w >= ins_idx else w for w in fixed_vel_gates}
                    strict_vel_gates = {w + 1 if w >= ins_idx else w for w in strict_vel_gates}
                    avoid_wp_by_gate = {k: (v + 1 if v >= ins_idx else v) for k, v in avoid_wp_by_gate.items()}
                need_rerun = True
                floor_fixed = True
                break

        conflicts = [] if floor_fixed else _check_segment_ring_conflicts(coeffs, Ts, cur_gate_wp_idx, gates, min_safe_clr=0.35)
        for seg_m, gi, clr, worst_pt in conflicts:
            if gi in (gate_by_wp.get(seg_m, -1), gate_by_wp.get(seg_m + 1, -1)):
                wi = cur_gate_wp_idx[gi]
                if wi not in fixed_vel_gates:
                    fixed_vel_gates.add(wi)
                    need_rerun = True
                elif wi not in strict_vel_gates:
                    cur_wps[wi] = gates[gi, :3].copy()
                    strict_vel_gates.add(wi)
                    need_rerun = True
                else:
                    pre_pt = gates[gi, :3] - 0.85 * normals[gi]
                    pre_pt[2] = max(0.85, pre_pt[2])
                    if np.linalg.norm(cur_wps[wi - 1] - pre_pt) > 0.45:
                        ins_idx = wi
                        cur_wps = np.vstack([cur_wps[:ins_idx], pre_pt[None, :], cur_wps[ins_idx:]])
                        cur_gate_wp_idx = [w + 1 if w >= ins_idx else w for w in cur_gate_wp_idx]
                        fixed_vel_gates = {w + 1 if w >= ins_idx else w for w in fixed_vel_gates}
                        strict_vel_gates = {w + 1 if w >= ins_idx else w for w in strict_vel_gates}
                        avoid_wp_by_gate = {k: (v + 1 if v >= ins_idx else v) for k, v in avoid_wp_by_gate.items()}
                        need_rerun = True
                if need_rerun:
                    break
            else:
                c_g, n_g = gates[gi, :3], normals[gi]
                rel = worst_pt - c_g
                d_par = float(rel @ n_g)
                rel_perp = rel - d_par * n_g
                r_perp = float(np.linalg.norm(rel_perp))
                push_rad = (rel_perp / r_perp) if r_perp > 1e-4 else np.array([0.0, 0.0, 1.0])
                sign_par = -1.0 if d_par <= 0.0 else 1.0
                cand_axial = worst_pt + (sign_par * 1.05 - d_par) * n_g
                cand_axial[2] = max(0.95, cand_axial[2])
                axial_ok = True
                if seg_m in gate_by_wp:
                    g_prev = gate_by_wp[seg_m]
                    if float((cand_axial - cur_wps[seg_m]) @ normals[g_prev]) < 0.75:
                        axial_ok = False
                cand_radial = c_g + d_par * n_g + max(1.75, r_perp + 0.55) * push_rad
                cand_radial[2] = max(0.95, cand_radial[2])
                cand_over = c_g + np.array([0.0, 0.0, 1.75])
                chord_mid = 0.5 * (cur_wps[seg_m] + cur_wps[seg_m + 1])

                cands = [cand_radial, cand_over]
                if axial_ok:
                    cands.append(cand_axial)
                valid_cands = []
                for cc in cands:
                    ok = True
                    if seg_m in gate_by_wp:
                        g_prev = gate_by_wp[seg_m]
                        if float((cc - cur_wps[seg_m]) @ normals[g_prev]) < 0.65:
                            ok = False
                    if (seg_m + 1) in gate_by_wp:
                        g_next = gate_by_wp[seg_m + 1]
                        if float((cur_wps[seg_m + 1] - cc) @ normals[g_next]) < 0.65:
                            ok = False
                    if ok:
                        valid_cands.append(cc)
                pool = valid_cands if valid_cands else cands
                safe_pt = min(pool, key=lambda pt: float(np.linalg.norm(pt - chord_mid)))

                if gi in avoid_wp_by_gate:
                    aw_i = avoid_wp_by_gate[gi]
                    cur_wps[aw_i] = 0.5 * (cur_wps[aw_i] + safe_pt) + 0.30 * push_rad
                    cur_wps[aw_i, 2] = max(0.95, cur_wps[aw_i, 2])
                else:
                    ins_idx = seg_m + 1
                    cur_wps = np.vstack([cur_wps[:ins_idx], safe_pt[None, :], cur_wps[ins_idx:]])
                    cur_gate_wp_idx = [w + 1 if w >= ins_idx else w for w in cur_gate_wp_idx]
                    fixed_vel_gates = {w + 1 if w >= ins_idx else w for w in fixed_vel_gates}
                    strict_vel_gates = {w + 1 if w >= ins_idx else w for w in strict_vel_gates}
                    avoid_wp_by_gate = {k: (v + 1 if v >= ins_idx else v) for k, v in avoid_wp_by_gate.items()}
                    avoid_wp_by_gate[gi] = ins_idx
                need_rerun = True
                break

        if not need_rerun:
            break
        coeffs, Ts = _optimize_times_and_solve(cur_wps, cur_gate_wp_idx, fixed_vel_gates, strict_vel_gates)
        if use_coord_opt and _repair <= 2:
            coeffs, Ts = _coord_descent_refine(cur_wps, cur_gate_wp_idx, Ts, fixed_vel_gates, strict_vel_gates)
        traj = PiecewiseTrajectory(coeffs, Ts, cur_wps, cur_gate_wp_idx, gates, name=name)

    # 末轮逐段加速度兜底检查
    for _ in range(4):
        need_fix = False
        for m in range(len(Ts)):
            n_samp = max(20, int(np.ceil(Ts[m] / 0.02)) + 1)
            _, _, A, _ = eval_poly_coeffs(coeffs[m], np.linspace(0.0, Ts[m], n_samp))
            ov = max(
                float(np.max(np.abs(A[:, 0]))) / 6.75,
                float(np.max(np.abs(A[:, 1]))) / 6.75,
                max(0.0, float(np.max(A[:, 2]))) / 6.70,
                max(0.0, -float(np.min(A[:, 2]))) / 4.75,
            )
            if ov > 1.0:
                Ts[m] *= float(np.sqrt(ov) * 1.02)
                need_fix = True
        if not need_fix:
            break
        fvel = {}
        if fixed_vel_gates:
            all_safe_v = _estimate_safe_gate_velocities(
                cur_wps, cur_gate_wp_idx, gates, Ts, strict_gates=strict_vel_gates
            )
            for wi in fixed_vel_gates:
                if wi in all_safe_v:
                    fvel[wi] = all_safe_v[wi]
        coeffs = solve_global_min_snap(
            cur_wps, Ts, order=order, deriv_obj=deriv_obj, fixed_vel_map=fvel
        )

    return PiecewiseTrajectory(coeffs, Ts, cur_wps, cur_gate_wp_idx, gates, name=name)
