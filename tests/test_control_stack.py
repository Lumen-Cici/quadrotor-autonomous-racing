#!/usr/bin/env python3
"""Unit & integration tests for 9D DOB-KF, Minimum-Jerk 12-ring planner, and LQR/FF controller."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.controller import OptimalTrackController, solve_dlqr_1d, solve_finite_lqt_1d  # noqa: E402
from src.estimator import AugmentedDOBEstimator9D, KalmanEstimator6D  # noqa: E402

try:
    import mujoco  # noqa: F401
    from src.pilot import Pilot  # noqa: E402
    from src.planner import plan_min_snap  # noqa: E402

    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


class TestQuadrotorRacingStack(unittest.TestCase):
    def test_dob9_and_kf6_estimators(self) -> None:
        kf6 = KalmanEstimator6D(ts=0.02, sigma_a=0.22, sigma_y=0.04, adaptive_r=True)
        dob9 = AugmentedDOBEstimator9D(ts=0.02, sigma_y=0.04, sigma_d_rw=1.0, adaptive_r=True)

        p0 = np.array([0.0, 0.0, 1.5])
        for est in (kf6, dob9):
            res = est.update(p0, np.zeros(3), np.zeros(3))
            p_hat, v_hat = res[0], res[1]
            self.assertEqual(p_hat.shape, (3,))
            self.assertEqual(v_hat.shape, (3,))
            # Handle measurement dropout (y=None)
            res2 = est.update(None, np.array([0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]))
            self.assertTrue(np.isfinite(res2[0]).all() and np.isfinite(res2[1]).all())

    def test_lqr_and_lqt_stability(self) -> None:
        K, _, eigs = solve_dlqr_1d(0.02, q_p=28.0, q_v=6.5, r_u=1.0)
        self.assertEqual(K.shape, (1, 2))
        self.assertLess(float(np.max(np.abs(eigs))), 1.0)

        K_seq = solve_finite_lqt_1d(0.02, horizon=50, q_p=28.0, q_v=6.5, r_u=1.0)
        self.assertEqual(K_seq.shape, (50, 2))
        self.assertTrue(np.isfinite(K_seq).all())

        ctrl = OptimalTrackController(ts=0.02, use_inner_ff=True, use_dob_ff=True)
        self.assertTrue(np.isfinite(ctrl.K_xy).all() and np.isfinite(ctrl.K_z).all())
        u_out = ctrl.compute(0, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
        self.assertEqual(u_out.shape, (3,))
        self.assertTrue(np.isfinite(u_out).all())

    @unittest.skipUnless(HAS_MUJOCO, "Requires mujoco package")
    def test_12_ring_planner_and_pilot_step(self) -> None:
        gates = np.asarray(json.loads((REPO_DIR / "config" / "map.json").read_text(encoding="utf-8-sig")), dtype=float)
        self.assertEqual(gates.shape, (12, 5))
        params = json.loads((REPO_DIR / "config" / "parameters.yaml").read_text(encoding="utf-8-sig"))

        traj = plan_min_snap(gates, use_coord_opt=False)
        self.assertGreater(traj.total_time, 5.0)

        pilot = Pilot(gates, params)
        u = pilot.step(0.0, 0, np.array([0.0, 0.0, 1.5]), np.zeros(3), None)
        self.assertEqual(u.shape, (3,))
        self.assertTrue(np.isfinite(u).all())


if __name__ == "__main__":
    unittest.main()
