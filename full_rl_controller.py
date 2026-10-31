"""
full_rl_controller.py -- FullRLController: runs the trained "complete RL"
policy (full_rl_policy_weights.py, exported by export_full_rl_policy.py)
against the REAL PyBullet camera (not the analytic vision stand-in
full_rl_env.py uses during training), exposing the same
.calculate_forces(camera_frame, drone_pos, drone_ori, drone_vel) interface
FlightController does, so local_arena.py can drive either controller with
no changes to the simulation loop itself.

Uses controller.py's real ArucoTracker + RoverKF (the SAME vision/state-
estimation stack the hand-coded/hybrid controller uses) so this is a fair,
apples-to-apples comparison: the only difference between "hybrid" and
"full_rl" at runtime is what decides the acceleration command, not what
the drone can see.
"""
import numpy as np

from controller import (Camera, ArucoTracker, RoverKF, NumpyPolicy, quat_to_R, vee,
                         accel_to_motor_forces, DT)
from full_rl_constants import OBS_DIM_FULL, MAX_AXY, MAX_AZ

try:
    from full_rl_policy_weights import WEIGHTS_FULL_RL
except Exception:
    WEIGHTS_FULL_RL = None


class FullRLController:
    def __init__(self):
        if WEIGHTS_FULL_RL is None:
            raise RuntimeError(
                "full_rl_policy_weights.py not found -- train and export it first:\n"
                "    python train_full_rl.py\n"
                "    python export_full_rl_policy.py full_rl_landing.zip")
        self.cam = Camera()
        self.tracker = ArucoTracker(self.cam)
        self.kf = RoverKF()
        self.policy = NumpyPolicy(WEIGHTS_FULL_RL)
        self.R_prev, self.W = None, np.zeros(3)
        self.k = 0
        self.state = None    # no hand-coded state machine here; kept None so
        self.info = {}       # local_arena.py's HUD overlay just skips it cleanly

    def calculate_forces(self, camera_frame, drone_pos, drone_ori, drone_vel):
        pos = np.asarray(drone_pos, dtype=float)
        vel = np.asarray(drone_vel, dtype=float)
        R = quat_to_R(drone_ori)
        self.k += 1

        if self.R_prev is None:
            self.W = np.zeros(3)
        else:
            M = self.R_prev.T @ R
            self.W = vee(0.5 * (M - M.T)) / DT
        self.R_prev = R.copy()

        if camera_frame is not None:
            h, w = camera_frame.shape[:2]
            if (w, h) != (self.cam.w, self.cam.h):
                self.cam = Camera(w, h)
                self.tracker.cam = self.cam
            det = self.tracker.detect(camera_frame, pos, R)
            meas = det["center_w"] if det is not None else None
        else:
            meas = None

        self.kf.predict()
        if meas is not None:
            if self.kf.init and self.kf.t_since > 3.0:
                self.kf.reset()
            if (not self.kf.init) or np.linalg.norm(meas - self.kf.x[:, 0]) < 1.5:
                self.kf.update(meas)
        age = self.kf.t_since if self.kf.init else 99.0
        if self.kf.init:
            p_r, v_r = self.kf.x[:, 0].copy(), self.kf.x[:, 1].copy()
        else:
            p_r, v_r = pos[:2].copy(), np.zeros(2)
        e_p, e_v = p_r - pos[:2], v_r - vel[:2]

        roll_ish, pitch_ish = R[2, 0], R[2, 1]
        obs = np.array([
            pos[2], vel[0], vel[1], vel[2],
            roll_ish, pitch_ish, self.W[0], self.W[1], self.W[2],
            e_p[0], e_p[1], e_v[0], e_v[1],
            min(age, 3.0),
        ], dtype=np.float32)
        assert obs.shape[0] == OBS_DIM_FULL

        action = np.clip(self.policy(obs), -1, 1)
        a_xy, a_z = action[:2] * MAX_AXY, float(action[2]) * MAX_AZ
        tilt_lim = 0.5 if pos[2] > 1.0 else 0.25
        f = accel_to_motor_forces(a_xy, a_z, R, self.W, tilt_lim)

        self.info = dict(e_xy=float(np.linalg.norm(e_p)), age=float(age))
        if self.k % 120 == 0:
            print(f"t={self.k*DT:5.1f}s [full_rl] e_xy={self.info['e_xy']:.2f} age={age:.2f} z={pos[2]:.2f}")
        return f
