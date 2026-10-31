"""
full_rl_env.py -- the "complete RL" environment: unlike train_env.LandingEnv
(where RL only outputs a small residual CORRECTION on top of a hand-coded
SEARCH/TRACK/DESCEND state machine + cascaded PID), here the policy directly
outputs the full desired acceleration command every control step. There is
NO hand-coded state machine and NO hand-tuned position/velocity PID in this
env's control path at all -- the policy alone has to learn, purely from
reward, when to search for the rover, when/how to close in and track it,
when it's safe to descend, and -- critically -- when tracking has been lost
for long enough that the right move is a controlled, gentle EMERGENCY
LANDING instead of continuing to chase or hovering forever.

The one piece that is NOT learned is low-level rigid-body attitude
stabilization: the policy's output (a_xy, a_z) -- a desired acceleration,
not raw motor PWM -- is converted to actual rotor forces by
controller.accel_to_motor_forces(), the exact same geometric-control +
mixer physics used by the hand-coded controller. This is a deliberate,
disclosed design choice: learning to keep a quadrotor upright from raw
per-motor torques, from scratch, on top of ALSO learning search/track/
descend/emergency-land decision-making, is enormously harder to train and
isn't really "landing intelligence" anyway -- it's rigid-body physics that
is identical regardless of who/what is flying. Everything that actually
constitutes "landing behavior" (target acquisition, tracking, descent
timing, abort-to-safety) is 100% policy-owned here.

Observation (14-dim, see _build_obs): own height/velocity/tilt/angular
velocity, KF-filtered rover-relative position & velocity, and an explicit
"age" (seconds since last real detection) -- the signal the policy needs to
learn "I've lost the target" and change strategy.

Reward: tracking + aligned-descent shaping similar to train_env.LandingEnv,
PLUS a distinct, smaller-than-full-success bonus for a gentle, controlled
touchdown ANYWHERE while the target has been lost for a while (a genuine
"emergency landing", rewarded as clearly better than crashing chasing a
ghost or hovering out the clock) -- see EMERGENCY_AGE_THRESH / the reward
block in step().

To make sure the policy actually SEES enough lost-target episodes to learn
this (rather than it being a rare edge case), the rover trajectory here
additionally supports a --escape event (see random_traj_escape): with some
probability the rover accelerates hard and permanently leaves the
drone's initial vicinity, on top of train_env.py's existing jerk events.
"""
import math
import numpy as np
import pybullet as p
import pybullet_data
import gymnasium as gym
from gymnasium import spaces

from controller import (quat_to_R, vee, accel_to_motor_forces, Camera, RoverKF,
                         CAM_OFFSET_B, MARKER_Z, DT, L_ARM, MASS, G, F_MAX)
from train_env import spawn_rover, spawn_drone, arena_traj, random_traj, traj_vel

from full_rl_constants import OBS_DIM_FULL, MAX_AXY, MAX_AZ, EMERGENCY_AGE_THRESH


def random_traj_escape(rng, s, escape_prob=0.35):
    """Wraps train_env.random_traj, occasionally replacing it with a rover
    that, after a random delay, accelerates hard in one direction and keeps
    going -- i.e. permanently leaves the drone's vicinity, rather than the
    bounded/returning jerk events train_env.random_traj already has. This
    guarantees the policy regularly experiences genuinely-unrecoverable
    tracking loss, not just brief dropouts, so it has a real reason to learn
    the emergency-landing behavior instead of always eventually reacquiring."""
    tr = random_traj(rng, s)
    if rng.random() < escape_prob:
        tr["jerk_t"] = float(rng.uniform(3.0, 10.0))
        ang = rng.uniform(0, 2 * np.pi)
        speed = rng.uniform(2.0, 3.5)
        tr["jerk_dv"] = (speed * math.cos(ang), speed * math.sin(ang))
        tr["drift"] = (tr["drift"][0] + 0.3 * speed * math.cos(ang),
                        tr["drift"][1] + 0.3 * speed * math.sin(ang))
    return tr


class FullRLLandingEnv(gym.Env):
    """One env per process (own pybullet DIRECT/GUI client) -- use SubprocVecEnv."""

    def __init__(self, decim=8, max_time=25.0, ramp_steps=150_000,
                 fixed_difficulty=None, arena=False, seed=None, gui=False, world="local_arena.py"):
        super().__init__()
        self.decim, self.max_time, self.ramp_steps = decim, max_time, ramp_steps
        from rl_runtime import normalize_world, world_has_wind
        self.fixed_difficulty, self.arena = fixed_difficulty, arena
        self.world = normalize_world(world)
        self.wind_enabled = world_has_wind(self.world)
        self.rng = np.random.default_rng(seed)
        self.steps_done = 0
        self.wind_current = np.zeros(3, dtype=np.float64)
        self.wind_target = np.zeros(3, dtype=np.float64)
        self.wind_tick = 0
        self.cam = Camera()
        self.observation_space = spaces.Box(-10.0, 10.0, (OBS_DIM_FULL,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

    def _difficulty(self):
        if self.fixed_difficulty is not None:
            return self.fixed_difficulty
        return min(1.0, 0.25 + 0.75 * self.steps_done / self.ramp_steps)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        d = self._difficulty()
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.loadURDF("plane.urdf")
        if self.arena:
            self.traj, rov0, off, z0, eul = arena_traj(), np.zeros(2), np.zeros(2), 3.0, [0, 0, 0]
        else:
            self.traj = random_traj_escape(self.rng, 0.3 + 0.7 * d)
            rov0 = self.rng.uniform(-1, 1, 2)
            off = self.rng.uniform(-1, 1, 2) * (0.3 + 0.9 * d)
            z0 = self.rng.uniform(2.5, 3.5)
            eul = [self.rng.uniform(-.1, .1), self.rng.uniform(-.1, .1), self.rng.uniform(-.3, .3)]
        self.rover = spawn_rover(rov0)
        self.drone = spawn_drone([rov0[0] + off[0], rov0[1] + off[1], z0])
        p.resetBasePositionAndOrientation(self.drone, [rov0[0] + off[0], rov0[1] + off[1], z0],
                                          p.getQuaternionFromEuler(eul))
        self.t, self.z_prev, self.prev_action = 0.0, z0, np.zeros(3)
        self.wind_current[:] = 0.0
        self.wind_target[:] = 0.0
        self.wind_tick = 0
        self.kf = RoverKF()
        self.R_prev, self.W = None, np.zeros(3)
        self._advance(np.zeros(3))
        return self._obs(), {}

    def _vision(self, pos, R):
        """Same analytic ArUco stand-in as train_env.LandingEnv: all 4
        marker corners must project inside the image, plus small dropout."""
        if self.rng.random() < 0.02:
            return None
        rp, rq = p.getBasePositionAndOrientation(self.rover)
        Rr = quat_to_R(rq)
        for cx, cy in 0.4 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]):
            uv = self.cam.project(np.array(rp) + Rr @ np.array([cx, cy, 0.054]), pos, R)
            if uv is None or not (6 < uv[0] < self.cam.w - 6 and 6 < uv[1] < self.cam.h - 6):
                return None
        h = max(pos[2] + CAM_OFFSET_B[2] - MARKER_Z, 0.1)
        return np.array(rp[:2]) + self.rng.normal(0, 0.004 + 0.004 * h, 2)

    def _build_obs(self, pos, R, vel, e_p, e_v, age):
        roll_ish, pitch_ish = R[2, 0], R[2, 1]   # cheap tilt proxies, no trig needed
        return np.array([
            pos[2], vel[0], vel[1], vel[2],
            roll_ish, pitch_ish, self.W[0], self.W[1], self.W[2],
            e_p[0], e_p[1], e_v[0], e_v[1],
            min(age, 3.0),
        ], dtype=np.float32)

    def _obs(self):
        return self._last_obs

    def _score(self):
        pos, quat = p.getBasePositionAndOrientation(self.drone)
        vel, _ = p.getBaseVelocity(self.drone)
        rp, _ = p.getBasePositionAndOrientation(self.rover)
        e = math.hypot(pos[0] - rp[0], pos[1] - rp[1])
        if pos[2] < 0.08:
            return "ground"
        if pos[2] <= 0.16:
            eu = p.getEulerFromQuaternion(quat)
            tilt_ok = max(abs(eu[0]), abs(eu[1])) <= 0.52
            vz_ok = vel[2] >= -0.65
            settled = self.t > 2.0 and abs(vel[2]) < 0.05
            if e < 0.5:                          # touched down ON/near the rover
                if not vz_ok:
                    return "fast"
                if not tilt_ok:
                    return "tilt"
                if settled:
                    return "success"
            else:                                 # touched down AWAY from the rover
                if not (vz_ok and tilt_ok):
                    return "fast" if not vz_ok else "tilt"
                if settled:
                    return "emergency_landed"
        return None

    def _apply_world_wind(self, pos):
        """Apply the same smooth random gust model as local_arena_wind.py."""
        if not self.wind_enabled:
            return
        if self.wind_tick % 120 == 0:
            self.wind_target[:] = [
                self.rng.uniform(-2.0, 2.0),
                self.rng.uniform(-2.0, 2.0),
                self.rng.uniform(-0.5, 0.5),
            ]
        self.wind_current += 0.02 * (self.wind_target - self.wind_current)
        p.applyExternalForce(
            self.drone, -1, self.wind_current.tolist(), pos.tolist(), p.WORLD_FRAME
        )
        self.wind_tick += 1

    def _advance(self, action):
        status = None
        a_xy = action[:2] * MAX_AXY
        a_z = action[2] * MAX_AZ
        for _ in range(self.decim):
            p.resetBaseVelocity(self.rover, [*traj_vel(self.traj, self.t), 0])
            pos, quat = p.getBasePositionAndOrientation(self.drone)
            vel, _ = p.getBaseVelocity(self.drone)
            R = quat_to_R(quat)
            if self.R_prev is None:
                self.W = np.zeros(3)
            else:
                M = self.R_prev.T @ R
                self.W = vee(0.5 * (M - M.T)) / DT
            self.R_prev = R.copy()

            self.kf.predict()
            meas = self._vision(np.array(pos), R)
            if meas is not None:
                if self.kf.init and self.kf.t_since > 3.0:
                    self.kf.reset()
                if (not self.kf.init) or np.linalg.norm(meas - self.kf.x[:, 0]) < 1.5:
                    self.kf.update(meas)
            age = self.kf.t_since if self.kf.init else 99.0
            if self.kf.init:
                p_r, v_r = self.kf.x[:, 0].copy(), self.kf.x[:, 1].copy()
            else:
                p_r, v_r = np.array(pos[:2]), np.zeros(2)
            e_p, e_v = p_r - np.array(pos[:2]), v_r - np.array(vel[:2])

            tilt_lim = 0.5 if pos[2] > 1.0 else 0.25
            f = accel_to_motor_forces(a_xy, a_z, R, self.W, tilt_lim)
            self._apply_world_wind(np.asarray(pos, dtype=np.float64))
            for fi, r in zip(f, ([L_ARM, L_ARM, 0], [-L_ARM, L_ARM, 0], [L_ARM, -L_ARM, 0], [-L_ARM, -L_ARM, 0])):
                p.applyExternalForce(self.drone, -1, [0, 0, fi], r, p.LINK_FRAME)
            p.stepSimulation()
            self.t += DT
            self._last_obs = self._build_obs(np.array(pos), R, np.array(vel), e_p, e_v, age)
            self._last_age = age
            status = self._score()
            if status:
                break
        return status

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        status = self._advance(action)
        self.steps_done += 1

        pos, quat = p.getBasePositionAndOrientation(self.drone)
        vel, _ = p.getBaseVelocity(self.drone)
        rp, _ = p.getBasePositionAndOrientation(self.rover)
        rv, _ = p.getBaseVelocity(self.rover)
        R = quat_to_R(quat)
        e = math.hypot(pos[0] - rp[0], pos[1] - rp[1])
        vrel = math.hypot(vel[0] - rv[0], vel[1] - rv[1])
        tilt = math.acos(float(np.clip(R[2, 2], -1, 1)))
        age = self._last_age

        # tracking shaping only really means anything while the target is
        # plausibly recoverable; fade it out as age grows so the policy
        # isn't punished for "failing to track" something it can no longer see
        track_w = math.exp(-(age / 1.5) ** 2)
        r = track_w * (0.5 * math.exp(-(e / 0.3) ** 2) + 0.25 * math.exp(-(vrel / 0.5) ** 2))
        r -= 0.5 * tilt
        r -= 0.02 * float(action @ action) + 0.05 * float(np.sum((action - self.prev_action) ** 2))

        descending_and_aligned = (pos[2] < self.z_prev) and (e < 0.3) and (age < 1.0)
        if descending_and_aligned:
            r += 10.0 * (self.z_prev - pos[2])
        # gentle credit for descending in a controlled way even once the
        # target is lost -- exactly the behavior we want it to discover
        if age > EMERGENCY_AGE_THRESH and pos[2] < self.z_prev and abs(vel[2]) < 0.5:
            r += 2.0 * (self.z_prev - pos[2])

        terminated = status is not None
        if status == "success":
            r += 50.0 + 100.0 * math.exp(-(e / 0.2) ** 2)
        elif status == "emergency_landed":
            # meaningfully positive -- this IS the correct behavior once the
            # target is genuinely gone -- but well below a real success, and
            # only actually earned if age shows the target really was lost
            # (not just "gave up early"; see _score -- reaching this branch
            # at all already required tilt/vz to be safe).
            bonus = 40.0 if age > EMERGENCY_AGE_THRESH else 5.0
            r += bonus
        elif terminated:
            r -= 100.0
        truncated = (not terminated) and self.t >= self.max_time
        if truncated:
            r -= 20.0

        self.prev_action, self.z_prev = action.copy(), pos[2]
        info = dict(status=status, err=e, age=age, t=self.t)
        return self._obs(), float(r), terminated, truncated, info

    def close(self):
        if p.isConnected():
            p.disconnect()
