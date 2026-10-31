"""
train_pid_rl.py -- finds the best cascaded-PID/attitude gains for
controller.py using genuine reinforcement learning (PPO), as opposed to
gain_search.py's CMA-ES (an evolutionary strategy -- also a legitimate
black-box optimizer, kept as-is, but NOT technically RL). This script
formulates gain-tuning as a one-step-per-episode contextual bandit: the
"observation" is a constant, the "action" is a normalized 10-vector decoded
into the real gain values (same names/bounds as gain_search.py, reused
directly from there so the two approaches search exactly the same space),
and the "reward" is the total return of one full randomized landing
rollout in train_env.LandingEnv with those gains applied and NO RL residual
(use_rl=False) -- i.e. the SAME fitness gain_search.py uses, just optimized
by policy-gradient (PPO) instead of evolution.

Why this is a reasonable use of PPO even though there's no real sequential
decision-making within an "episode": SB3's PPO reduces cleanly to a
REINFORCE-style bandit optimizer when n_steps=1 conceptually (episodes
terminate immediately after one action), and reusing the exact same
library/algorithm as the rest of this project (rather than writing a
bespoke REINFORCE loop) keeps the codebase consistent and the run
comparable to train.py / train_full_rl.py.

Writes best_gains_rl.json (controller.py's GAIN_OVERRIDE_PATH mechanism
picks this up when pointed at it -- see local_arena.py --policy pid_rl)
plus live progress to results/run_pid_rl_<timestamp>/run_manifest.json, and
saves the trained bandit policy itself as ppo_pid_gains.zip.

Usage:
    python train_pid_rl.py --timesteps 20000 --envs 4 --episodes-per-eval 3
"""
import argparse
import json
import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from gain_search import GAIN_NAMES, GAIN_BOUNDS, _clip_vector  # reuse the exact same search space
import results_utils as ru
from rl_runtime import normalize_world, resolve_device, describe_world

LO = np.array([GAIN_BOUNDS[n][0] for n in GAIN_NAMES])
HI = np.array([GAIN_BOUNDS[n][1] for n in GAIN_NAMES])


def _apply_gains(gains):
    import controller as C
    for k, v in gains.items():
        setattr(C, k, v)


def _rollout_reward(gains, seed, difficulty, world):
    import controller as C
    from train_env import LandingEnv
    _apply_gains(gains)
    env = LandingEnv(controller_factory=lambda: C.FlightController(use_rl=False),
                      fixed_difficulty=difficulty, seed=seed, gui=False, world=world)
    env.reset(seed=seed)
    total_r, done = 0.0, False
    while not done:
        _, r, term, trunc, _ = env.step(np.zeros(3, dtype=np.float32))
        total_r += r
        done = term or trunc
    env.close()
    return total_r


class PidGainBanditEnv(gym.Env):
    """One-step-per-episode contextual bandit: action -> gain vector,
    reward -> mean of --episodes-per-eval randomized LandingEnv rollouts
    with those gains. Each `step()` internally runs full PyBullet rollouts,
    so this is slow per-step by RL standards (seconds, not milliseconds) --
    that's expected and fine for gain search, just don't expect PPO's usual
    throughput here."""

    def __init__(self, episodes_per_eval=3, difficulty=1.0, seed=None, world="local_arena.py"):
        super().__init__()
        self.episodes_per_eval, self.difficulty = episodes_per_eval, difficulty
        self.world = normalize_world(world)
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (len(GAIN_NAMES),), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        x = LO + (np.clip(action, -1, 1) + 1) / 2 * (HI - LO)
        gains = _clip_vector(x)
        seeds = [int(self.rng.integers(0, 1_000_000)) for _ in range(self.episodes_per_eval)]
        rewards = [_rollout_reward(gains, s, self.difficulty, self.world) for s in seeds]
        mean_r = float(np.mean(rewards))
        info = dict(gains=gains, mean_reward=mean_r)
        return np.zeros(1, np.float32), mean_r, True, False, info   # terminates every step -- 1-step episodes


def make_env(rank, seed, episodes_per_eval, difficulty, world):
    def _f():
        return PidGainBanditEnv(episodes_per_eval=episodes_per_eval, difficulty=difficulty, seed=seed + rank, world=world)
    return _f


class BestGainsCallback(BaseCallback):
    """Tracks the best (gains, reward) seen across every rollout -- exactly
    gain_search.py's "best-so-far, safe to Ctrl+C" behavior -- and mirrors
    progress into run_manifest.json for the GUI dashboard."""

    def __init__(self, run_dir, out_path, total_timesteps, every=1, verbose=0):
        super().__init__(verbose)
        self.run_dir, self.out_path, self.total_timesteps, self.every = run_dir, out_path, total_timesteps, every
        self.best_reward, self.best_gains = -float("inf"), None
        self.t0 = time.time()
        self.recent_rewards = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "mean_reward" not in info:
                continue
            self.recent_rewards.append(info["mean_reward"])
            self.recent_rewards = self.recent_rewards[-200:]
            if info["mean_reward"] > self.best_reward:
                self.best_reward, self.best_gains = info["mean_reward"], info["gains"]
                with open(self.out_path, "w") as f:
                    json.dump(self.best_gains, f, indent=2)

        if self.num_timesteps % self.every == 0:
            ru.write_manifest(
                self.run_dir, kind="pid_rl",
                timesteps_done=self.num_timesteps, total_timesteps=self.total_timesteps,
                progress=self.num_timesteps / self.total_timesteps,
                elapsed_s=time.time() - self.t0,
                mean_reward_recent=(float(np.mean(self.recent_rewards)) if self.recent_rewards else None),
                best_reward_ever=self.best_reward,
                best_gains=self.best_gains,
            )
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=20_000,
                     help="each 'timestep' here is one full landing rollout per env, so this is "
                          "much smaller than train.py's timestep counts -- 20k*envs rollouts total")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--episodes-per-eval", type=int, default=3,
                     help="randomized rollouts averaged per gain-vector evaluation")
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_gains_rl.json")
    ap.add_argument("--world", choices=["local_arena.py", "local_arena_wind.py"],
                    default="local_arena.py",
                    help="Training world/profile to reproduce.")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="PPO neural-network device. 'cuda' requires CUDA-enabled PyTorch.")
    a = ap.parse_args()

    world = normalize_world(a.world)
    device = resolve_device(a.device)
    print(f"Training world: {describe_world(world)}")
    print(f"Parallel PyBullet environments: {a.envs} (CPU workers)")
    print(f"PPO optimizer/policy device: {device}")

    run_dir = ru.new_run_dir("pid_rl")
    ru.write_manifest(run_dir, kind="pid_rl", status="starting",
                       timesteps_done=0, total_timesteps=a.timesteps, progress=0.0,
                       world=world, device=device)

    venv = SubprocVecEnv([make_env(i, a.seed, a.episodes_per_eval, a.difficulty, world) for i in range(a.envs)])

    model = PPO("MlpPolicy", venv, n_steps=max(4, 16 // a.envs), batch_size=max(4, 16),
                n_epochs=4, gamma=0.0, gae_lambda=1.0, learning_rate=1e-3, clip_range=0.3,
                ent_coef=0.01, policy_kwargs=dict(net_arch=dict(pi=[32], vf=[32]), log_std_init=-0.5),
                tensorboard_log="runs", verbose=1, device=device, seed=a.seed)
    # gamma=0 is deliberate: episodes are exactly 1 step, so there is no
    # future return to discount -- this is a pure bandit, not a sequential MDP.

    cb = BestGainsCallback(run_dir, a.out, a.timesteps, every=max(1, a.envs))

    try:
        model.learn(total_timesteps=a.timesteps, callback=cb, progress_bar=False)
    finally:
        model.save("ppo_pid_gains")
        venv.close()
        ru.write_summary(run_dir, kind="pid_rl", timesteps_done=model.num_timesteps,
                          total_timesteps=a.timesteps, best_reward=cb.best_reward,
                          best_gains=cb.best_gains, out_path=a.out)
        print(f"\nBest reward found: {cb.best_reward:.2f}")
        print(f"Best gains written to {a.out}:")
        print(json.dumps(cb.best_gains, indent=2))
        print(f"\nRun it live with:\n    python local_arena.py --policy pid_rl\n")
