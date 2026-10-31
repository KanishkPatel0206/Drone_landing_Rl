"""
train_full_rl.py -- trains the "complete RL" landing policy (full_rl_env.
FullRLLandingEnv): the policy outputs desired acceleration directly, with
no hand-coded state machine or PID in its decision path (see full_rl_env.py
for the full design rationale). Mirrors train.py's structure/hyperparameters
(same PPO settings, same SubprocVecEnv + curriculum pattern) so the two
training approaches are directly comparable.

Writes live progress to results/run_full_rl_<timestamp>/run_manifest.json
every --manifest-every steps (episode-outcome tallies: success / crash /
emergency-landed / timeout counts in the current rolling window, plus mean
reward) so launcher_gui.py's dashboard can show real-time progress without
needing to parse SB3/tensorboard logs itself. Also checkpoints to
checkpoints/full_rl/ and saves the final model as full_rl_landing.zip.

Usage:
    python train_full_rl.py --timesteps 5000000 --envs 8
"""
import argparse
import time

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from full_rl_env import FullRLLandingEnv
import results_utils as ru
from rl_runtime import normalize_world, resolve_device, describe_world


def make_env(rank, seed, ramp, world):
    def _f():
        return Monitor(FullRLLandingEnv(seed=seed + rank, ramp_steps=ramp, world=world))
    return _f


class ManifestCallback(BaseCallback):
    """Tallies episode outcomes from the `status` field each sub-env's info
    dict carries on episode end (full_rl_env.FullRLLandingEnv.step's info),
    and periodically writes results_utils.write_manifest so a GUI/dashboard
    can show live progress without touching SB3 internals."""

    def __init__(self, run_dir, total_timesteps, every=5_000, verbose=0):
        super().__init__(verbose)
        self.run_dir, self.total_timesteps, self.every = run_dir, total_timesteps, every
        self.tally = dict(success=0, ground=0, fast=0, tilt=0, emergency_landed=0, timeout=0)
        self.t0 = time.time()
        self._last_write = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            status = info.get("status")
            if status is not None:
                self.tally[status] = self.tally.get(status, 0) + 1
            elif info.get("TimeLimit.truncated") or (info.get("t", 0) and "episode" in info):
                pass  # truncation without a status is counted via ep_info_buffer length below

        if self.num_timesteps - self._last_write >= self.every:
            self._last_write = self.num_timesteps
            ep_buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
            mean_r = sum(e["r"] for e in ep_buf) / len(ep_buf) if ep_buf else None
            mean_len = sum(e["l"] for e in ep_buf) / len(ep_buf) if ep_buf else None
            total_episodes = sum(self.tally.values())
            success_rate = self.tally["success"] / total_episodes if total_episodes else None
            emergency_rate = self.tally["emergency_landed"] / total_episodes if total_episodes else None
            ru.write_manifest(
                self.run_dir,
                kind="full_rl",
                timesteps_done=self.num_timesteps,
                total_timesteps=self.total_timesteps,
                progress=self.num_timesteps / self.total_timesteps,
                elapsed_s=time.time() - self.t0,
                mean_reward_recent=mean_r,
                mean_ep_len_recent=mean_len,
                episode_outcome_tally=dict(self.tally),
                success_rate=success_rate,
                emergency_land_rate=emergency_rate,
            )
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=5_000_000,
                     help="full end-to-end learning is a harder problem than the residual-only "
                          "hybrid env, so this defaults higher than train.py's 3M")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest-every", type=int, default=5_000)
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

    run_dir = ru.new_run_dir("full_rl")
    ru.write_manifest(run_dir, kind="full_rl", status="starting",
                       timesteps_done=0, total_timesteps=a.timesteps, progress=0.0,
                       world=world, device=device)

    ramp = int(0.4 * a.timesteps / a.envs)
    venv = SubprocVecEnv([make_env(i, a.seed, ramp, world) for i in range(a.envs)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=10,
                gamma=0.99, gae_lambda=0.95, learning_rate=3e-4, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.0),
                tensorboard_log="runs", verbose=1, device=device, seed=a.seed)

    ckpt = CheckpointCallback(save_freq=max(100_000 // a.envs, 1),
                               save_path="checkpoints/full_rl", name_prefix="full_rl_landing")
    manifest_cb = ManifestCallback(run_dir, a.timesteps, every=a.manifest_every)

    try:
        model.learn(total_timesteps=a.timesteps, callback=[ckpt, manifest_cb], progress_bar=False)
    finally:
        model.save("full_rl_landing")
        venv.close()
        ru.write_summary(run_dir, kind="full_rl", timesteps_done=model.num_timesteps,
                          total_timesteps=a.timesteps, episode_outcome_tally=manifest_cb.tally,
                          model_path="full_rl_landing.zip")
        print(f"\nSaved full_rl_landing.zip. Run a live demo of it with:\n"
              f"    python export_full_rl_policy.py full_rl_landing.zip\n"
              f"    python local_arena.py --policy full_rl\n")
