import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from train_env import LandingEnv
from rl_runtime import normalize_world, resolve_device, describe_world


def make_env(rank, seed, ramp, world):
    def _f():
        return Monitor(
            LandingEnv(seed=seed + rank, ramp_steps=ramp, world=world)
        )
    return _f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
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

    ramp = int(0.4 * a.timesteps / a.envs)
    venv = SubprocVecEnv(
        [make_env(i, a.seed, ramp, world) for i in range(a.envs)]
    )
    venv = VecNormalize(
        venv, norm_obs=False, norm_reward=True, gamma=0.99
    )

    model = PPO(
        "MlpPolicy", venv,
        n_steps=512, batch_size=1024, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
        clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            log_std_init=-1.0,
        ),
        tensorboard_log="runs",
        verbose=1,
        device=device,
        seed=a.seed,
    )

    ckpt = CheckpointCallback(
        save_freq=max(100_000 // a.envs, 1),
        save_path="checkpoints",
        name_prefix="ppo_landing",
    )

    try:
        model.learn(
            total_timesteps=a.timesteps,
            callback=ckpt,
            progress_bar=False,
        )
    finally:
        model.save("ppo_landing")
        venv.close()
