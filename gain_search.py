"""
gain_search.py -- an outer-loop CMA-ES search over the cascaded-PID +
attitude gains in controller.py (KP_POS, KP_VEL, KI_VEL, KP_Z, KP_VZ, KR,
KW, TAU_MAX, V_DESC_MAX, V_DESC_MIN), run continuously with a live PyBullet
GUI window so you can literally watch candidate gain sets try to land the
drone -- across many RANDOMIZED rover trajectories each generation (see
train_env.random_traj) so the result generalizes rather than overfitting
one exact path.

This is deliberately SEPARATE from the PPO/RL training in train.py: it
tunes the deterministic PID/attitude baseline that the RL residual then
sits on top of. Recommended order for the best combined result:

    1. python gain_search.py --generations 30 --population 12 --episodes-per-candidate 4
       (tunes controller.py's PID/attitude gains; writes best_gains.json)
    2. python train.py --timesteps 3000000 --envs 8
       (trains the RL residual ON TOP OF the now-tuned PID baseline --
       controller.py auto-loads best_gains.json, so train_env.py's PID
       layer is already using the tuned gains during RL training too)
    3. python export_policy.py ppo_landing.zip

controller.py automatically picks up best_gains.json on next import -- no
code changes needed anywhere else. Safe to interrupt with Ctrl+C at any
time; the best gains found SO FAR are written to best_gains.json after
every generation, so an interrupted run still leaves you with a usable
(if not fully converged) result.

FITNESS: mean total episode reward, using train_env.LandingEnv's own
reward function (the SAME one PPO later optimizes) with zero RL residual
action, averaged over --episodes-per-candidate randomized trajectories per
candidate per generation. CMA-ES minimizes, so cost = -mean_reward. Using
the env's own reward (which already balances tracking accuracy, relative
velocity, tilt, smooth aligned descent, and touchdown success/failure) as
the fitness signal means "smoothest for any case" falls directly out of
the existing reward shaping rather than a separately hand-tuned metric.

Setup:
    pip install cma

Usage:
    python gain_search.py --generations 30 --population 12 --episodes-per-candidate 4 --cores 4
    python gain_search.py --no-gui --cores 8            # fully headless, fastest
    python gain_search.py --render-every 3               # only watch every 3rd generation's best
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

GAIN_NAMES = ["KP_POS", "KP_VEL", "KI_VEL", "KP_Z", "KP_VZ", "KR", "KW",
              "TAU_MAX", "V_DESC_MAX", "V_DESC_MIN"]

# search bounds -- wide enough to actually explore, tight enough to stay
# physically sane (e.g. V_DESC_MIN < V_DESC_MAX is NOT enforced by the
# bounds alone; see _clip_vector's extra guard below)
GAIN_BOUNDS = {
    "KP_POS": (0.5, 5.0), "KP_VEL": (1.0, 12.0), "KI_VEL": (0.0, 3.0),
    "KP_Z": (0.5, 5.0), "KP_VZ": (2.0, 12.0),
    "KR": (80.0, 400.0), "KW": (10.0, 50.0), "TAU_MAX": (0.5, 3.0),
    "V_DESC_MAX": (0.35, 0.65), "V_DESC_MIN": (0.10, 0.40),
}


def _default_vector():
    import controller as C
    return [getattr(C, n) for n in GAIN_NAMES]


def _clip_vector(x):
    v = {n: float(np.clip(val, *GAIN_BOUNDS[n])) for n, val in zip(GAIN_NAMES, x)}
    if v["V_DESC_MIN"] > v["V_DESC_MAX"]:                 # keep physically sane
        v["V_DESC_MIN"], v["V_DESC_MAX"] = v["V_DESC_MAX"], v["V_DESC_MIN"]
    return v


def _apply_gains(gains):
    import controller as C
    for k, val in gains.items():
        setattr(C, k, val)


def _run_episode(job):
    """Runs ONE randomized episode headlessly with the given gain vector
    (no RL residual -- gains-only evaluation). Meant to run inside a worker
    process: each worker imports its own controller/train_env and owns its
    own PyBullet DIRECT connection, so trials never interfere with each
    other. Returns total episode reward."""
    gains, seed, difficulty = job
    import controller as C
    from train_env import LandingEnv
    _apply_gains(gains)
    env = LandingEnv(controller_factory=lambda: C.FlightController(use_rl=False),
                      fixed_difficulty=difficulty, seed=seed, gui=False)
    env.reset(seed=seed)
    total_r, done = 0.0, False
    while not done:
        _, r, term, trunc, _ = env.step(np.zeros(3, dtype=np.float32))
        total_r += r
        done = term or trunc
    env.close()
    return total_r


def _watch_episode(gains, seed, difficulty):
    """Runs ONE episode with a live PyBullet GUI window, paced roughly to
    real time, so you can actually watch this candidate fly and land (or
    not). Used periodically (see --render-every) rather than every trial,
    since it's much slower than headless evaluation."""
    import controller as C
    from train_env import LandingEnv
    _apply_gains(gains)
    env = LandingEnv(controller_factory=lambda: C.FlightController(use_rl=False),
                      fixed_difficulty=difficulty, seed=seed, gui=True)
    env.reset(seed=seed)
    total_r, done = 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
        total_r += r
        done = term or trunc
        time.sleep((1.0 / 240.0) * env.decim)
    env.close()
    return total_r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--population", type=int, default=12, help="CMA-ES candidates per generation")
    ap.add_argument("--episodes-per-candidate", type=int, default=4,
                     help="randomized trajectories averaged per candidate, per generation")
    ap.add_argument("--cores", type=int, default=4, help="worker processes for headless evaluation")
    ap.add_argument("--sigma0", type=float, default=0.25, help="initial CMA-ES step size (0..1 normalized space)")
    ap.add_argument("--difficulty", type=float, default=1.0, help="fixed difficulty 0..1 used throughout the search (1=hardest)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", dest="gui", action="store_true", default=True,
                     help="periodically show a live PyBullet window of the current best candidate (default on)")
    ap.add_argument("--no-gui", dest="gui", action="store_false",
                     help="fully headless, fastest, no live-watch episodes at all")
    ap.add_argument("--render-every", type=int, default=1,
                     help="show a live-watch episode of the generation's best candidate every N generations")
    ap.add_argument("--out", default="best_gains.json")
    args = ap.parse_args()

    try:
        import cma
    except ImportError:
        raise SystemExit("gain_search.py needs the 'cma' package: pip install cma")

    x0 = _default_vector()
    lo = np.array([GAIN_BOUNDS[n][0] for n in GAIN_NAMES])
    hi = np.array([GAIN_BOUNDS[n][1] for n in GAIN_NAMES])
    x0n = ((np.array(x0) - lo) / (hi - lo)).tolist()

    es = cma.CMAEvolutionStrategy(
        x0n, args.sigma0,
        {"popsize": args.population, "bounds": [0.0, 1.0], "seed": args.seed})

    rng = np.random.default_rng(args.seed)
    best_ever_cost, best_ever_gains = float("inf"), _clip_vector(x0)
    pool = Pool(args.cores) if args.cores > 1 else None

    print(f"Starting CMA-ES gain search: {args.generations} generations x {args.population} "
          f"candidates x {args.episodes_per_candidate} episodes/candidate, {args.cores} core(s).")
    print(f"Tuning: {GAIN_NAMES}")
    print(f"Writing best-so-far to {args.out} after every generation (safe to Ctrl+C any time).\n")

    gen = 0
    try:
        while not es.stop() and gen < args.generations:
            gen += 1
            xs_n = es.ask()
            xs = [lo + np.array(xn) * (hi - lo) for xn in xs_n]
            seeds = [int(rng.integers(0, 1_000_000)) for _ in range(args.episodes_per_candidate)]

            jobs = []
            for x in xs:
                gains = _clip_vector(x)
                for s in seeds:
                    jobs.append((gains, s, args.difficulty))

            t0 = time.time()
            if pool is not None:
                rewards_flat = pool.map(_run_episode, jobs)
            else:
                rewards_flat = [_run_episode(j) for j in jobs]
            elapsed = time.time() - t0

            rewards = np.array(rewards_flat).reshape(len(xs), args.episodes_per_candidate)
            mean_rewards = rewards.mean(axis=1)
            costs = (-mean_rewards).tolist()
            es.tell(xs_n, costs)

            gen_best_i = int(np.argmin(costs))
            gen_best_gains = _clip_vector(xs[gen_best_i])
            gen_best_reward = float(mean_rewards[gen_best_i])

            if -gen_best_reward < best_ever_cost:
                best_ever_cost, best_ever_gains = -gen_best_reward, gen_best_gains
                with open(args.out, "w") as f:
                    json.dump(best_ever_gains, f, indent=2)

            print(f"[gen {gen:3d}/{args.generations}] {elapsed:5.1f}s  "
                  f"best-this-gen reward={gen_best_reward:8.2f}  best-ever reward={-best_ever_cost:8.2f}  "
                  f"-> saved to {args.out}")

            if args.gui and (gen % max(1, args.render_every) == 0):
                watch_seed = int(rng.integers(0, 1_000_000))
                print(f"  watching gen {gen}'s best candidate live...")
                _watch_episode(gen_best_gains, watch_seed, args.difficulty)
    except KeyboardInterrupt:
        print(f"\nInterrupted -- best-so-far gains are already saved in {args.out}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    print(f"\nDone. Best mean reward found: {-best_ever_cost:.2f}")
    print(f"Best gains ({args.out}):")
    print(json.dumps(best_ever_gains, indent=2))


if __name__ == "__main__":
    main()
