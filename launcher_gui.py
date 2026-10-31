"""
launcher_gui.py -- a small Tkinter front-end that opens BEFORE any
simulation/training starts, so you can pick what to run and configure its
knobs (steps, episodes, cores, etc.) without editing command lines by hand.
It doesn't reimplement anything -- each "Start" button just assembles the
equivalent command line for the underlying script and launches it in its
own console window (so PyBullet's GUI window and console output both
behave normally).

Two trained-model "flavors" you can train and then run, per the project's
two control approaches:
  - full_rl:  train_full_rl.py -> full_rl_landing.zip -> export_full_rl_policy.py
              -> local_arena.py --policy full_rl   (100% learned guidance)
  - pid_rl:   train_pid_rl.py -> best_gains_rl.json
              -> local_arena.py --policy pid_rl    (hand-coded state machine
              + PID, but the PID/attitude GAINS were found by RL)
plus the original hybrid approach (PID + small RL residual correction):
  - hybrid:   train.py -> ppo_landing.zip -> export_policy.py
              -> local_arena.py --policy hybrid

The "Live Progress" tab polls results_utils.py's run_manifest.json files
(written periodically by train_full_rl.py / train_pid_rl.py) so you can
watch a training run's progress update in real time, in the spirit of the
snake-game project's live dashboard -- lighter-weight (no per-agent panel
rendering, since PyBullet's own window already IS the "watch it learn"
view for gain_search.py), but the same idea: start a run, see it progress,
without staring at raw console scrollback.

Usage:
    python launcher_gui.py
"""
import json
import os
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, messagebox

import results_utils as ru

HERE = os.path.dirname(os.path.abspath(__file__))


def launch(cmd):
    """Starts cmd (a list) in its own console window on Windows, or a
    normal background process elsewhere, with cwd set to this script's
    folder so relative imports/files resolve correctly regardless of where
    launcher_gui.py itself was started from."""
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    try:
        subprocess.Popen(cmd, cwd=HERE, **kwargs)
    except Exception as e:
        messagebox.showerror("Failed to launch", f"{' '.join(cmd)}\n\n{e}")
        return
    messagebox.showinfo("Launched", "Started:\n" + " ".join(cmd) +
                         "\n\nCheck the new console window for output.\n"
                         "See the Live Progress tab for training runs.")


def int_field(parent, label, default, row, width=8):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    var = tk.IntVar(value=default)
    ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="w", padx=6, pady=3)
    return var


def float_field(parent, label, default, row, width=8):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    var = tk.DoubleVar(value=default)
    ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="w", padx=6, pady=3)
    return var


def bool_field(parent, label, default, row):
    var = tk.BooleanVar(value=default)
    ttk.Checkbutton(parent, text=label, variable=var).grid(row=row, column=0, columnspan=2,
                                                            sticky="w", padx=6, pady=3)
    return var


def world_field(parent, row):
    ttk.Label(parent, text="Training world").grid(row=row, column=0, sticky="w", padx=6, pady=3)
    var = tk.StringVar(value="local_arena.py")
    combo = ttk.Combobox(
        parent, textvariable=var, state="readonly", width=27,
        values=["local_arena.py", "local_arena_wind.py"]
    )
    combo.current(0)
    combo.grid(row=row, column=1, sticky="w", padx=6, pady=3)
    ttk.Label(
        parent,
        text="local_arena_wind.py adds smooth random gusts.",
        foreground="#666"
    ).grid(row=row + 1, column=1, sticky="w", padx=6)
    return var


def device_field(parent, row):
    ttk.Label(parent, text="RL training device").grid(row=row, column=0, sticky="w", padx=6, pady=3)
    var = tk.StringVar(value="cuda")
    combo = ttk.Combobox(
        parent, textvariable=var, state="readonly", width=27,
        values=["cuda", "auto", "cpu"]
    )
    combo.current(0)
    combo.grid(row=row, column=1, sticky="w", padx=6, pady=3)
    ttk.Label(
        parent,
        text="CUDA = NVIDIA GPU for PPO; PyBullet environments remain on CPU.",
        foreground="#666"
    ).grid(row=row + 1, column=1, sticky="w", padx=6)
    return var


# ---------------------------------------------------------------- tabs ----
def build_demo_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Run Trained Model")
    ttk.Label(f, text="Opens the selected PyBullet launch file driven by the model you pick.",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

    ttk.Label(f, text="Launch file").grid(row=1, column=0, sticky="w", padx=6, pady=3)
    launch_file = tk.StringVar(value="local_arena.py")
    launch_combo = ttk.Combobox(
        f, textvariable=launch_file, state="readonly", width=27,
        values=["local_arena.py", "local_arena_wind.py"]
    )
    launch_combo.current(0)
    launch_combo.grid(row=1, column=1, sticky="w", padx=6, pady=3)
    ttk.Label(f, text="Choose the arena/launch script used for the live run.",
              foreground="#666").grid(row=2, column=1, sticky="w", padx=6)

    ttk.Label(f, text="Policy").grid(row=3, column=0, sticky="w", padx=6, pady=3)
    policy = tk.StringVar(value="hybrid")
    combo = ttk.Combobox(f, textvariable=policy, state="readonly", width=22,
                          values=["hybrid  (PID + RL residual)",
                                  "full_rl  (100% learned)",
                                  "pid_rl  (PID, RL-tuned gains)"])
    combo.current(0)
    combo.grid(row=3, column=1, sticky="w", padx=6, pady=3)

    use_rl = bool_field(f, "hybrid only: use RL residual (needs policy_weights.py)", True, 4)
    no_follow = bool_field(f, "Fixed camera (don't auto-follow rover)", False, 5)
    fast = bool_field(f, "Fast (don't pace to real time)", False, 6)

    def start():
        kind = combo.get().split()[0]
        cmd = [sys.executable, launch_file.get(), "--policy", kind]
        if kind == "hybrid" and not use_rl.get():
            cmd.append("--no-rl")
        if no_follow.get():
            cmd.append("--no-follow")
        if fast.get():
            cmd.append("--fast")
        launch(cmd)

    ttk.Button(f, text="Run It", command=start).grid(row=7, column=0, columnspan=2, pady=(10, 0))
    ttk.Label(f, text="full_rl needs: train_full_rl.py then export_full_rl_policy.py first.\n"
                       "pid_rl needs: train_pid_rl.py first (writes best_gains_rl.json).",
              wraplength=340, justify="left", foreground="#666").grid(row=8, column=0, columnspan=2,
                                                                       sticky="w", pady=(10, 0))
    return f


def build_gain_search_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Gain Search (CMA-ES)")
    ttk.Label(f, text="Evolutionary (non-RL) gain search, with a live PyBullet window.\n"
                       "Writes best_gains.json. See the 'Train PID (RL)' tab for the RL alternative.",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    generations = int_field(f, "Generations", 30, 1)
    population = int_field(f, "Population (candidates/gen)", 12, 2)
    episodes = int_field(f, "Episodes per candidate", 4, 3)
    cores = int_field(f, "CPU cores", max(1, (os.cpu_count() or 4) - 1), 4)
    difficulty = float_field(f, "Difficulty (0-1, 1=hardest)", 1.0, 5)
    render_every = int_field(f, "Watch every N generations", 1, 6)
    show_gui = bool_field(f, "Show live PyBullet window periodically", True, 7)

    def start():
        cmd = [sys.executable, "gain_search.py",
               "--generations", str(generations.get()),
               "--population", str(population.get()),
               "--episodes-per-candidate", str(episodes.get()),
               "--cores", str(cores.get()),
               "--difficulty", str(difficulty.get()),
               "--render-every", str(render_every.get())]
        if not show_gui.get():
            cmd.append("--no-gui")
        launch(cmd)

    ttk.Button(f, text="Start Gain Search", command=start).grid(row=8, column=0, columnspan=2, pady=(10, 0))
    return f


def build_train_hybrid_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Train Hybrid RL")
    ttk.Label(f, text="Trains the PPO RESIDUAL policy on top of the fixed PID (train.py).\n"
                       "Headless, parallel envs. Monitor with: tensorboard --logdir runs",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    timesteps = int_field(f, "Total timesteps", 3_000_000, 1, width=12)
    envs = int_field(f, "Parallel envs (cores)", max(1, (os.cpu_count() or 8) - 1), 2)
    seed = int_field(f, "Seed", 0, 3)
    world = world_field(f, 4)
    device = device_field(f, 6)

    def start():
        cmd = [sys.executable, "train.py",
               "--timesteps", str(timesteps.get()),
               "--envs", str(envs.get()),
               "--seed", str(seed.get()),
               "--world", world.get(),
               "--device", device.get()]
        launch(cmd)

    ttk.Button(f, text="Start Training", command=start).grid(row=8, column=0, columnspan=2, pady=(10, 0))
    ttk.Label(f, text="After training: python export_policy.py ppo_landing.zip",
              foreground="#666").grid(row=9, column=0, columnspan=2, sticky="w", pady=(10, 0))
    return f


def build_train_full_rl_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Train Full RL")
    ttk.Label(f, text="Trains the 100%-learned policy (train_full_rl.py) -- no hand-coded\n"
                       "state machine at all; it has to learn search/track/descend AND when to\n"
                       "give up and do a safe emergency landing, purely from reward.",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    timesteps = int_field(f, "Total timesteps", 5_000_000, 1, width=12)
    envs = int_field(f, "Parallel envs (cores)", max(1, (os.cpu_count() or 8) - 1), 2)
    seed = int_field(f, "Seed", 0, 3)
    world = world_field(f, 4)
    device = device_field(f, 6)

    def start():
        cmd = [sys.executable, "train_full_rl.py",
               "--timesteps", str(timesteps.get()),
               "--envs", str(envs.get()),
               "--seed", str(seed.get()),
               "--world", world.get(),
               "--device", device.get()]
        launch(cmd)

    ttk.Button(f, text="Start Training", command=start).grid(row=8, column=0, columnspan=2, pady=(10, 0))
    ttk.Label(f, text="After training: python export_full_rl_policy.py full_rl_landing.zip\n"
                       "Watch progress live in the 'Live Progress' tab.",
              wraplength=340, justify="left", foreground="#666").grid(row=9, column=0, columnspan=2,
                                                                       sticky="w", pady=(10, 0))
    return f


def build_train_pid_rl_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Train PID (RL)")
    ttk.Label(f, text="Finds the best PID/attitude gains using PPO (genuine RL, a bandit\n"
                       "formulation) rather than CMA-ES. Writes best_gains_rl.json.",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    timesteps = int_field(f, "Timesteps (= gain evaluations)", 20_000, 1, width=10)
    envs = int_field(f, "Parallel envs (cores)", max(1, (os.cpu_count() or 4) - 1), 2)
    episodes = int_field(f, "Randomized episodes per evaluation", 3, 3)
    difficulty = float_field(f, "Difficulty (0-1, 1=hardest)", 1.0, 4)
    seed = int_field(f, "Seed", 0, 5)
    world = world_field(f, 7)
    device = device_field(f, 9)

    def start():
        cmd = [sys.executable, "train_pid_rl.py",
               "--timesteps", str(timesteps.get()),
               "--envs", str(envs.get()),
               "--episodes-per-eval", str(episodes.get()),
               "--difficulty", str(difficulty.get()),
               "--seed", str(seed.get()),
               "--world", world.get(),
               "--device", device.get()]
        launch(cmd)

    ttk.Button(f, text="Start Training", command=start).grid(row=11, column=0, columnspan=2, pady=(10, 0))
    ttk.Label(f, text="Watch progress live in the 'Live Progress' tab.",
              foreground="#666").grid(row=12, column=0, columnspan=2, sticky="w", pady=(10, 0))
    return f


def build_evaluate_tab(nb):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Evaluate")
    ttk.Label(f, text="Benchmarks the hybrid controller's success rate / touchdown error / "
                       "tracking RMS over many episodes.",
              wraplength=340, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    episodes = int_field(f, "Episodes", 50, 1)
    use_rl = bool_field(f, "Use RL residual (PID+RL instead of PID-only)", True, 2)
    arena = bool_field(f, "Exact arena trajectory (1 deterministic run)", False, 3)

    def start():
        cmd = [sys.executable, "evaluate.py", "--episodes", str(episodes.get())]
        if use_rl.get():
            cmd.append("--rl")
        if arena.get():
            cmd.append("--arena")
        launch(cmd)

    ttk.Button(f, text="Start Evaluation", command=start).grid(row=4, column=0, columnspan=2, pady=(10, 0))
    return f


def build_progress_tab(nb, root):
    f = ttk.Frame(nb, padding=10)
    nb.add(f, text="Live Progress")
    ttk.Label(f, text="Polls a training run's results/run_.../run_manifest.json every second.",
              wraplength=380, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

    kind = tk.StringVar(value="full_rl")
    ttk.Label(f, text="Run type").grid(row=1, column=0, sticky="w", padx=6)
    ttk.Combobox(f, textvariable=kind, state="readonly", width=12,
                 values=["full_rl", "pid_rl"]).grid(row=1, column=1, sticky="w", padx=6)

    runs_var = tk.StringVar()
    run_list = ttk.Combobox(f, textvariable=runs_var, state="readonly", width=42)
    run_list.grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=(6, 0))

    def refresh_runs():
        runs = ru.list_runs(kind.get())
        run_list["values"] = runs
        if runs and not runs_var.get():
            runs_var.set(runs[0])

    ttk.Button(f, text="Refresh run list", command=refresh_runs).grid(row=3, column=0, sticky="w",
                                                                       padx=6, pady=(4, 10))

    status_text = tk.Text(f, width=48, height=14, state="disabled", bg="#f4f4f4")
    status_text.grid(row=4, column=0, columnspan=2, sticky="w", padx=6)

    def poll():
        run_dir = runs_var.get()
        status_text.config(state="normal")
        status_text.delete("1.0", "end")
        if run_dir:
            m = ru.read_manifest(run_dir)
            if m:
                pretty = json.dumps(m, indent=2)
            else:
                pretty = "(no manifest yet -- training may still be starting up)"
            status_text.insert("1.0", f"{run_dir}\n\n{pretty}")
        else:
            status_text.insert("1.0", "No run selected -- click 'Refresh run list' after starting a "
                                       "training run from the other tabs.")
        status_text.config(state="disabled")
        root.after(1000, poll)

    refresh_runs()
    poll()
    return f


def main():
    root = tk.Tk()
    root.title("Drone Landing Rover -- Launcher")
    root.geometry("500x650")
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)
    build_demo_tab(nb)
    build_train_full_rl_tab(nb)
    build_train_pid_rl_tab(nb)
    build_gain_search_tab(nb)
    build_train_hybrid_tab(nb)
    build_evaluate_tab(nb)
    build_progress_tab(nb, root)

    ttk.Label(root, text=f"Working folder: {HERE}", foreground="#666").pack(pady=(0, 6))
    root.mainloop()


if __name__ == "__main__":
    main()
