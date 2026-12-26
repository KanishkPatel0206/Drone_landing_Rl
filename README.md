# Autonomous Drone Precision Landing on a Moving Rover

A simulated quadcopter uses its camera to find a marker on a moving rover, follows it and lands on top. A PID controller does the flying, and a small neural network trained with reinforcement learning (PPO) corrects it.

![The drone follows the rover and lands on it](assets/landing.gif)

## Results

Landings out of 50 random tests at each difficulty, measured with `evaluate.py`:

| Difficulty | PID only | PID + reinforcement learning |
|---|---|---|
| Easy (0.0) | 21 (42%) | **37 (74%)** |
| Medium (0.5) | 8 (16%) | **22 (44%)** |
| Hard (1.0) | 1 (2%) | **10 (20%)** |

The learned correction helps at every level, but landing is not reliable yet, especially when the rover moves fast. Difficulty sets how fast the rover moves and how far away the drone starts. `evaluate.py` uses hard; change `fixed_difficulty` in that file for the others.

## Quick start

```bash
git clone https://github.com/KanishkPatel0206/Drone_landing_Rl.git
cd Drone_landing_Rl
pip install -r requirements.txt
python launcher_gui.py
```

To repeat the hard tests: `python evaluate.py --rl --episodes 50` (leave out `--rl` for PID only).

## Control modes

- **Hybrid RL** — PID controller + PPO residual acceleration correction.
- **Full RL** — PPO learns the landing guidance policy without the hand-coded landing state machine.
- **PID (RL)** — PPO searches for PID/attitude gains; the resulting controller remains PID/state-machine based.

The project includes a Tkinter GUI launcher so training and live simulation can be configured without editing command lines.

---

## 1. Main Features

### Computer vision
- ArUco marker detection using `opencv-contrib-python`.
- Automatic marker-dictionary scanning.
- Camera backprojection from image coordinates to 3D simulation coordinates.

### State estimation
- Kalman filtering for rover position, velocity, and acceleration.
- Prediction helps maintain tracking when the marker becomes temporarily difficult to observe.

### Baseline controller
- Cascaded position → velocity → acceleration PID control.
- Geometric attitude PD control.
- Four-rotor force/motor mixing.

### RL controllers
- PPO residual controller for the hybrid mode.
- Fully learned PPO landing policy.
- PPO-based PID/attitude gain search.

### Two selectable PyBullet worlds
The GUI supports both training and live-run arena selection:

| World / launch file | Description |
|---|---|
| `local_arena.py` | Standard moving-rover arena without external wind. |
| `local_arena_wind.py` | Same type of arena with smooth random wind/gust disturbances. |

The selected training world is reproduced inside the training environment; the training workers do not import and execute the GUI launch script directly.

### GPU-enabled RL training
PPO training supports:

- `cuda` — NVIDIA GPU; explicit CUDA failure if PyTorch cannot access the GPU.
- `auto` — CUDA when available, otherwise CPU.
- `cpu` — force CPU training.

**Important:** PyBullet simulation and parallel environment workers remain CPU-side. The PPO policy/value-network optimization is the part that uses CUDA.

### Zero-PyTorch live inference
After exporting a trained policy, live inference uses NumPy weights/files, so PyTorch and Stable-Baselines3 are not required merely to run a trained model.

---

# 2. Project Structure

```text
Drone_landing_Rl/
├── launcher_gui.py             # Tkinter GUI for training, evaluation and live runs
│
├── local_arena.py              # Standard PyBullet live arena
├── local_arena_wind.py         # Live arena with smooth random wind/gusts
├── local_arena_original.py     # Original/reference arena
│
├── controller.py               # Main hybrid controller: vision + KF + PID + RL residual
├── full_rl_controller.py       # Controller used by the fully learned RL mode
├── full_rl_constants.py        # Constants for full-RL observations/rewards/control
│
├── train_env.py                # Gymnasium environment for hybrid PPO training
├── full_rl_env.py              # Gymnasium environment for full-RL training
├── train.py                    # Hybrid PPO residual training
├── train_full_rl.py            # Full-RL PPO training
├── train_pid_rl.py             # PPO-based PID/attitude gain search
├── rl_runtime.py               # Shared world selection + CUDA/device handling
│
├── export_policy.py            # Export hybrid PPO policy to NumPy
├── export_full_rl_policy.py    # Export full-RL policy to NumPy
├── policy_weights.py           # Exported hybrid RL weights, when generated
├── full_rl_policy_weights.py   # Exported full-RL weights, when generated
├── best_gains_rl.json          # RL-found PID gains, when generated
│
├── gain_search.py              # CMA-ES non-RL PID/attitude gain search
├── evaluate.py                 # Hybrid controller evaluation/benchmarking
├── results_utils.py            # Training-run manifest/progress utilities
│
├── vision_check.py             # Vision and camera-geometry diagnostics
├── check_marker.py             # ArUco marker checks
├── aruco_marker.png            # ArUco target texture
├── requirements.txt            # Python dependencies
└── checkpoints/                # Saved PPO checkpoints, created by training
```

---

# 3. Installation

## Requirements

- Python 3.8+
- NVIDIA GPU + working NVIDIA driver if GPU training is desired
- Windows, Linux, or macOS

For this project, the recommended Windows setup is a Python virtual environment.

### Windows PowerShell

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### OpenCV warning

Install **only** `opencv-contrib-python` for this project. Do **not** install `opencv-python` alongside it because both provide the `cv2` namespace and can cause `cv2.aruco` conflicts.

---

# 4. GPU / CUDA Setup

Having an NVIDIA GPU and CUDA installed is not by itself sufficient: **the Python environment used by the launcher must contain a CUDA-enabled PyTorch build**.

Check the exact environment used by the project:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('PyTorch CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

A working GPU-training environment should report something similar to:

```text
PyTorch: 2.x.x+cuXXX
PyTorch CUDA: 12.x
CUDA available: True
GPU: NVIDIA GeForce RTX 4050 Laptop GPU
```

If it reports `+cpu`, `None`, or `False`, install a CUDA-enabled PyTorch build in **that same virtual environment** using the appropriate command from the official PyTorch installation selector.

The project intentionally fails with a diagnostic when the GUI is set to `cuda` but PyTorch cannot see CUDA. It does not silently fall back to CPU.

---

# 5. Start the GUI

From the project folder:

```bash
python launcher_gui.py
```

The GUI contains these tabs:

```text
Run Trained Model
Train Full RL
Train PID (RL)
Gain Search (CMA-ES)
Train Hybrid RL
Evaluate
Live Progress
```

The launcher starts the selected command in a separate console window. The working directory is automatically set to the project folder.

---

# 6. Run a Trained Model — Choose the Launch File

The **Run Trained Model** tab now has a **Launch file** dropdown.

Choose:

```text
local_arena.py
```

for the normal arena, or:

```text
local_arena_wind.py
```

for the wind-disturbed arena.

You can independently choose the trained policy:

```text
hybrid  (PID + RL residual)
full_rl (100% learned)
pid_rl  (PID, RL-tuned gains)
```

For example:

```text
Launch file: local_arena_wind.py
Policy:      full_rl (100% learned)
```

and click **Run It**.

The GUI passes the equivalent command to the selected arena script, for example:

```bash
python local_arena_wind.py --policy full_rl
```

Other live-run options in the GUI include:

- **Use RL residual** for hybrid mode.
- **Fixed camera** — disables automatic rover following.
- **Fast** — does not pace the simulation to real time.

### Command-line equivalent

Standard arena:

```bash
python local_arena.py --policy hybrid
python local_arena.py --policy full_rl
python local_arena.py --policy pid_rl
```

Wind arena:

```bash
python local_arena_wind.py --policy hybrid
python local_arena_wind.py --policy full_rl
python local_arena_wind.py --policy pid_rl
```

For a PID-only hybrid run:

```bash
python local_arena.py --policy hybrid --no-rl
```

---

# 7. Training World Selection

All three RL training tabs provide the same **Training world** dropdown:

```text
local_arena.py
local_arena_wind.py
```

### `local_arena.py`

Baseline training environment without external wind.

### `local_arena_wind.py`

Training environment with smooth random gust disturbances. The training implementation reproduces the wind profile used by the wind arena so that the selected world affects the actual RL environment.

The selected world is passed to every parallel training environment.

---

# 8. Train Hybrid RL

Hybrid RL learns a small PPO residual on top of the fixed PID controller.

### GUI

Open:

```text
Train Hybrid RL
```

Choose:

- total timesteps
- number of parallel environments
- seed
- training world
- RL training device

Then click **Start Training**.

### Command line

Normal arena + GPU:

```bash
python train.py --world local_arena.py --device cuda --timesteps 3000000 --envs 8
```

Wind arena + GPU:

```bash
python train.py --world local_arena_wind.py --device cuda --timesteps 3000000 --envs 8
```

### Export the trained policy

After training:

```bash
python export_policy.py ppo_landing.zip
```

This creates/updates:

```text
policy_weights.py
```

The exported NumPy policy can then be used by the hybrid live controller.

### TensorBoard

```bash
tensorboard --logdir runs
```

---

# 9. Train Full RL

Full RL learns the landing guidance policy directly rather than using the hand-coded landing state machine.

### GUI

Open:

```text
Train Full RL
```

Choose the world and device, then start training.

### Command line

Normal arena:

```bash
python train_full_rl.py --world local_arena.py --device cuda --timesteps 5000000 --envs 8
```

Wind arena:

```bash
python train_full_rl.py --world local_arena_wind.py --device cuda --timesteps 5000000 --envs 8
```

The script also writes training manifests used by the **Live Progress** GUI tab.

### Export

After training:

```bash
python export_full_rl_policy.py full_rl_landing.zip
```

This produces the NumPy full-RL policy used during live inference.

---

# 10. Train PID (RL)

This mode uses PPO as a gain-search method. It evaluates candidate PID/attitude gains over randomized episodes and writes the best gains to:

```text
best_gains_rl.json
```

### GUI

Open:

```text
Train PID (RL)
```

Configure:

- timesteps / gain evaluations
- parallel environments
- randomized episodes per evaluation
- difficulty
- seed
- training world
- RL training device

### Command line

```bash
python train_pid_rl.py --world local_arena.py --device cuda --timesteps 20000 --envs 4
```

or:

```bash
python train_pid_rl.py --world local_arena_wind.py --device cuda --timesteps 20000 --envs 4
```

The resulting `best_gains_rl.json` can be used by the `pid_rl` live policy.

---

# 11. Gain Search (CMA-ES)

This is separate from PPO. It performs evolutionary gain optimization using CMA-ES.

GUI:

```text
Gain Search (CMA-ES)
```

Command line example:

```bash
python gain_search.py --generations 30 --population 12 --episodes-per-candidate 4 --cores 8
```

It writes the optimized gains to the project's gain JSON output.

---

# 12. Evaluate the Controller

The **Evaluate** tab benchmarks the hybrid controller over multiple episodes.

Command line examples:

PID baseline:

```bash
python evaluate.py --episodes 50
```

PID + RL residual:

```bash
python evaluate.py --rl --episodes 50
```

Exact arena trajectory:

```bash
python evaluate.py --rl --arena
```

Metrics include landing success, touchdown error, and tracking RMS error where provided by the evaluation script.

---

# 13. Live Progress

The **Live Progress** tab reads the training manifests generated by the RL training scripts.

It can monitor:

- Full-RL runs.
- PID-RL runs.
- Run directory/status information.
- Training progress stored in `run_manifest.json`.

Start a training run from its GUI tab, then open **Live Progress** and refresh the run list.

---

# 14. Typical End-to-End Workflow

## Hybrid RL

```text
1. python launcher_gui.py
2. Train Hybrid RL
3. Select local_arena.py or local_arena_wind.py
4. Select cuda
5. Start Training
6. Export policy
7. Run Trained Model
8. Select the desired launch file
9. Select hybrid
10. Run It
```

## Full RL

```text
1. Train Full RL
2. Select training world
3. Select cuda
4. Train
5. export_full_rl_policy.py
6. Run Trained Model
7. Select local_arena.py or local_arena_wind.py
8. Select full_rl
9. Run It
```

## RL-tuned PID

```text
1. Train PID (RL)
2. Select training world
3. Select cuda
4. Train
5. Confirm best_gains_rl.json exists
6. Run Trained Model
7. Select local_arena.py or local_arena_wind.py
8. Select pid_rl
9. Run It
```

---

# 15. Troubleshooting

### GPU option says CUDA is unavailable

Run:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

If `CUDA available` is `False`, check that the launcher is using the same Python/virtual environment in which CUDA-enabled PyTorch is installed.

### GPU utilization is not 100%

This is expected. The PyBullet environments and `SubprocVecEnv` workers are CPU-bound. Only the PPO neural-network optimization is placed on the CUDA device. A relatively small MLP policy can also produce modest GPU utilization.

### `cv2.aruco` is missing

Remove conflicting OpenCV packages and install:

```bash
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python
```

### Full-RL live run says the policy file is missing

Train first and export:

```bash
python train_full_rl.py --world local_arena.py --device cuda
python export_full_rl_policy.py full_rl_landing.zip
```

### PID-RL live run says gains are missing

Train first:

```bash
python train_pid_rl.py --world local_arena.py --device cuda
```

This should create `best_gains_rl.json`.

### Hybrid live run has no RL residual

Train and export:

```bash
python train.py --world local_arena.py --device cuda
python export_policy.py ppo_landing.zip
```

Make sure `policy_weights.py` is present in the project folder.

---

# 16. System Tuning Guide

| Symptom | Possible adjustment |
|---|---|
| **Attitude wobble / high-frequency buzzing** | Lower attitude gains such as `K_R` and `K_W`. |
| **Sluggish tilt / response** | Increase `K_R` and `K_W` together while maintaining the intended damping relationship. |
| **Lags behind moving rover** | Increase position and velocity gains carefully. |
| **Overshooting during tracking** | Reduce position gain. |
| **Premature descent before alignment** | Tighten the `TRACK`-mode horizontal-alignment condition. |
| **Large touchdown error** | Review descent-speed limits and the blind-Z transition. |
| **High impact velocity** | Reduce the minimum descent speed or adjust the motor-cutoff height. |

Tune one parameter group at a time and evaluate over multiple randomized episodes.

---

# 17. Submission / Deliverables Checklist

- [x] `controller.py` — main controller.
- [x] `local_arena.py` — standard live arena.
- [x] `local_arena_wind.py` — wind-disturbed live arena.
- [x] `launcher_gui.py` — GUI launcher with launch-file, world, and device selection.
- [x] `rl_runtime.py` — shared world/device handling.
- [x] `README.md` — setup and usage documentation.
- [ ] `policy_weights.py` — generated after hybrid RL export, if required.
- [ ] `full_rl_policy_weights.py` — generated after full-RL export, if required.
- [ ] `best_gains_rl.json` — generated after PID-RL training, if required.
- [ ] Demo video / performance logs.

---

## Quick Reference

### Launch GUI

```bash
python launcher_gui.py
```

### Train hybrid RL on normal arena using GPU

```bash
python train.py --world local_arena.py --device cuda --timesteps 3000000 --envs 8
```

### Train hybrid RL with wind using GPU

```bash
python train.py --world local_arena_wind.py --device cuda --timesteps 3000000 --envs 8
```

### Train full RL with wind using GPU

```bash
python train_full_rl.py --world local_arena_wind.py --device cuda --timesteps 5000000 --envs 8
```

### Train RL-tuned PID with wind using GPU

```bash
python train_pid_rl.py --world local_arena_wind.py --device cuda --timesteps 20000 --envs 4
```

### Run full RL in the wind arena

```bash
python local_arena_wind.py --policy full_rl
```

### Run hybrid PID + RL in the normal arena

```bash
python local_arena.py --policy hybrid
```
