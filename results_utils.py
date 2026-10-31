"""
results_utils.py -- shared results-folder + live-manifest helpers, used by
train_full_rl.py and train_pid_rl.py (and read by launcher_gui.py's live
dashboard). Modeled directly on the RL_Application_in_Snakes_game repo's
results/run_<timestamp>/ convention (run_manifest.json updated during
training, summary.json written at the end) so the two projects behave the
same way from a user's point of view, even though the underlying training
loops (SB3 PPO here vs SB3 DQN there) are different.

Layout:
    results/
      run_<kind>_<YYYYMMDD_HHMMSS>/
        run_manifest.json   <- updated periodically DURING training; the
                                launcher GUI polls this file to drive its
                                live progress display
        summary.json        <- written once, at the end
"""
import json
import os
import time

RESULTS_ROOT = "results"


def new_run_dir(kind):
    """kind: short tag, e.g. 'full_rl' or 'pid_rl' -- becomes part of the
    folder name so multiple kinds of runs don't collide/interleave."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(RESULTS_ROOT, f"run_{kind}_{ts}")
    os.makedirs(d, exist_ok=True)
    return d


def manifest_path(run_dir):
    return os.path.join(run_dir, "run_manifest.json")


def summary_path(run_dir):
    return os.path.join(run_dir, "summary.json")


def write_manifest(run_dir, **fields):
    """Overwrites run_manifest.json with the given fields plus a fresh
    'updated_at' timestamp. Safe to call frequently (every checkpoint /
    every few generations) -- write-then-rename would be more atomic, but a
    plain overwrite is fine here since only a human/GUI polls this file,
    never another training process."""
    fields["updated_at"] = time.time()
    tmp = manifest_path(run_dir) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(fields, f, indent=2)
    os.replace(tmp, manifest_path(run_dir))


def write_summary(run_dir, **fields):
    fields["finished_at"] = time.time()
    with open(summary_path(run_dir), "w") as f:
        json.dump(fields, f, indent=2)


def read_manifest(run_dir):
    try:
        with open(manifest_path(run_dir)) as f:
            return json.load(f)
    except Exception:
        return None


def list_runs(kind=None):
    """Returns run directories under results/, newest first, optionally
    filtered by kind ('full_rl' / 'pid_rl')."""
    if not os.path.isdir(RESULTS_ROOT):
        return []
    runs = [os.path.join(RESULTS_ROOT, d) for d in os.listdir(RESULTS_ROOT)
            if d.startswith("run_") and (kind is None or d.startswith(f"run_{kind}_"))]
    return sorted(runs, key=lambda d: os.path.getmtime(d), reverse=True)
