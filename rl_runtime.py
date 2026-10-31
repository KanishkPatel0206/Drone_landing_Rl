"""Shared runtime helpers for RL training."""
from __future__ import annotations

import platform
import sys


WORLD_FILES = ("local_arena.py", "local_arena_wind.py")


def normalize_world(world: str) -> str:
    """Return one of the two supported training-world filenames."""
    name = (world or "local_arena.py").strip()
    if name not in WORLD_FILES:
        raise ValueError(
            f"Unsupported world '{world}'. Choose one of: {', '.join(WORLD_FILES)}"
        )
    return name


def world_has_wind(world: str) -> bool:
    return normalize_world(world) == "local_arena_wind.py"


def resolve_device(requested: str) -> str:
    """Resolve auto/cpu/cuda and print a useful diagnostic.

    We intentionally fail loudly for an explicit CUDA request instead of
    silently moving PPO back to CPU.
    """
    requested = (requested or "auto").strip().lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")

    try:
        import torch
    except Exception as exc:
        if requested == "cuda":
            raise RuntimeError(
                "PyTorch could not be imported, so CUDA training cannot start. "
                "Install a CUDA-enabled PyTorch build in the same Python environment."
            ) from exc
        return "cpu"

    cuda_ok = bool(torch.cuda.is_available())
    if requested == "cuda" and not cuda_ok:
        details = [
            f"Python: {sys.executable}",
            f"PyTorch: {torch.__version__}",
            f"PyTorch CUDA build: {torch.version.cuda}",
            f"CUDA available: {cuda_ok}",
        ]
        if torch.cuda.device_count():
            details.append(f"CUDA devices reported: {torch.cuda.device_count()}")
        raise RuntimeError(
            "CUDA was selected, but PyTorch cannot access an NVIDIA CUDA device.\n\n"
            + "\n".join(details)
            + "\n\nCheck that this project is running in the same Python environment "
              "where your CUDA-enabled PyTorch is installed."
        )

    device = "cuda" if (requested == "cuda" or (requested == "auto" and cuda_ok)) else "cpu"

    print("\n" + "=" * 68)
    print("RL TRAINING RUNTIME")
    print(f"Python:             {sys.executable}")
    print(f"PyTorch:            {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available:     {cuda_ok}")
    if cuda_ok:
        print(f"GPU count:          {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}:             {torch.cuda.get_device_name(i)}")
    print(f"Selected PPO device: {device}")
    print("=" * 68 + "\n")
    return device


def describe_world(world: str) -> str:
    world = normalize_world(world)
    if world_has_wind(world):
        return f"{world} (smooth random wind/gusts enabled)"
    return f"{world} (no external wind)"
