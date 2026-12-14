"""Where the portable install keeps things. Everything lives under the portable root."""

from __future__ import annotations

import os
import pathlib

# <root>/ai/fcai/paths.py -> <root>
ROOT = pathlib.Path(os.environ.get("FCAI_ROOT") or pathlib.Path(__file__).resolve().parents[2])
MODELS = pathlib.Path(os.environ.get("FCAI_MODELS") or (ROOT / "models"))


def setup_env() -> None:
    """Keep every cache inside the portable folder (nothing in the user profile)."""
    MODELS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS / "hf-cache"))
    os.environ.setdefault("TORCH_HOME", str(MODELS / "torch-cache"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    # Fewer fragmentation OOMs on 16 GB cards when large and small tensors alternate.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
