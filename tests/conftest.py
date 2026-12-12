# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Shared helpers for the MapSplat tests.

Unit tests (`test_gaussian_*.py`, `test_covisibility.py`, ...) run on CPU without data or weights.
Non-divergence tests (`test_non_divergence_*.py`) compare this repository against reference dumps
produced by the original research code; they need a GPU, the MapSplat checkpoint and the dumps, and
are skipped when any of these is missing. See `tests/README.md`.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT in sys.path:
    sys.path.remove(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

ARTIFACT_DIR = os.environ.get(
    "MAPSPLAT_TEST_ARTIFACTS", os.path.join(REPO_ROOT, "tests", "_artifacts")
)
_CKPT_DIR = os.environ.get("MAPSPLAT_CKPT_DIR", os.path.join(REPO_ROOT, "checkpoints"))
PAPER_CKPT = os.environ.get(
    "MAPSPLAT_PAPER_CKPT", os.path.join(_CKPT_DIR, "mapsplat.pth")
)
MAPANYTHING_V11_CKPT = os.environ.get(
    "MAPANYTHING_V11_CKPT",
    os.path.join(_CKPT_DIR, "facebook_map-anything_v1.1.pth"),
)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA device")
    config.addinivalue_line(
        "markers", "slow: loads the ViT-G model or runs part of a benchmark"
    )


def artifact(name):
    "Path of a reference dump; skips the test if the dump is missing."
    path = os.path.join(ARTIFACT_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"reference dump {path} missing (see tests/README.md)")
    return path


def checkpoint(path):
    "Path of a checkpoint; skips the test if the file is missing."
    if not os.path.exists(path):
        pytest.skip(f"checkpoint {path} missing (see tests/README.md)")
    return path


@pytest.fixture(scope="session")
def device():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    # Precision flags are left as the code sets them (TF32 matmuls on, as in training and
    # evaluation, and as in the reference dumps); only cudnn autotuning is disabled.
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda")


def max_abs_diff(a, b):
    "Maximum absolute difference of two tensors; inf if the shapes differ."
    a = a.float()
    b = b.float()
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a - b).abs().max())


def compose_config(config_name="train", overrides=()):
    "Compose a Hydra config from `configs/` (interpolations stay lazy)."
    from mapanything.models import _init_hydra_config

    return _init_hydra_config(f"configs/{config_name}.yaml", overrides=list(overrides))


# Hydra override for MapAnything-type models whose checkpoint holds all weights: do not fetch the
# DINOv2 weights from torch hub when building the model
NO_HUB_WEIGHTS = "+model.encoder.torch_hub_pretrained=false"


def build_model(model_cfg, checkpoint_path=None, device="cpu", strict=True):
    """
    Build the model of a composed `model` config group and load a `.pth` checkpoint
    ({"model": state_dict}) into it. Returns (model, load_result).
    """
    import torch

    from mapanything.models import init_model

    model = init_model(
        model_cfg.model_str, model_cfg.model_config, torch_hub_force_reload=False
    )
    load_result = None
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model", ckpt)
        load_result = model.load_state_dict(state_dict, strict=strict)
        del ckpt, state_dict
    return model.to(device), load_result
