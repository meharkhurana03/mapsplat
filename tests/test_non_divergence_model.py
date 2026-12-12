# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Non-divergence of the MapSplat forward pass.

Reference: `ref_train.pt`, produced by `tests/reference/dump_reference_train.py` from the code that
trained the released checkpoint. The forward pass is deterministic on a fixed GPU model, so the
per-view outputs are required to match to 1e-6 (they are bit-identical in practice).
"""

import pytest
import torch
from conftest import (
    artifact,
    build_model,
    checkpoint,
    compose_config,
    max_abs_diff,
    NO_HUB_WEIGHTS,
    PAPER_CKPT,
)

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

GAUSS_KEYS = ("gauss_scale", "gauss_opacity", "gauss_quats")


@pytest.fixture(scope="session")
def ref_train():
    return torch.load(artifact("ref_train.pt"), weights_only=False)


@pytest.fixture(scope="session")
def mapsplat(device):
    cfg = compose_config("train", ["model=mapsplat", "machine=default", NO_HUB_WEIGHTS])
    model, load_result = build_model(
        cfg.model, checkpoint(PAPER_CKPT), device=device, strict=False
    )
    return model, load_result


def to_device(views, device):
    return [
        {
            k: (v.clone().to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in view.items()
        }
        for view in views
    ]


def compare_preds(new_preds, ref_preds, atol):
    worst = {}
    for i, (p_new, p_ref) in enumerate(zip(new_preds, ref_preds)):
        for k, v_ref in p_ref.items():
            assert k in p_new and p_new[k] is not None, (
                f"view {i}: output '{k}' missing"
            )
            d = max_abs_diff(p_new[k].detach().cpu(), v_ref)
            worst[k] = max(worst.get(k, 0.0), d)
    bad = {k: d for k, d in worst.items() if not d <= atol}
    assert not bad, f"outputs diverge from the reference (max |diff| per key): {bad}"
    return worst


def test_released_checkpoint_loads_without_missing_or_unexpected_keys(mapsplat):
    _, load_result = mapsplat
    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_forward_matches_reference(mapsplat, ref_train, device, precision):
    model, _ = mapsplat
    model.eval()
    views = to_device(ref_train["batch"][:4], device)
    with (
        torch.no_grad(),
        torch.autocast("cuda", enabled=precision == "bf16", dtype=torch.bfloat16),
    ):
        preds = model(views)
    worst = compare_preds(preds, ref_train[f"preds_{precision}"], atol=1e-6)
    for k in GAUSS_KEYS + ("pts3d", "depth_along_ray", "cam_trans", "cam_quats"):
        assert k in worst, f"reference has no '{k}'"
