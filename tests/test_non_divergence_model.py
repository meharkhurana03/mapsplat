# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Non-divergence of the MapSplat forward pass and of one training step.

Reference: `ref_train.pt`, produced by `tests/reference/dump_reference_train.py` from the code that
trained the released checkpoint. The forward pass is deterministic on a fixed GPU model, so the
per-view outputs are required to match to 1e-6 (they are bit-identical in practice). The backward
pass of gsplat accumulates gradients with atomics, so gradients are compared with a relative
tolerance.
"""

import numpy as np
import pytest
import torch
from conftest import (
    artifact,
    build_model,
    checkpoint,
    compose_config,
    max_abs_diff,
    PAPER_CKPT,
)

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

GAUSS_KEYS = ("gauss_scale", "gauss_opacity", "gauss_quats")
TRAINABLE_PREFIXES = (
    "dpt_regressor_head",
    "dpt_feature_head",
    "pose_head",
    "scale_head",
)


@pytest.fixture(scope="session")
def ref_train():
    return torch.load(artifact("ref_train.pt"), weights_only=False)


@pytest.fixture(scope="session")
def mapsplat(device):
    "The model as built for training (configs/train_mapsplat.yaml) with the released weights."
    cfg = compose_config("train_mapsplat", ["machine=default"])
    model, load_result = build_model(
        cfg.model, checkpoint(PAPER_CKPT), device=device, strict=False
    )
    return model, load_result, cfg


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
    _, load_result, _ = mapsplat
    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_forward_matches_reference(mapsplat, ref_train, device, precision):
    model, _, _ = mapsplat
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


def test_train_step_matches_reference(mapsplat, ref_train, device):
    from mapanything.train import losses
    from mapanything.train.render_loss import render_loss_of_one_batch_multi_view

    model, _, cfg = mapsplat
    criterion = eval(cfg.loss.train_criterion, vars(losses)).to(device)
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    np.random.seed(0)
    batch = to_device(ref_train["batch"], device)
    result = render_loss_of_one_batch_multi_view(
        batch,
        model,
        criterion,
        device,
        use_amp=bool(cfg.train_params.amp),
        amp_dtype=cfg.train_params.amp_dtype,
        args=cfg,
    )
    loss, details = result["loss"]
    n_views = len(batch)
    (loss * (2 / n_views)).backward()

    # Forward quantities: deterministic
    compare_preds(
        [result[f"pred{i + 1}"] for i in range(4)], ref_train["train_preds"], atol=1e-6
    )
    for d_new, d_ref in zip(result["render_depths"], ref_train["train_render_depths"]):
        assert max_abs_diff(d_new.cpu(), d_ref) <= 1e-5
    assert float(loss) == pytest.approx(ref_train["train_loss"], rel=1e-6, abs=1e-9)
    for k, v in ref_train["train_loss_details"].items():
        assert float(details[k]) == pytest.approx(v, rel=1e-6, abs=1e-9), k

    # Gradients of the trained parameters
    grads = {
        n: p.grad.detach().float().cpu()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(TRAINABLE_PREFIXES)
    }
    assert sorted(grads) == sorted(ref_train["grads"]), (
        "set of trained parameters differs"
    )
    bad = []
    for n, g_ref in ref_train["grads"].items():
        scale = float(g_ref.abs().max()) + 1e-12
        rel = max_abs_diff(grads[n], g_ref) / scale
        if rel > 1e-3:
            bad.append((n, rel))
    assert not bad, f"gradients diverge (max |diff| / max |g_ref|): {bad[:10]}"
    model.zero_grad(set_to_none=True)


def test_train_step_options(mapsplat, ref_train, device):
    """
    The two switches of the training step that deviate from the paper run:
    - freeze_params_with_zero_lr: same loss and same gradients of the trained parameters,
    - exact_target_cameras: a slightly different loss (the paper run used bfloat16 camera matrices).
    """
    from omegaconf import open_dict

    from mapanything.train import losses
    from mapanything.train.render_loss import render_loss_of_one_batch_multi_view
    from mapanything.utils.train_tools import get_parameter_groups

    model, _, cfg = mapsplat
    criterion = eval(cfg.loss.train_criterion, vars(losses)).to(device)
    requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}

    def step(args):
        model.train()
        model.zero_grad(set_to_none=True)
        result = render_loss_of_one_batch_multi_view(
            to_device(ref_train["batch"], device),
            model,
            criterion,
            device,
            use_amp=bool(args.train_params.amp),
            amp_dtype=args.train_params.amp_dtype,
            args=args,
        )
        loss, _ = result["loss"]
        (loss * (2 / len(ref_train["batch"]))).backward()
        grads = {
            n: p.grad.detach().float().cpu()
            for n, p in model.named_parameters()
            if p.grad is not None and n.startswith(TRAINABLE_PREFIXES)
        }
        return float(loss), grads

    try:
        get_parameter_groups(
            model,
            cfg.train_params.lr,
            cfg.train_params.weight_decay,
            submodule_configs=cfg.train_params.submodule_configs,
            freeze_params_with_zero_lr=True,
        )
        frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
        assert any(n.startswith("info_sharing") for n in frozen)
        loss, grads = step(cfg)
        assert loss == pytest.approx(ref_train["train_loss"], rel=1e-6, abs=1e-9)
        assert sorted(grads) == sorted(ref_train["grads"])
        for n, g_ref in ref_train["grads"].items():
            scale = float(g_ref.abs().max()) + 1e-12
            assert max_abs_diff(grads[n], g_ref) / scale <= 1e-3, n

        exact = cfg.copy()
        with open_dict(exact):
            exact.train_params.exact_target_cameras = True
        loss_exact, _ = step(exact)
        assert loss_exact != pytest.approx(ref_train["train_loss"], rel=1e-4)
        assert loss_exact == pytest.approx(ref_train["train_loss"], rel=0.2)
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(requires_grad[n])
        model.zero_grad(set_to_none=True)
