# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Unit tests of the MapSplat training loss and of the gradient-norm logging (CPU).
"""

import math

import pytest
import torch

from mapanything.train.losses import DepthOnlyLoss, RobustRegressionLoss
from mapanything.train.training import parameter_group_gradient_norms


def make_views(num_views=4, H=12, W=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    gt = [1.0 + 4.0 * torch.rand(H, W, 1, generator=g) for _ in range(num_views)]
    pred = [d * (1.0 + 0.2 * torch.rand(H, W, 1, generator=g)) for d in gt]
    masks = [torch.rand(H, W, generator=g) > 0.2 for _ in range(num_views)]
    return gt, pred, masks


def criterion(**kwargs):
    return DepthOnlyLoss(RobustRegressionLoss(alpha=0.5, scaling_c=0.25), **kwargs)


def test_loss_is_zero_for_a_perfect_prediction():
    gt, _, masks = make_views()
    loss, details = criterion(gm_loss_weight=0.04)(gt, gt, masks)
    assert float(loss) == pytest.approx(0.0, abs=1e-7)
    assert set(details) == {"DepthOnlyLoss_depth", "DepthOnlyLoss_gradient_matching"}


def test_loss_is_positive_and_differentiable():
    gt, pred, masks = make_views()
    pred = [p.clone().requires_grad_(True) for p in pred]
    loss, details = criterion(gm_loss_weight=0.04)(gt, pred, masks)
    assert float(loss) > 0
    assert float(loss) == pytest.approx(
        details["DepthOnlyLoss_depth"] + details["DepthOnlyLoss_gradient_matching"],
        rel=1e-5,
    )
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in pred)
    # Pixels without valid ground truth do not receive gradient from the depth term
    loss_depth, _ = criterion()(
        gt, [p.detach().requires_grad_(True) for p in pred], masks
    )
    assert float(loss_depth) == pytest.approx(details["DepthOnlyLoss_depth"], rel=1e-5)


def test_invalid_pixels_do_not_change_the_loss():
    gt, pred, masks = make_views()
    loss, _ = criterion(gm_loss_weight=0.04)(gt, pred, masks)
    pred_changed = [
        torch.where(m[..., None], p, p * 7.0 + 3.0) for p, m in zip(pred, masks)
    ]
    gt_changed = [torch.where(m[..., None], d, d * 0.0) for d, m in zip(gt, masks)]
    loss_changed, _ = criterion(gm_loss_weight=0.04)(gt_changed, pred_changed, masks)
    assert float(loss_changed) == pytest.approx(float(loss), rel=1e-5)


def test_loss_is_invariant_to_the_scale_of_the_prediction():
    gt, pred, masks = make_views()
    loss, _ = criterion(gm_loss_weight=0.04)(gt, pred, masks)
    loss_scaled, _ = criterion(gm_loss_weight=0.04)(gt, [3.7 * p for p in pred], masks)
    assert float(loss_scaled) == pytest.approx(float(loss), rel=1e-4)
    # With gt_scale the prediction is normalized by the ground-truth factor: scale matters
    loss_gt, _ = criterion(gt_scale=True)(gt, pred, masks)
    loss_gt_scaled, _ = criterion(gt_scale=True)(gt, [3.7 * p for p in pred], masks)
    assert float(loss_gt_scaled) > 2 * float(loss_gt)


def test_normalization_is_per_image_row():
    """
    Behaviour of the released model's training loss (see the DepthOnlyLoss docstring): the
    normalization factor is the mean valid depth of each image row over all views, so the loss
    does not change when each row of the prediction is rescaled by its own factor.
    """
    gt, pred, masks = make_views(H=12)
    row_factors = torch.linspace(0.5, 3.0, 12).view(12, 1, 1)
    loss, _ = criterion()(gt, pred, masks)
    loss_rows, _ = criterion()(gt, [p * row_factors for p in pred], masks)
    assert float(loss_rows) == pytest.approx(float(loss), rel=1e-4)
    # A rescaling of each image column is not normalized away
    column_factors = torch.linspace(0.5, 3.0, 16).view(1, 16, 1)
    loss_columns, _ = criterion()(gt, [p * column_factors for p in pred], masks)
    assert float(loss_columns) > 2 * float(loss)


def test_views_without_valid_pixels():
    gt, pred, masks = make_views()
    empty = [torch.zeros_like(m) for m in masks]
    loss, details = criterion()(gt, pred, empty)
    assert float(loss) == 0.0 and loss.requires_grad and details == {}


def test_parameter_group_gradient_norms():
    a = torch.nn.Parameter(torch.zeros(3))
    b = torch.nn.Parameter(torch.zeros(4))
    optimizer = torch.optim.SGD([{"params": [a]}, {"params": [b]}], lr=0.1)
    a.grad = torch.tensor([3.0, 0.0, 0.0])
    b.grad = torch.tensor([0.0, 4.0, 0.0, 0.0])
    total = torch.nn.utils.clip_grad_norm_([a, b], 1.0)  # 5 before clipping, 1 after
    norms = parameter_group_gradient_norms(
        optimizer, {"head": [0], "default": [1]}, total, clip_grad=1.0
    )
    assert norms["grad_norm_pre/total"] == pytest.approx(5.0, rel=1e-4)
    assert norms["grad_norm_post/total"] == pytest.approx(1.0, rel=1e-4)
    assert norms["grad_norm_pre/head"] == pytest.approx(3.0, rel=1e-4)
    assert norms["grad_norm_post/head"] == pytest.approx(0.6, rel=1e-4)
    assert norms["grad_norm_pre/default"] == pytest.approx(4.0, rel=1e-4)
    assert math.isclose(norms["grad_norm_post/default"], 0.8, rel_tol=1e-4)


def test_zero_lr_default_group_can_be_frozen():
    from mapanything.utils.train_tools import get_parameter_groups

    def groups(freeze):
        model = torch.nn.ModuleDict(
            {"head": torch.nn.Linear(3, 2), "backbone": torch.nn.Linear(3, 3)}
        )
        param_groups, name_to_idx, _ = get_parameter_groups(
            model,
            lr=0,
            weight_decay=0.05,
            submodule_configs={"head": {"lr": 1e-3}},
            freeze_params_with_zero_lr=freeze,
        )
        return model, param_groups, name_to_idx

    model, param_groups, name_to_idx = groups(freeze=False)
    assert all(p.requires_grad for p in model.parameters())
    assert "default" in name_to_idx and len(param_groups) == 4
    model, param_groups, name_to_idx = groups(freeze=True)
    assert all(p.requires_grad for p in model["head"].parameters())
    assert not any(p.requires_grad for p in model["backbone"].parameters())
    assert list(name_to_idx) == ["head"] and len(param_groups) == 2


def test_sim3_alignment_uses_wxyz_quaternions():
    "Covariances of aligned Gaussians must be s^2 R Sigma R^T (quaternions are (w, x, y, z))."
    import numpy as np

    from mapanything.utils.gaussian_alignment import apply_sim3_to_gaussians
    from mapanything.utils.gaussian_inference import gaussian_covariances

    g = torch.Generator().manual_seed(0)
    gaussians = {
        "means": torch.randn(20, 3, generator=g),
        "quats": torch.nn.functional.normalize(torch.randn(20, 4, generator=g), dim=-1),
        "scales": 0.05 + torch.rand(20, 3, generator=g),
    }
    angle = 0.7
    R = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    s, t = 1.7, torch.tensor([0.3, -1.0, 2.0])
    means, quats, scales = apply_sim3_to_gaussians(
        gaussians["means"], gaussians["quats"], gaussians["scales"], s, R, t
    )
    torch.testing.assert_close(
        means, s * gaussians["means"] @ R.T + t, atol=1e-5, rtol=0
    )
    cov = gaussian_covariances(gaussians)
    cov_aligned = gaussian_covariances({"quats": quats, "scales": scales})
    expected = s**2 * np.einsum("ij,njk,lk->nil", R.numpy(), cov, R.numpy())
    np.testing.assert_allclose(cov_aligned, expected, rtol=1e-4, atol=1e-6)
