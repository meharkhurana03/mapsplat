# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Unit tests of the MapSplat Gaussian head (CPU, no weights).
"""

import math

import torch
import torch.nn.functional as F

from mapanything.models.mapanything.gaussian_head import (
    GAUSSIAN_PARAM_DIM,
    GaussianDPTRegressionProcessor,
    GaussianOpacityAdaptor,
    GaussianQuaternionAdaptor,
    GaussianScaleAdaptor,
    RayDirectionsPlusDepthPlusGaussiansWithConfidenceAndMaskAdaptor,
)
from uniception.models.prediction_heads.adaptors import (
    RayDirectionsPlusDepthWithConfidenceAndMaskAdaptor,
)
from uniception.models.prediction_heads.base import AdaptorInput
from uniception.models.prediction_heads.dpt import (
    DPTFeatureInput,
    DPTRegressionProcessor,
)

# Adaptor settings of MapAnything-V1.1 (configs/model/pred_head/adaptor_config/)
ADAPTOR_KWARGS = {
    "name": "test",
    "ray_directions_mode": "linear",
    "ray_directions_normalize_to_unit_sphere": True,
    "ray_directions_normalize_to_unit_image_plane": False,
    "ray_directions_vmin": -math.inf,
    "ray_directions_vmax": math.inf,
    "ray_directions_clamp_min_of_z_dir": False,
    "ray_directions_z_dir_min": -math.inf,
    "depth_mode": "exp",
    "depth_vmin": 0,
    "depth_vmax": math.inf,
    "confidence_type": "exp",
    "confidence_vmin": 1,
    "confidence_vmax": math.inf,
}
MAPANYTHING_DIM = 6  # ray directions (3), depth along ray (1), confidence (1), mask (1)


def _processors(checkpoint_gradient=False):
    torch.manual_seed(0)
    base = DPTRegressionProcessor(input_feature_dim=32, output_dim=MAPANYTHING_DIM)
    gauss = GaussianDPTRegressionProcessor(
        input_feature_dim=32,
        output_dim=MAPANYTHING_DIM + GAUSSIAN_PARAM_DIM,
        checkpoint_gradient=checkpoint_gradient,
    )
    return base, gauss


def test_processor_adds_only_the_gaussian_branch():
    base, gauss = _processors()
    base_keys = set(base.state_dict())
    gauss_keys = set(gauss.state_dict())
    assert gauss_keys - base_keys == {
        "conv3.0.weight",
        "conv3.0.bias",
        "conv3.2.weight",
        "conv3.2.bias",
    }
    assert base_keys <= gauss_keys
    assert gauss.conv3[2].out_channels == GAUSSIAN_PARAM_DIM
    # A MapAnything checkpoint loads with conv3 as the only missing keys
    result = gauss.load_state_dict(base.state_dict(), strict=False)
    assert sorted(result.missing_keys) == sorted(gauss_keys - base_keys)
    assert result.unexpected_keys == []


def test_processor_keeps_the_mapanything_branch_unchanged():
    base, gauss = _processors()
    gauss.load_state_dict(base.state_dict(), strict=False)
    x = DPTFeatureInput(
        features_upsampled_8x=torch.randn(2, 32, 12, 16), target_output_shape=(21, 28)
    )
    with torch.no_grad():
        out_base = base(x).decoded_channels
        out_gauss = gauss(x).decoded_channels
    assert out_gauss.shape == (2, MAPANYTHING_DIM + GAUSSIAN_PARAM_DIM, 21, 28)
    # Channel order: [Gaussian (8), MapAnything (6)]
    assert torch.equal(out_gauss[:, GAUSSIAN_PARAM_DIM:], out_base)


def test_processor_gradient_checkpointing_is_equivalent():
    _, plain = _processors(checkpoint_gradient=False)
    _, ckpt = _processors(checkpoint_gradient=True)
    ckpt.load_state_dict(plain.state_dict())
    feats = torch.randn(1, 32, 8, 8, requires_grad=True)
    x = DPTFeatureInput(features_upsampled_8x=feats, target_output_shape=(16, 16))
    out_plain = plain(x).decoded_channels
    out_ckpt = ckpt(x).decoded_channels
    assert torch.equal(out_plain, out_ckpt)
    (g_plain,) = torch.autograd.grad(out_plain.sum(), feats)
    (g_ckpt,) = torch.autograd.grad(out_ckpt.sum(), feats)
    torch.testing.assert_close(g_plain, g_ckpt, rtol=1e-6, atol=1e-7)


def test_gaussian_parameter_activations():
    x = torch.linspace(-8, 8, 3 * 5 * 8).view(1, 3, 5, 8)
    scale = GaussianScaleAdaptor("s")(
        AdaptorInput(adaptor_feature=x, output_shape_hw=(5, 8))
    ).value
    torch.testing.assert_close(scale, 1e-3 * F.softplus(x), rtol=0, atol=0)
    assert (scale > 0).all()

    logits = torch.linspace(-12, 12, 40).view(1, 1, 5, 8)
    opacity = GaussianOpacityAdaptor("o")(
        AdaptorInput(adaptor_feature=logits, output_shape_hw=(5, 8))
    ).value
    torch.testing.assert_close(opacity, torch.sigmoid(logits), rtol=0, atol=1e-7)
    assert ((opacity >= 0) & (opacity <= 1)).all()

    q = torch.randn(2, 4, 5, 8)
    quats = GaussianQuaternionAdaptor("q")(
        AdaptorInput(adaptor_feature=q, output_shape_hw=(5, 8))
    ).value
    torch.testing.assert_close(
        quats.norm(dim=1), torch.ones(2, 5, 8), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(quats, F.normalize(q, dim=1), atol=1e-6, rtol=0)


def test_dense_adaptor_channel_layout():
    torch.manual_seed(1)
    B, H, W = 2, 6, 9
    head_out = torch.randn(B, GAUSSIAN_PARAM_DIM + MAPANYTHING_DIM, H, W)
    gauss_adaptor = RayDirectionsPlusDepthPlusGaussiansWithConfidenceAndMaskAdaptor(
        **ADAPTOR_KWARGS
    )
    base_adaptor = RayDirectionsPlusDepthWithConfidenceAndMaskAdaptor(**ADAPTOR_KWARGS)
    assert gauss_adaptor.required_channels == GAUSSIAN_PARAM_DIM + MAPANYTHING_DIM
    assert not list(gauss_adaptor.parameters())

    out = gauss_adaptor(AdaptorInput(adaptor_feature=head_out, output_shape_hw=(H, W)))
    ref = base_adaptor(
        AdaptorInput(
            adaptor_feature=head_out[:, GAUSSIAN_PARAM_DIM:], output_shape_hw=(H, W)
        )
    )
    # Output value channels: [ray directions (3), depth (1), scale (3), opacity (1), quaternion (4)]
    assert out.value.shape == (B, 4 + GAUSSIAN_PARAM_DIM, H, W)
    # The MapAnything quantities are those of the MapAnything adaptor on the same channels
    assert torch.equal(out.value[:, :4], ref.value)
    assert torch.equal(out.confidence, ref.confidence)
    assert torch.equal(out.mask, ref.mask)
    assert torch.equal(out.logits, ref.logits)
    # The Gaussian quantities come from the first 8 head channels, in the order scale, opacity, quaternion
    raw_scale, raw_opacity, raw_quat = head_out[:, :GAUSSIAN_PARAM_DIM].split(
        [3, 1, 4], dim=1
    )
    torch.testing.assert_close(
        out.value[:, 4:7], 1e-3 * F.softplus(raw_scale), rtol=0, atol=0
    )
    torch.testing.assert_close(
        out.value[:, 7:8], torch.sigmoid(raw_opacity), rtol=0, atol=1e-7
    )
    torch.testing.assert_close(
        out.value[:, 8:12], F.normalize(raw_quat, dim=1), rtol=0, atol=1e-6
    )
