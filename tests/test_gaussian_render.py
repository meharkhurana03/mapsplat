# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Unit tests of Gaussian assembly (CPU) and of the rendered depth (GPU, synthetic Gaussians).
"""

import pytest
import torch

from mapanything.utils.gaussian_render import merge_view_gaussians, render_gaussians


def fake_preds(num_views=2, B=2, H=4, W=6, depth=5.0, scale=1e-2):
    torch.manual_seed(0)
    preds = []
    for _ in range(num_views):
        preds.append(
            {
                "pts3d": torch.randn(B, H, W, 3),
                "gauss_scale": torch.full((B, H, W, 3), scale),
                "gauss_opacity": torch.rand(B, H, W),
                "gauss_quats": torch.nn.functional.normalize(
                    torch.randn(B, H, W, 4), dim=-1
                ),
                "depth_along_ray": torch.full((B, H, W, 1), depth),
            }
        )
    return preds


def test_merge_concatenates_the_views_of_one_batch_element():
    preds = fake_preds()
    means, scales, opacities, quats, colors = merge_view_gaussians(preds, b=1)
    n = 2 * 4 * 6
    assert means.shape == (n, 3) and scales.shape == (n, 3)
    assert opacities.shape == (n,) and quats.shape == (n, 4)
    assert colors is None
    # View-major, row-major order
    assert torch.equal(means[: 4 * 6], preds[0]["pts3d"][1].reshape(-1, 3))
    assert torch.equal(means[4 * 6 :], preds[1]["pts3d"][1].reshape(-1, 3))
    assert torch.equal(opacities[4 * 6 :], preds[1]["gauss_opacity"][1].reshape(-1))


def test_scale_is_relative_to_depth_and_clamped():
    preds = fake_preds(depth=5.0, scale=1e-2)
    _, scales, _, _, _ = merge_view_gaussians(preds, b=0)
    torch.testing.assert_close(scales, torch.full_like(scales, 5e-2))
    _, scales, _, _, _ = merge_view_gaussians(preds, b=0, scale_clamp_max=0.03)
    torch.testing.assert_close(scales, torch.full_like(scales, 0.03))
    _, scales, _, _, _ = merge_view_gaussians(fake_preds(scale=0.0), b=0)
    torch.testing.assert_close(scales, torch.full_like(scales, 1e-6))
    _, scales, _, _, _ = merge_view_gaussians(preds, b=0, depth_scale=False)
    torch.testing.assert_close(scales, torch.full_like(scales, 1e-2))


def test_stride_subsamples_pixels():
    preds = fake_preds(H=4, W=6)
    means, _, _, _, _ = merge_view_gaussians(preds, b=0, gaussian_stride=2)
    assert means.shape == (2 * 2 * 3, 3)
    assert torch.equal(means[:6], preds[0]["pts3d"][0, ::2, ::2].reshape(-1, 3))


def test_colors_are_the_unnormalized_input_pixels():
    preds = fake_preds(num_views=1)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    rgb = torch.rand(2, 4, 6, 3)
    views = [{"img": ((rgb - mean) / std).permute(0, 3, 1, 2)}]
    _, _, _, _, colors = merge_view_gaussians(
        preds, b=0, views=views, norm_mean=mean, norm_std=std, ignore_colors=False
    )
    torch.testing.assert_close(colors, rgb[0].reshape(-1, 3), atol=1e-6, rtol=0)


@pytest.mark.gpu
def test_rendered_depth_is_alpha_composited_and_not_normalized(device):
    """
    The depth channel is sum_j z_j a_j T_j. For two large fronto-parallel Gaussians at z = 2 and
    z = 4 with opacity 0.5, the centre pixel gets 2 * 0.5 + 4 * 0.5 * 0.5 = 2 and alpha 0.75;
    for the front one alone, depth = opacity * z.
    """
    pytest.importorskip("gsplat")
    K = torch.tensor([[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]])
    viewmat = torch.eye(4)
    quats = torch.tensor([[1.0, 0, 0, 0]] * 2)
    scales = torch.full((2, 3), 3.0)
    means = torch.tensor([[0.0, 0, 2.0], [0.0, 0, 4.0]])
    opacities = torch.tensor([0.5, 0.5])

    colors, alphas, _ = render_gaussians(
        means[:1],
        quats[:1],
        scales[:1],
        opacities[:1],
        None,
        viewmat,
        K,
        64,
        64,
        device,
    )
    assert colors.shape == (1, 64, 64, 4) and alphas.shape == (1, 64, 64, 1)
    assert float(alphas[0, 32, 32, 0]) == pytest.approx(0.5, abs=2e-3)
    assert float(colors[0, 32, 32, 3]) == pytest.approx(0.5 * 2.0, abs=5e-3)

    colors, alphas, _ = render_gaussians(
        means, quats, scales, opacities, None, viewmat, K, 64, 64, device
    )
    assert float(alphas[0, 32, 32, 0]) == pytest.approx(0.75, abs=3e-3)
    assert float(colors[0, 32, 32, 3]) == pytest.approx(2.0, abs=1e-2)


@pytest.mark.gpu
def test_pixels_without_gaussians_have_zero_depth_and_alpha(device):
    pytest.importorskip("gsplat")
    K = torch.tensor([[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]])
    colors, alphas, _ = render_gaussians(
        torch.tensor([[0.0, 0, 2.0]]),
        torch.tensor([[1.0, 0, 0, 0]]),
        torch.full((1, 3), 0.01),
        torch.tensor([0.9]),
        None,
        torch.eye(4),
        K,
        64,
        64,
        device,
    )
    assert float(alphas[0, 2, 2, 0]) == 0.0
    assert float(colors[0, 2, 2, 3]) == 0.0
    assert float(alphas[0, 32, 32, 0]) > 0.2
