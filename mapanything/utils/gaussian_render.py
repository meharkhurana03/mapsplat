# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Gaussian construction and rasterization shared by training, evaluation and the demo.

MapSplat predicts one 3D Gaussian per input pixel. `merge_view_gaussians` gathers the Gaussians of
all input views of one multi-view set into a single set in the frame of the first input view, and
`render_gaussians` rasterizes that set with gsplat into RGB + expected depth ("RGB+D" mode: the
depth channel is the alpha-composited z-depth, sum_j z_j a_j T_j, not normalized by the
accumulated alpha).

Quaternion convention: the Gaussian head's `gauss_quats` are consumed by gsplat as (w, x, y, z)
during training, so they are passed to gsplat unchanged. Camera poses and the utilities in
`mapanything.utils.geometry` use (x, y, z, w).
"""

import torch


def unnormalize_images(images, norm_mean, norm_std):
    """Undo the image normalization: (..., 3) normalized values -> [0, 1]."""
    norm_mean = norm_mean.to(images.device, non_blocking=True)
    norm_std = norm_std.to(images.device, non_blocking=True)
    return (images * norm_std + norm_mean).clip(0, 1)


def render_gaussians(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, device
):
    """
    Rasterize Gaussians into RGB + expected z-depth.

    Args:
        means: (N, 3) Gaussian centers in the frame the cameras are expressed in.
        quats: (N, 4) rotations, (w, x, y, z).
        scales: (N, 3) standard deviations along the Gaussian axes.
        opacities: (N,) opacities in [0, 1].
        colors: (N, 3) RGB colors, or None (white).
        viewmats: (4, 4) or (T, 4, 4) world-to-camera matrices.
        Ks: (3, 3) or (T, 3, 3) pinhole intrinsics.
        width, height: image size.
        device: device to rasterize on.

    Returns:
        (render_colors (T, H, W, 4) with RGB in [..., :3] and z-depth in [..., 3],
         render_alphas (T, H, W, 1), meta) as returned by gsplat.
    """
    try:
        from gsplat.rendering import rasterization
    except ImportError as e:
        raise ImportError(
            'Rendering Gaussians requires gsplat: pip install -e ".[mapsplat]"'
        ) from e

    if viewmats.ndim == 2:
        viewmats = viewmats[None]
    if Ks.ndim == 2:
        Ks = Ks[None]
    return rasterization(
        means.to(device, non_blocking=True),
        quats.to(device, non_blocking=True),
        scales.to(device, non_blocking=True),
        opacities.to(device, non_blocking=True),
        colors.to(device, non_blocking=True)
        if colors is not None
        else torch.ones_like(scales).to(device),
        viewmats.to(device, non_blocking=True),
        Ks.to(device, non_blocking=True),
        width,
        height,
        render_mode="RGB+D",
        packed=False,
        distributed=False,
    )


def merge_view_gaussians(
    preds,
    b,
    views=None,
    norm_mean=None,
    norm_std=None,
    ignore_colors=True,
    gaussian_stride=1,
    depth_scale=True,
    scale_clamp_max=0.3,
):
    """
    Merge the per-pixel Gaussians of all input views of batch element `b` into one set.

    Gaussian means are the predicted `pts3d` (already in the frame of the first input view).
    With `depth_scale`, the head's per-pixel scale factor (1e-3 * softplus(s)) is multiplied by the
    predicted depth along the ray and clamped to [1e-6, scale_clamp_max].

    Args:
        preds: list (one dict per input view) of model outputs with pts3d (B, H, W, 3),
            gauss_scale (B, H, W, 3), gauss_opacity (B, H, W), gauss_quats (B, H, W, 4) and
            depth_along_ray (B, H, W, 1).
        b: batch element.
        views: input views (needed for colors unless ignore_colors).
        norm_mean, norm_std: image normalization (needed for colors unless ignore_colors).
        ignore_colors: skip colors (training renders depth only).
        gaussian_stride: keep every `gaussian_stride`-th pixel in H and W.
        depth_scale: multiply scales by depth_along_ray (see above).
        scale_clamp_max: upper clamp of the depth-scaled scales.

    Returns:
        (means (N, 3), scales (N, 3), opacities (N,), quats (N, 4), colors (N, 3) or None), float32.
    """
    s = gaussian_stride
    means, scales, opacities, quats, colors = [], [], [], [], []
    for view_idx, pred in enumerate(preds):
        means.append(pred["pts3d"][b, ::s, ::s, :].reshape(-1, 3).float())
        if not ignore_colors:
            img = (
                views[view_idx]["img"][b, :, ::s, ::s]
                .permute(1, 2, 0)
                .contiguous()
                .reshape(-1, 3)
            )
            colors.append(unnormalize_images(img, norm_mean, norm_std).float())
        view_scales = pred["gauss_scale"][b, ::s, ::s, :].reshape(-1, 3).float()
        if depth_scale:
            view_depth = pred["depth_along_ray"][b, ::s, ::s, :].reshape(-1, 1).float()
            view_scales = (view_scales * view_depth).clamp(
                min=1e-6, max=scale_clamp_max
            )
        scales.append(view_scales)
        opacities.append(pred["gauss_opacity"][b, ::s, ::s].reshape(-1).float())
        quats.append(pred["gauss_quats"][b, ::s, ::s, :].reshape(-1, 4).float())
    return (
        torch.cat(means, dim=0),
        torch.cat(scales, dim=0),
        torch.cat(opacities, dim=0),
        torch.cat(quats, dim=0),
        None if ignore_colors else torch.cat(colors, dim=0),
    )
