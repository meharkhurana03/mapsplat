# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
One MapSplat training step: predict Gaussians from the input views, render their depth at the
target views with the ground-truth cameras, and compare the rendered depth with ground truth.

With the configuration of the paper (configs/train_params/mapsplat_paper.yaml), each multi-view
set has 8 views. The N = 4 input views [0..3] are encoded. The Gaussians of all 4 are merged
(`merge_view_gaussians`) and rendered at all 8 views, i.e. the 4 input views and the K = 4 novel
views [4..7]. DepthOnlyLoss compares each rendered depth map with ground truth on the pixels with
valid ground-truth depth. No other loss acts on the Gaussians or on the MapAnything outputs.
"""

import warnings

import torch

from mapanything.train.losses import DepthOnlyLoss
from mapanything.utils.device import get_amp_dtype, get_autocast_device_type
from mapanything.utils.gaussian_alignment import (
    apply_scale_to_gaussians,
    apply_sim3_to_gaussians,
    compute_scale_from_pointclouds,
    umeyama_sim3,
)
from mapanything.utils.gaussian_render import merge_view_gaussians, render_gaussians
from mapanything.utils.geometry import convert_z_depth_to_depth_along_ray
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

# Batch entries that stay on the CPU
CPU_KEYS = {
    "depthmap",
    "dataset",
    "label",
    "instance",
    "idx",
    "true_shape",
    "rng",
    "data_norm_type",
}


def align_gaussians_for_training(
    means, quats, scales, reference_batch, reference_preds, b, mode, device, subsample=4
):
    """
    Align merged Gaussians to the ground-truth frame of the first reference view.

    The alignment ("scale" or "sim3") is estimated without gradient from predicted and ground-truth
    points of the reference views (every `subsample`-th pixel) and applied to the Gaussians. The
    recipe of the paper uses "as_is" (no alignment): MapAnything predicts metric geometry in the
    frame of the first view.
    """
    if mode == "as_is":
        return means, quats, scales
    gt_w2first = torch.linalg.inv(reference_batch[0]["camera_pose"][b])
    gt_pts, pred_pts = [], []
    for k in range(len(reference_batch)):
        gt_c2first = (gt_w2first @ reference_batch[k]["camera_pose"][b]).float()
        gt_sub = (
            reference_batch[k]["pts3d_cam"][b][::subsample, ::subsample]
            .reshape(-1, 3)
            .float()
        )
        valid = gt_sub.norm(dim=-1) > 1e-8
        gt_pts.append((gt_c2first[:3, :3] @ gt_sub[valid].T).T + gt_c2first[:3, 3])
        pred_pts.append(
            reference_preds[k]["pts3d"][b][::subsample, ::subsample]
            .reshape(-1, 3)
            .float()[valid]
        )
    gt_pts, pred_pts = torch.cat(gt_pts), torch.cat(pred_pts)
    if pred_pts.shape[0] < 10:
        warnings.warn(
            f"too few valid points ({pred_pts.shape[0]}) for alignment, skipping",
            stacklevel=2,
        )
        return means, quats, scales
    with torch.no_grad():
        if mode == "scale":
            s = compute_scale_from_pointclouds(pred_pts, gt_pts)
        elif mode == "sim3":
            s, R, t = umeyama_sim3(pred_pts.cpu().numpy().T, gt_pts.cpu().numpy().T)
            R = torch.from_numpy(R).float().to(device)
            t = torch.from_numpy(t).float().to(device).view(3)
        else:
            raise ValueError(f"Unknown alignment mode: {mode}")
    if mode == "scale":
        means, scales = apply_scale_to_gaussians(means, scales, s)
    else:
        means, quats, scales = apply_sim3_to_gaussians(means, quats, scales, s, R, t)
    return means, quats, scales


def render_loss_of_one_batch_multi_view(
    batch,
    model,
    criterion,
    device,
    use_amp=False,
    amp_dtype="bf16",
    ret=None,
    args=None,
):
    """
    Forward one batch, render the target views and compute the loss on the rendered depth.

    Rendering parameters are read from `args.train_params` (defaults in parentheses):
        input_view_ids:      views encoded by the model (all)
        reference_view_ids:  views whose Gaussians are merged, a subset of input_view_ids ([0])
        target_view_ids:     views that are rendered and supervised (all but the first)
        gaussian_stride:     keep every n-th Gaussian in H and W (1)
        gaussian_alignment_mode: as_is | scale | sim3 (as_is)
        gaussian_scale_clamp_max: upper clamp of the Gaussian scales after alignment (0.3)
        depth_scale:         absolute scale = predicted relative scale * depth along ray (True)
        ignore_colors:       render without colours (True)
        exact_target_cameras: compute the target camera matrices in float64 (False). The released
            model was trained with False: the matrices were computed inside the autocast region,
            i.e. in bfloat16 (8 significant bits), which displaces the target cameras by about
            1 cm on average (more for scenes far from the world origin).

    Args:
        batch: List of collated view dicts (all views of the multi-view sets).
        model: MapAnything with the Gaussian head (configs/model/mapsplat.yaml).
        criterion: DepthOnlyLoss, or None to only render.
        device: Device of this process.
        use_amp, amp_dtype: Mixed precision of the forward pass and of rendering.
        ret: Return only this key of the result dict (e.g. "loss").
        args: Composed training config.

    Returns:
        dict with view{i}, pred{i}, loss = (loss, details), and render_depths, target_depths,
        valid_masks as lists over (batch element, target view).
    """
    tp = getattr(args, "train_params", None) if args is not None else None

    def get(key, default):
        return getattr(tp, key, default) if tp is not None else default

    input_view_ids = get("input_view_ids", None)
    reference_view_ids = get("reference_view_ids", None)
    target_view_ids = get("target_view_ids", None)
    gaussian_stride = get("gaussian_stride", 1)
    ignore_colors = get("ignore_colors", True)
    alignment_mode = get("gaussian_alignment_mode", "as_is")
    scale_clamp_max = get("gaussian_scale_clamp_max", 0.3)
    depth_scale = get("depth_scale", True)
    exact_target_cameras = get("exact_target_cameras", False)

    norm_type = batch[0]["data_norm_type"][0]
    if norm_type not in IMAGE_NORMALIZATION_DICT:
        raise ValueError(f"Unknown data_norm_type: {norm_type}")
    norm_mean = IMAGE_NORMALIZATION_DICT[norm_type].mean.to(device, non_blocking=True)
    norm_std = IMAGE_NORMALIZATION_DICT[norm_type].std.to(device, non_blocking=True)

    for view in batch:
        for name in list(view):
            if name not in CPU_KEYS:
                view[name] = view[name].to(device, non_blocking=True)

    total_views = len(batch)
    input_view_ids = (
        list(range(total_views)) if input_view_ids is None else list(input_view_ids)
    )
    reference_view_ids = [0] if reference_view_ids is None else list(reference_view_ids)
    target_view_ids = (
        list(range(1, total_views))
        if target_view_ids is None
        else list(target_view_ids)
    )
    for name, ids in (
        ("input", input_view_ids),
        ("reference", reference_view_ids),
        ("target", target_view_ids),
    ):
        if ids and (max(ids) >= total_views or min(ids) < 0):
            raise ValueError(
                f"{name}_view_ids {ids} out of range for a batch with {total_views} views"
            )
    if not all(r in input_view_ids for r in reference_view_ids):
        raise ValueError(
            f"reference_view_ids {reference_view_ids} must be a subset of input_view_ids {input_view_ids}"
        )
    if not target_view_ids:
        raise ValueError("MapSplat training needs at least one target view")

    input_batch = [batch[i] for i in input_view_ids]
    reference_batch = [batch[i] for i in reference_view_ids]
    target_batch = [batch[i] for i in target_view_ids]
    num_targets = len(target_batch)

    device_type = get_autocast_device_type(device)
    autocast_dtype = get_amp_dtype(device, amp_dtype) if use_amp else torch.float32
    with torch.autocast(device_type, enabled=bool(use_amp), dtype=autocast_dtype):
        preds = model(input_batch)
        input_to_pred_idx = {
            input_id: pred_idx for pred_idx, input_id in enumerate(input_view_ids)
        }
        reference_preds = [preds[input_to_pred_idx[r]] for r in reference_view_ids]
        height, width = input_batch[0]["img"].shape[-2:]

        render_depths, target_depths, valid_masks = [], [], []
        all_scales, all_opacities = [], []
        for b in range(preds[0]["pts3d"].shape[0]):
            w2first = torch.linalg.inv(reference_batch[0]["camera_pose"][b])
            means, scales, opacities, quats, colors = merge_view_gaussians(
                reference_preds,
                b,
                views=reference_batch,
                norm_mean=norm_mean,
                norm_std=norm_std,
                ignore_colors=ignore_colors,
                gaussian_stride=gaussian_stride,
                depth_scale=depth_scale,
                scale_clamp_max=(
                    scale_clamp_max
                    if scale_clamp_max is not None and scale_clamp_max > 0
                    else float("inf")
                ),
            )
            means, quats, scales = align_gaussians_for_training(
                means,
                quats,
                scales,
                reference_batch,
                reference_preds,
                b,
                alignment_mode,
                device,
            )
            # Clamp in (post-alignment) ground-truth units
            if scale_clamp_max is not None and scale_clamp_max > 0:
                scales = scales.clamp_max(scale_clamp_max)

            viewmats, Ks, gt_depths = [], [], []
            for t in range(num_targets):
                target_pose = target_batch[t]["camera_pose"][b]
                if exact_target_cameras:
                    # float64 is not affected by autocast or TF32
                    first_pose = reference_batch[0]["camera_pose"][b]
                    viewmat = (
                        torch.linalg.inv(target_pose.double()) @ first_pose.double()
                    )
                else:
                    # As for the released model: this product runs under autocast (bfloat16)
                    viewmat = torch.linalg.inv(target_pose) @ torch.linalg.inv(w2first)
                viewmats.append(viewmat.to(device, non_blocking=True).float())
                Ks.append(target_batch[t]["camera_intrinsics"].float()[b])
                gt_depths.append(target_batch[t]["depth_along_ray"][b])
            Ks = torch.stack(Ks)
            render_colors, _, _ = render_gaussians(
                means,
                quats,
                scales,
                opacities,
                None if ignore_colors else colors,
                torch.stack(viewmats),
                Ks,
                width,
                height,
                device,
            )
            depth_along_ray = convert_z_depth_to_depth_along_ray(
                render_colors[..., 3:4].squeeze(-1), Ks
            ).unsqueeze(-1)
            for t in range(num_targets):
                render_depths.append(depth_along_ray[t])
                target_depths.append(gt_depths[t])
                valid_masks.append(gt_depths[t].squeeze(-1) > 0.0)
                all_scales.append(scales)
                all_opacities.append(opacities)

        loss = None
        if criterion is not None:
            if not isinstance(criterion, DepthOnlyLoss):
                raise TypeError(
                    f"MapSplat is trained with DepthOnlyLoss, got {type(criterion).__name__}"
                )
            with torch.autocast(device_type, enabled=False):
                loss = criterion(
                    target_depths, render_depths, valid_masks, all_scales, all_opacities
                )

    result = {f"view{i + 1}": view for i, view in enumerate(batch)}
    result.update({f"pred{i + 1}": pred for i, pred in enumerate(preds)})
    result["loss"] = loss
    result["render_depths"] = [r.detach() for r in render_depths]
    result["target_depths"] = [r.detach() for r in target_depths]
    result["valid_masks"] = [r.detach() for r in valid_masks]
    return result[ret] if ret else result
