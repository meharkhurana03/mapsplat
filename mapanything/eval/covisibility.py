# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Per-pixel covisibility of a novel view with respect to the input views.

A novel-view pixel is evaluated through its ground-truth 3D point X (world frame). Three
definitions are provided:

frustum
    X is covisible if it projects inside the image of at least one input view, in front of the
    camera (z > 0.01). Occlusion is ignored: a point behind a wall that is inside an input frustum
    counts as covisible. This is the split of the paper's Table 1.

depth_assoc
    X is covisible if, for at least one input view, it projects inside the image (z > 0.04) and the
    input view's ground-truth z-depth d at that pixel agrees with X's depth z:
        |z - d| < abs_thres + rel_thres * z - log(0.5) * temp     (0.1, 0.005, 0.1 by default),
    the definition used to precompute the datasets' covisibility. All other pixels are
    non-covisible, which conflates "occluded in every input view" with "no input view has ground-truth
    depth there": on sparse ground truth (ETH3D, ~27% valid pixels) the latter dominates.

depth_assoc_strict
    Three-way split with the same per-view test:
        covisible      - the depth_assoc covisible set;
        non-covisible  - for every input view, X is outside the image (or behind the camera) or
                         lies behind the input view's valid ground-truth surface (z - d >= tolerance);
        ambiguous      - neither: some input view sees X's pixel without valid ground-truth depth, or
                         reports a surface behind X (z - d <= -tolerance, inconsistent ground truth).
    The covisible set is identical to depth_assoc, and non-covisible is a subset of depth_assoc's.

Masks are returned only for pixels with valid ground-truth depth in the novel view.
"""

import math

import torch
import torch.nn.functional as F

COVIS_MODES = ("frustum", "depth_assoc", "depth_assoc_strict")


def _homogeneous(points):
    return torch.cat(
        [
            points,
            torch.ones(points.shape[0], 1, device=points.device, dtype=points.dtype),
        ],
        dim=-1,
    )


def covisibility_frustum(
    target_pts3d_world,
    target_valid_mask,
    input_c2w,
    input_K,
    height,
    width,
    device,
    min_depth=0.01,
):
    """
    Frustum covisibility (see module docstring).

    Args:
        target_pts3d_world: (H, W, 3) ground-truth world points of the novel view.
        target_valid_mask: (H, W) valid ground-truth depth of the novel view.
        input_c2w: (K, 4, 4) camera-to-world poses of the input views.
        input_K: (K, 3, 3) intrinsics of the input views (same image size as the novel view).
        height, width: novel-view image size.
        min_depth: minimum z in the input camera to count as in front of it.

    Returns:
        (H, W) bool mask of covisible pixels.
    """
    num_inputs = input_c2w.shape[0]
    pts = _homogeneous(target_pts3d_world.reshape(-1, 3).float().to(device))  # (N, 4)
    w2c = torch.linalg.inv(input_c2w.float().to(device))  # (K, 4, 4)
    pts_cam = torch.bmm(
        w2c[:, :3, :], pts.T.unsqueeze(0).expand(num_inputs, -1, -1)
    ).permute(0, 2, 1)  # (K, N, 3)

    z = pts_cam[:, :, 2]
    in_front = z > min_depth
    Kf = input_K.float().to(device)
    fx, fy = Kf[:, 0, 0].view(num_inputs, 1), Kf[:, 1, 1].view(num_inputs, 1)
    cx, cy = Kf[:, 0, 2].view(num_inputs, 1), Kf[:, 1, 2].view(num_inputs, 1)
    z_safe = z.clamp(min=1e-6)
    u = pts_cam[:, :, 0] / z_safe * fx + cx
    v = pts_cam[:, :, 1] / z_safe * fy + cy
    in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)

    covisible = (in_front & in_bounds).any(dim=0).reshape(height, width)
    return covisible & target_valid_mask.bool().to(device)


def _depth_association(
    target_pts3d_world,
    input_c2w,
    input_K,
    input_depth_z,
    input_valid,
    device,
    abs_thres,
    rel_thres,
    temp,
    min_depth,
):
    """Per input view and novel-view point: in-image flag, sampled input validity, signed depth error and tolerance."""
    num_inputs = input_c2w.shape[0]
    Hi, Wi = input_depth_z.shape[-2], input_depth_z.shape[-1]
    pts = _homogeneous(target_pts3d_world.reshape(-1, 3).float().to(device))  # (N, 4)
    N = pts.shape[0]
    w2c = torch.linalg.inv(input_c2w.float().to(device))
    pts_cam = torch.bmm(
        w2c[:, :3, :], pts.T.unsqueeze(0).expand(num_inputs, -1, -1)
    ).permute(0, 2, 1)  # (K, N, 3)

    z = pts_cam[:, :, 2]
    # Same projection as the dataset covisibility preprocessing: |z| in the divide, (row, col) = (y, x).
    Kf = input_K.float().to(device)
    z_abs = z.abs().clamp(min=1e-5)
    col = Kf[:, 0, 0].view(num_inputs, 1) * pts_cam[:, :, 0] / z_abs + Kf[:, 0, 2].view(
        num_inputs, 1
    )
    row = Kf[:, 1, 1].view(num_inputs, 1) * pts_cam[:, :, 1] / z_abs + Kf[:, 1, 2].view(
        num_inputs, 1
    )
    in_img = (row >= 0) & (row < Hi) & (col >= 0) & (col < Wi) & (z > min_depth)

    grid = (
        torch.stack(
            [2.0 * col / max(Wi - 1, 1) - 1.0, 2.0 * row / max(Hi - 1, 1) - 1.0], dim=-1
        )
        .clamp(-1.0, 1.0)
        .view(num_inputs, N, 1, 2)
    )
    depth_lu = F.grid_sample(
        input_depth_z.float().to(device).unsqueeze(1),
        grid,
        mode="nearest",
        align_corners=True,
    )[:, 0, :, 0]
    valid_lu = (
        F.grid_sample(
            input_valid.float().to(device).unsqueeze(1),
            grid,
            mode="nearest",
            align_corners=True,
        )[:, 0, :, 0]
        > 0.5
    )
    signed_err = z - depth_lu
    tol = abs_thres + rel_thres * z - math.log(0.5) * temp
    return in_img, valid_lu, signed_err, tol


def covisibility_depth_assoc(
    target_pts3d_world,
    target_valid_mask,
    input_c2w,
    input_K,
    input_depth_z,
    input_valid,
    height,
    width,
    device,
    abs_thres=0.1,
    rel_thres=0.005,
    temp=0.1,
    min_depth=0.04,
):
    """
    Depth-association covisibility (see module docstring).

    Args (in addition to `covisibility_frustum`):
        input_depth_z: (K, Hi, Wi) ground-truth z-depth of the input views.
        input_valid: (K, Hi, Wi) valid ground-truth depth of the input views.

    Returns:
        (H, W) bool mask of covisible pixels.
    """
    in_img, valid_lu, signed_err, tol = _depth_association(
        target_pts3d_world,
        input_c2w,
        input_K,
        input_depth_z,
        input_valid,
        device,
        abs_thres,
        rel_thres,
        temp,
        min_depth,
    )
    covisible = (
        (in_img & valid_lu & (signed_err.abs() < tol)).any(dim=0).reshape(height, width)
    )
    return covisible & target_valid_mask.bool().to(device)


def covisibility_depth_assoc_strict(
    target_pts3d_world,
    target_valid_mask,
    input_c2w,
    input_K,
    input_depth_z,
    input_valid,
    height,
    width,
    device,
    abs_thres=0.1,
    rel_thres=0.005,
    temp=0.1,
    min_depth=0.04,
):
    """
    Three-way depth-association split (see module docstring).

    Returns:
        (covisible, non_covisible, ambiguous): three disjoint (H, W) bool masks whose union is the
        novel view's valid ground-truth mask.
    """
    in_img, valid_lu, signed_err, tol = _depth_association(
        target_pts3d_world,
        input_c2w,
        input_K,
        input_depth_z,
        input_valid,
        device,
        abs_thres,
        rel_thres,
        temp,
        min_depth,
    )
    match = in_img & valid_lu & (signed_err.abs() < tol)
    occluded = in_img & valid_lu & (signed_err >= tol)
    target_valid = target_valid_mask.bool().to(device)

    covisible = match.any(dim=0).reshape(height, width) & target_valid
    decided_unseen = ((~in_img) | occluded).all(dim=0).reshape(height, width)
    non_covisible = decided_unseen & target_valid & ~covisible
    ambiguous = target_valid & ~covisible & ~non_covisible
    return covisible, non_covisible, ambiguous


def novel_view_covisibility(
    mode, target_view, input_views, b, height, width, device, depth_assoc_kwargs=None
):
    """
    Covisibility split of one novel view of batch element `b`.

    Args:
        mode: one of COVIS_MODES.
        target_view: collated novel view (needs pts3d, valid_mask).
        input_views: collated input views (need camera_pose, camera_intrinsics; depth modes also
            pts3d_cam and valid_mask).
        depth_assoc_kwargs: abs_thres, rel_thres, temp, min_depth for the depth modes.

    Returns:
        dict with bool (H, W) masks "covis" and "noncovis", plus "ambiguous" for depth_assoc_strict.
    """
    if mode not in COVIS_MODES:
        raise ValueError(f"covis_mode must be one of {COVIS_MODES}, got {mode!r}")
    kw = dict(depth_assoc_kwargs or {})
    pts3d = target_view["pts3d"][b].float()
    valid = target_view["valid_mask"][b].bool()
    in_c2w = torch.stack([v["camera_pose"][b] for v in input_views]).float()
    in_K = torch.stack([v["camera_intrinsics"][b] for v in input_views]).float()

    if mode == "frustum":
        covis = covisibility_frustum(pts3d, valid, in_c2w, in_K, height, width, device)
        return {"covis": covis, "noncovis": ~covis}

    in_z = torch.stack([v["pts3d_cam"][b][..., 2] for v in input_views]).float()
    in_valid = torch.stack([v["valid_mask"][b] for v in input_views]).float()
    if mode == "depth_assoc":
        covis = covisibility_depth_assoc(
            pts3d, valid, in_c2w, in_K, in_z, in_valid, height, width, device, **kw
        )
        return {"covis": covis, "noncovis": ~covis}
    covis, noncovis, ambiguous = covisibility_depth_assoc_strict(
        pts3d, valid, in_c2w, in_K, in_z, in_valid, height, width, device, **kw
    )
    return {"covis": covis, "noncovis": noncovis, "ambiguous": ambiguous}
