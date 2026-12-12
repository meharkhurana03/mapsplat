# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Inference utilities for MapSplat: collect the predicted Gaussians and cameras of a set of input
views, render them at arbitrary cameras, and export them.

Everything is expressed in the frame of the first input camera (OpenCV convention: x right, y down,
z forward), in metres as predicted by the model. Gaussian quaternions are (w, x, y, z).
"""

import itertools
from pathlib import Path

import numpy as np
import torch

from mapanything.utils.gaussian_render import merge_view_gaussians, render_gaussians
from mapanything.utils.geometry import (
    quaternion_to_rotation_matrix,
    recover_pinhole_intrinsics_from_ray_directions,
)
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

SH_C0 = (
    0.28209479177387814  # zeroth-order spherical-harmonics constant, 1 / (2 sqrt(pi))
)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".heic")


def list_image_paths(image_folder, max_views=None):
    "Image paths of a folder sorted by name; at most max_views of them, evenly spaced."
    paths = sorted(
        p for p in Path(image_folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"no images found in {image_folder}")
    if max_views is not None and len(paths) > max_views:
        keep = np.linspace(0, len(paths) - 1, max_views).round().astype(int)
        paths = [paths[i] for i in keep]
    return paths


def gaussians_from_predictions(
    preds,
    views,
    batch_index=0,
    depth_scale=True,
    scale_clamp_max=0.3,
    gaussian_stride=1,
    min_opacity=0.0,
):
    """
    Collect the Gaussians and cameras predicted for one multi-view set.

    Args:
        preds: List (one dict per input view) of MapSplat outputs, raw or from `MapSplat.infer`
            with apply_mask=False.
        views: The input views (dicts with "img" (B, 3, H, W) and "data_norm_type").
        batch_index: Batch element.
        depth_scale: Absolute scale = predicted relative scale * predicted depth along the ray.
            Must be True for the released model.
        scale_clamp_max: Upper clamp of the Gaussian scales in metres (0.3 for the released model).
        gaussian_stride: Keep every n-th per-pixel Gaussian in H and W.
        min_opacity: Drop Gaussians with a lower opacity.

    Returns:
        dict with
            means (N, 3), quats (N, 4) (w, x, y, z), scales (N, 3), opacities (N,), colors (N, 3) in [0, 1],
            camera_poses (V, 4, 4) predicted camera-to-world poses of the input views,
            intrinsics (V, 3, 3) predicted pinhole intrinsics of the input views,
            depth (V, H, W) predicted depth along the ray, height, width.
    """
    device = preds[0]["pts3d"].device
    norm = IMAGE_NORMALIZATION_DICT[views[0]["data_norm_type"][0]]
    views = [
        {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in view.items()
        }
        for view in views
    ]
    b = batch_index
    means, scales, opacities, quats, colors = merge_view_gaussians(
        preds,
        b,
        views=views,
        norm_mean=norm.mean.to(device),
        norm_std=norm.std.to(device),
        ignore_colors=False,
        gaussian_stride=gaussian_stride,
        depth_scale=depth_scale,
        scale_clamp_max=scale_clamp_max,
    )
    if min_opacity > 0:
        keep = opacities >= min_opacity
        means, scales, opacities, quats, colors = (
            means[keep],
            scales[keep],
            opacities[keep],
            quats[keep],
            colors[keep],
        )

    camera_poses, intrinsics = [], []
    for pred in preds:
        pose = torch.eye(4, device=device)
        pose[:3, :3] = quaternion_to_rotation_matrix(pred["cam_quats"][b].float())
        pose[:3, 3] = pred["cam_trans"][b].float()
        camera_poses.append(pose)
        # The ray directions of MapSplat are unreliable at the image border (they are only supervised
        # through the rendered depth), so a least-squares fit over all rays is biased. The rays at the
        # image centre and quarter points give accurate intrinsics.
        intrinsics.append(
            recover_pinhole_intrinsics_from_ray_directions(
                pred["ray_directions"][b].float(), use_geometric_calculation=True
            )
        )
    _, _, height, width = views[0]["img"].shape
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "camera_poses": torch.stack(camera_poses),
        "intrinsics": torch.stack(intrinsics),
        "depth": torch.stack([p["depth_along_ray"][b, ..., 0].float() for p in preds]),
        "height": height,
        "width": width,
    }


def render_views(gaussians, camera_poses, intrinsics, width=None, height=None):
    """
    Render Gaussians at the given cameras.

    Args:
        gaussians: dict as returned by `gaussians_from_predictions`.
        camera_poses: (T, 4, 4) camera-to-world poses (world = first input camera).
        intrinsics: (T, 3, 3) or (3, 3) pinhole intrinsics.
        width, height: Image size (default: the size of the input views).

    Returns:
        rgb (T, H, W, 3) in [0, 1],
        depth (T, H, W): alpha-composited z-depth sum_j z_j a_j T_j (0 where nothing is rendered;
            not divided by alpha),
        alpha (T, H, W) accumulated opacity.
    """
    device = gaussians["means"].device
    width = gaussians["width"] if width is None else width
    height = gaussians["height"] if height is None else height
    camera_poses = camera_poses.to(device).float()
    intrinsics = intrinsics.to(device).float()
    if intrinsics.ndim == 2:
        intrinsics = intrinsics[None].expand(camera_poses.shape[0], 3, 3)
    out, alpha, _ = render_gaussians(
        gaussians["means"],
        gaussians["quats"],
        gaussians["scales"],
        gaussians["opacities"],
        gaussians["colors"],
        torch.linalg.inv(camera_poses),
        intrinsics,
        width,
        height,
        device,
    )
    return out[..., :3].clamp(0, 1), out[..., 3], alpha[..., 0]


def quat_wxyz_to_rotmat(q):
    "(N, 4) unit quaternions (w, x, y, z) -> (N, 3, 3) rotation matrices (numpy)."
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def gaussian_covariances(gaussians):
    "(N, 3, 3) covariances R diag(s^2) R^T of the Gaussians (numpy)."
    R = quat_wxyz_to_rotmat(gaussians["quats"].detach().cpu().float().numpy())
    s2 = gaussians["scales"].detach().cpu().float().numpy() ** 2
    return np.einsum("nij,nj,nkj->nik", R, s2, R)


def save_gaussians_ply(path, gaussians, min_opacity=0.0):
    """
    Write the Gaussians as a standard 3D Gaussian Splatting PLY (positions, degree-0 SH colours,
    logit opacity, log scales, (w, x, y, z) rotations), readable by common 3DGS viewers.

    Returns:
        Number of Gaussians written.
    """
    keep = (gaussians["opacities"] >= min_opacity).cpu().numpy()
    means = gaussians["means"].detach().cpu().float().numpy()[keep]
    scales = gaussians["scales"].detach().cpu().float().numpy()[keep]
    quats = gaussians["quats"].detach().cpu().float().numpy()[keep]
    opacities = (
        gaussians["opacities"]
        .detach()
        .cpu()
        .float()
        .clamp(1e-4, 1 - 1e-4)
        .numpy()[keep]
    )
    colors = gaussians["colors"].detach().cpu().float().numpy()[keep]
    fields = [
        "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
    ]  # fmt: skip
    verts = np.zeros(means.shape[0], dtype=[(f, "<f4") for f in fields])
    verts["x"], verts["y"], verts["z"] = means.T
    verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"] = ((colors - 0.5) / SH_C0).T
    verts["opacity"] = np.log(opacities / (1 - opacities))
    verts["scale_0"], verts["scale_1"], verts["scale_2"] = np.log(
        np.clip(scales, 1e-8, None)
    ).T
    verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"] = quats.T
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(verts)}\n"
    header += "".join(f"property float {f}\n" for f in fields) + "end_header\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(verts.tobytes())
    return len(verts)


def interpolate_camera_path(camera_poses, frames_per_segment=20):
    """
    Camera path through the given poses: spherical interpolation of the rotations, linear
    interpolation of the positions. (V, 4, 4) -> (T, 4, 4).
    """
    from scipy.spatial.transform import Rotation, Slerp

    camera_poses = camera_poses.detach().cpu().double().numpy()
    path = []
    for a, b in itertools.pairwise(camera_poses):
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))
        for t in np.linspace(0, 1, frames_per_segment, endpoint=False):
            pose = np.eye(4)
            pose[:3, :3] = slerp([t]).as_matrix()[0]
            pose[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
            path.append(pose)
    path.append(camera_poses[-1])
    return torch.from_numpy(np.stack(path)).float()


def colorize_depth(depth, vmin=None, vmax=None, cmap="turbo"):
    "(H, W) depth -> (H, W, 3) uint8 colour image. Pixels without depth (0) are black."
    import matplotlib

    d = depth.detach().cpu().float().numpy() if torch.is_tensor(depth) else depth
    valid = d > 0
    if vmin is None:
        vmin = np.percentile(d[valid], 1) if valid.any() else 0.0
    if vmax is None:
        vmax = np.percentile(d[valid], 99) if valid.any() else 1.0
    rgb = matplotlib.colormaps[cmap](
        np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    )[..., :3]
    rgb[~valid] = 0
    return (rgb * 255).astype(np.uint8)
