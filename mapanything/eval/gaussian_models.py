# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Benchmark wrappers that turn a model's predictions for the input views into one Gaussian set,
align it to the ground-truth frame and render it at target cameras.

MapSplatBenchmarkModel (gaussian_method=mapsplat)
    The Gaussians predicted by MapSplat's head: one per input pixel, merged over the input views
    (`merge_view_gaussians`), scales = 1e-3 * softplus(s) * depth_along_ray clamped to [1e-6, 0.3].

PointmapBenchmarkModel (gaussian_method=pointmap)
    Baseline for pointmap models such as MapAnything: one isotropic Gaussian per predicted point
    (all input pixels), sigma = clamp(scale_factor * depth_along_ray, 1e-6, 0.3) with
    scale_factor = 1e-3, opacity 0.9, colour of the pixel.

Alignment (gaussian_alignment_mode). Predictions live in the model's frame (first input camera,
metric scale predicted by the model). The ground truth is expressed in the first input camera's
frame as well, so only scale (or a Sim(3)) has to be estimated:
  * Gaussian methods: render depth at each input view's ground-truth camera; unproject the pixels
    with alpha > 0.5, rendered depth > 0 and valid ground truth; compare with the ground-truth
    points of the same pixels.
  * Pointmap methods: compare the predicted points with the ground-truth points of all valid pixels.
  scale: s = median-based ratio (`compute_scale_from_pointclouds`) applied to means and scales.
  sim3:  Umeyama Sim(3) applied to means, rotations and scales.
Targets are rendered with ground-truth cameras relative to the first input view.
"""

import os
from dataclasses import dataclass

import torch

from mapanything.models import init_model
from mapanything.utils.device import get_amp_dtype, get_autocast_device_type
from mapanything.utils.gaussian_alignment import (
    apply_scale_to_gaussians,
    apply_sim3_to_gaussians,
    compute_scale_from_pointclouds,
    umeyama_sim3,
)
from mapanything.utils.gaussian_render import merge_view_gaussians, render_gaussians
from mapanything.utils.geometry import depthmap_to_camera_frame


@dataclass
class TargetRender:
    """Rendering of one target view: rgb (3, H, W) in [0, 1], z_depth (H, W), alpha (H, W)."""

    rgb: torch.Tensor
    z_depth: torch.Tensor
    alpha: torch.Tensor | None = None


def load_model_for_benchmark(args, device):
    """Build the model of `args.model` and load the `.pth` checkpoint `args.model.pretrained`."""
    ckpt_path = args.model.get("pretrained", None)
    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"model.pretrained must point to a checkpoint, got {ckpt_path!r}"
        )
    model = init_model(
        args.model.model_str, args.model.model_config, torch_hub_force_reload=False
    )
    print(f"Loading checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_res = model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    del ckpt
    print(f"  missing keys   : {load_res.missing_keys}")
    print(f"  unexpected keys: {load_res.unexpected_keys}")
    if args.gaussian_method == "mapsplat" and any(
        "conv3" in key for key in load_res.missing_keys
    ):
        raise ValueError(
            f"{ckpt_path} has no Gaussian branch (dpt_regressor_head.conv3): it is not a MapSplat checkpoint"
        )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _to_view0_frame(points, c2w_0rel):
    """Apply a (4, 4) transform to (N, 3) points."""
    h = torch.cat(
        [points, torch.ones(points.shape[0], 1, device=points.device)], dim=-1
    )
    return (c2w_0rel @ h.T).T[:, :3]


class GaussianBenchmarkModel:
    """Common forward / alignment / rendering logic."""

    is_gaussian_method = True

    def __init__(self, args, device):
        self.model = load_model_for_benchmark(args, device)
        self.device = device
        self.amp_enabled = bool(args.amp)
        self.amp_dtype = (
            get_amp_dtype(device, args.amp_dtype) if args.amp else torch.float32
        )
        self.alignment_mode = args.gaussian_alignment_mode
        self.return_alpha = bool(args.get("save_eval_maps", False))
        if self.alignment_mode not in ("as_is", "scale", "sim3"):
            raise ValueError(
                f"gaussian_alignment_mode must be as_is | scale | sim3, got {self.alignment_mode!r}"
            )

    def forward(self, input_views):
        with torch.autocast(
            get_autocast_device_type(self.device),
            enabled=self.amp_enabled,
            dtype=self.amp_dtype,
        ):
            return self.model(input_views)

    def build_gaussians(self, preds, input_views, b, norm_mean, norm_std):
        """Return (means, quats_wxyz, scales, opacities, colors) of batch element b, model frame."""
        raise NotImplementedError

    @torch.no_grad()
    def render_targets(
        self,
        views,
        num_input,
        height,
        width,
        norm_mean,
        norm_std,
        return_gaussians=False,
    ):
        """
        Predict Gaussians from views[:num_input] and render them at the cameras of views[num_input:].

        Returns:
            List over batch elements of lists of TargetRender (one per target view); with
            return_gaussians, also the list of aligned Gaussian sets.
        """
        input_views = views[:num_input]
        num_targets = len(views) - num_input
        preds = self.forward(input_views)
        all_results, all_gaussians = [], []
        for b in range(views[0]["img"].shape[0]):
            gt_K = torch.stack([v["camera_intrinsics"][b] for v in views]).float()
            gt_c2w = torch.stack([v["camera_pose"][b] for v in views]).float()
            means, quats_wxyz, scales, opacities, colors = self.build_gaussians(
                preds, input_views, b, norm_mean, norm_std
            )
            if self.alignment_mode != "as_is":
                means, quats_wxyz, scales = self.align(
                    means,
                    quats_wxyz,
                    scales,
                    opacities,
                    preds,
                    views,
                    b,
                    gt_c2w,
                    gt_K,
                    num_input,
                    height,
                    width,
                )
            gt_c2w_0 = gt_c2w[0].to(self.device)
            viewmats = torch.stack(
                [
                    torch.linalg.inv(gt_c2w[num_input + t].to(self.device)) @ gt_c2w_0
                    for t in range(num_targets)
                ]
            )
            Ks = gt_K[num_input:].to(self.device)
            render_colors, render_alphas, _ = render_gaussians(
                means,
                quats_wxyz,
                scales,
                opacities,
                colors,
                viewmats,
                Ks,
                width,
                height,
                self.device,
            )
            all_results.append(
                [
                    TargetRender(
                        rgb=render_colors[t, :, :, :3]
                        .clamp(0, 1)
                        .permute(2, 0, 1)
                        .float(),
                        z_depth=render_colors[t, :, :, 3].float(),
                        alpha=render_alphas[t, :, :, 0].float()
                        if self.return_alpha
                        else None,
                    )
                    for t in range(num_targets)
                ]
            )
            if return_gaussians:
                all_gaussians.append(
                    {
                        "means": means,
                        "quats_wxyz": quats_wxyz,
                        "scales": scales,
                        "opacities": opacities,
                        "colors": colors,
                    }
                )
        return (all_results, all_gaussians) if return_gaussians else all_results

    def _alignment_points(
        self,
        means,
        quats_wxyz,
        scales,
        opacities,
        preds,
        views,
        b,
        gt_c2w,
        gt_K,
        num_input,
        height,
        width,
    ):
        """Corresponding predicted / ground-truth points in the first input camera's frame."""
        device = self.device
        gt_ref_inv = torch.linalg.inv(gt_c2w[0]).float().to(device)
        if self.is_gaussian_method:
            gt_f2w = gt_c2w[0].float().to(device)
            white = torch.ones(means.shape[0], 3, device=device, dtype=torch.float32)
            pred_pts, gt_pts = [], []
            for k in range(num_input):
                gt_c2w_k = gt_c2w[k].float().to(device)
                K_k = gt_K[k].float().to(device)
                render_out, render_alphas, _ = render_gaussians(
                    means,
                    quats_wxyz,
                    scales,
                    opacities,
                    white,
                    torch.linalg.inv(gt_c2w_k) @ gt_f2w,
                    K_k,
                    width,
                    height,
                    device,
                )
                rendered_z = render_out[0, :, :, 3].float()
                alpha = render_alphas[0, :, :, 0].float()
                gt_pts3d_cam = views[k]["pts3d_cam"][b].float()
                valid_gt = views[k]["valid_mask"][b].bool()
                rendered_pts3d_cam, _ = depthmap_to_camera_frame(rendered_z, K_k)
                keep = (valid_gt & (alpha > 0.5) & (rendered_z > 0)).reshape(-1)
                if keep.sum() < 10:
                    print(
                        f"    alignment: input view {k} has too few pixels ({int(keep.sum())}), skipped"
                    )
                    continue
                gt_c2w_0rel = (gt_ref_inv @ gt_c2w_k).float()
                pred_pts.append(
                    _to_view0_frame(
                        rendered_pts3d_cam.reshape(-1, 3)[keep], gt_c2w_0rel
                    )
                )
                gt_pts.append(
                    _to_view0_frame(gt_pts3d_cam.reshape(-1, 3)[keep], gt_c2w_0rel)
                )
            if not pred_pts:
                return None, None
            return torch.cat(pred_pts), torch.cat(gt_pts)

        pred_pts = torch.stack(
            [preds[k]["pts3d"][b].float() for k in range(num_input)]
        ).reshape(-1, 3)
        gt_pts, valid = [], []
        for k in range(num_input):
            gt_c2w_0rel = (gt_ref_inv @ gt_c2w[k].to(device)).float()
            gt_pts.append(
                _to_view0_frame(
                    views[k]["pts3d_cam"][b].float().reshape(-1, 3), gt_c2w_0rel
                )
            )
            valid.append(views[k]["valid_mask"][b].reshape(-1).bool())
        valid = torch.cat(valid)
        return pred_pts[valid], torch.cat(gt_pts)[valid]

    def align(
        self,
        means,
        quats_wxyz,
        scales,
        opacities,
        preds,
        views,
        b,
        gt_c2w,
        gt_K,
        num_input,
        height,
        width,
    ):
        pred_pts, gt_pts = self._alignment_points(
            means,
            quats_wxyz,
            scales,
            opacities,
            preds,
            views,
            b,
            gt_c2w,
            gt_K,
            num_input,
            height,
            width,
        )
        if pred_pts is None:
            print(
                "    alignment: no valid pixels in any input view, Gaussians left unaligned"
            )
            return means, quats_wxyz, scales
        if self.alignment_mode == "scale":
            s = compute_scale_from_pointclouds(
                pred_pts.cpu().to(self.device), gt_pts.cpu().to(self.device)
            )
            means, scales = apply_scale_to_gaussians(means, scales, s)
            return means, quats_wxyz, scales
        # sim3
        s, R, t = umeyama_sim3(pred_pts.cpu().numpy().T, gt_pts.cpu().numpy().T)
        R = torch.from_numpy(R).float().to(self.device)
        t = torch.from_numpy(t).float().to(self.device).view(3)
        return apply_sim3_to_gaussians(means, quats_wxyz, scales, s, R, t)


class MapSplatBenchmarkModel(GaussianBenchmarkModel):
    """Gaussians from MapSplat's Gaussian head (see module docstring)."""

    def __init__(self, args, device):
        super().__init__(args, device)
        self.depth_scale = bool(args.depth_scale)
        self.scale_clamp_max = float(args.gaussian_scale_clamp_max)

    def build_gaussians(self, preds, input_views, b, norm_mean, norm_std):
        means, scales, opacities, quats, colors = merge_view_gaussians(
            preds,
            b,
            views=input_views,
            norm_mean=norm_mean,
            norm_std=norm_std,
            ignore_colors=False,
            depth_scale=self.depth_scale,
            scale_clamp_max=self.scale_clamp_max,
        )
        return means, quats, scales, opacities, colors


class PointmapBenchmarkModel(GaussianBenchmarkModel):
    """Isotropic Gaussians on the predicted points of a pointmap model (see module docstring)."""

    is_gaussian_method = False

    def __init__(self, args, device):
        super().__init__(args, device)
        self.scale_factor = float(args.pointmap_scale_factor)
        self.opacity = float(args.pointmap_opacity)

    def build_gaussians(self, preds, input_views, b, norm_mean, norm_std):
        means, scales, opacities, quats, colors = [], [], [], [], []
        for k, pred in enumerate(preds):
            means_k = pred["pts3d"][b].reshape(-1, 3).float()
            n = means_k.shape[0]
            d = pred["depth_along_ray"][b].reshape(-1, 1)
            scales.append(
                (d * self.scale_factor).clamp(min=1e-6, max=0.3).expand(-1, 3).float()
            )
            means.append(means_k)
            opacities.append(
                torch.full((n,), self.opacity, device=self.device, dtype=torch.float32)
            )
            q = torch.zeros(n, 4, device=self.device, dtype=torch.float32)
            q[:, 0] = 1.0  # identity rotation, (w, x, y, z)
            quats.append(q)
            img = (
                input_views[k]["img"][b] * norm_std.view(3, 1, 1)
                + norm_mean.view(3, 1, 1)
            ).clamp(0, 1)
            colors.append(img.permute(1, 2, 0).reshape(-1, 3).float())
        return (
            torch.cat(means),
            torch.cat(quats),
            torch.cat(scales),
            torch.cat(opacities),
            torch.cat(colors),
        )


def build_benchmark_model(args, device):
    method = args.gaussian_method
    if method == "mapsplat":
        return MapSplatBenchmarkModel(args, device)
    if method == "pointmap":
        return PointmapBenchmarkModel(args, device)
    raise ValueError(
        f"gaussian_method must be 'mapsplat' or 'pointmap', got {method!r}"
    )
