# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Depth metrics of rendered views and their aggregation (paper Table 1 protocol).

Per rendered view:
  * The rendered expected z-depth is converted to depth along the ray ("ray_depth", default) and
    compared with the ground-truth depth along the ray.
  * Validity is completion-aware: every pixel with ground-truth depth counts (valid = gt > 0),
    including pixels the method left empty (rendered depth 0). An empty pixel has relative error
    |0 - gt| / gt = 1 and is an outlier for the inlier ratio. Restricting to rendered pixels would
    reward a method for not covering disoccluded geometry.
  * abs_rel = mean |pred - gt| / gt and inlier_103 = fraction with max(pred/gt, gt/pred) < 1.03,
    over the valid pixels (NaN when fewer than 100 valid pixels).
  * For each covisibility bucket (covis / noncovis [/ ambiguous]) the same metrics are computed over
    valid pixels of the bucket, plus coverage = fraction of the bucket's ground-truth pixels with
    rendered depth > 0, and the bucket's share of the valid pixels.

Aggregation: per-view values -> mean per scene (NaN-ignoring) -> mean over scenes per dataset ->
mean over datasets ("Average").
"""

from collections import defaultdict

import numpy as np
import torch

from mapanything.utils.geometry import convert_z_depth_to_depth_along_ray
from mapanything.utils.metrics import m_rel_ae, thresh_inliers

MIN_VALID_PIXELS = 100


def convert_ray_depth_to_z_depth(depth_along_ray, intrinsics, height, width):
    """(H, W) depth along the ray -> (H, W) z-depth for pinhole intrinsics (3, 3)."""
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    v, u = torch.meshgrid(
        torch.arange(height, device=intrinsics.device, dtype=torch.float32),
        torch.arange(width, device=intrinsics.device, dtype=torch.float32),
        indexing="ij",
    )
    rays = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], dim=-1)
    return depth_along_ray / rays.norm(dim=-1).clamp_min(1e-8)


def depth_pair(pred_z, gt_depth_along_ray, intrinsics, depth_metric_type="ray_depth"):
    """Return (pred, gt) (H, W) float depth maps in the representation used by the metrics."""
    height, width = gt_depth_along_ray.shape
    if depth_metric_type == "z_depth":
        gt = convert_ray_depth_to_z_depth(
            gt_depth_along_ray, intrinsics, height, width
        ).float()
        pred = pred_z.float()
    elif depth_metric_type == "ray_depth":
        gt = gt_depth_along_ray.float()
        pred = convert_z_depth_to_depth_along_ray(pred_z, intrinsics).float()
    else:
        raise ValueError(
            f"depth_metric_type must be 'ray_depth' or 'z_depth', got {depth_metric_type!r}"
        )
    return pred, gt


def _abs_rel_and_inliers(pred, gt, mask):
    if mask.sum().item() < MIN_VALID_PIXELS:
        return float("nan"), float("nan")
    p = pred.unsqueeze(-1).cpu().numpy()
    g = gt.unsqueeze(-1).cpu().numpy()
    m = mask.cpu().numpy()
    return float(m_rel_ae(gt=g, pred=p, mask=m)), float(
        thresh_inliers(gt=g, pred=p, mask=m, thresh=1.03)
    )


def evaluate_view(pred, gt, buckets=None):
    """
    Depth metrics of one view.

    Args:
        pred, gt: (H, W) depth maps (see `depth_pair`).
        buckets: optional dict name -> (H, W) bool mask (e.g. {"covis": ..., "noncovis": ...}).

    Returns:
        dict with abs_rel, inlier_103 and, per bucket, {name}_abs_rel, {name}_inlier_103,
        {name}_coverage and {name}_fraction.
    """
    gt_pos = gt > 0
    rendered = pred > 0
    valid = gt_pos
    out = {"n_valid": int(valid.sum().item())}
    out["abs_rel"], out["inlier_103"] = _abs_rel_and_inliers(pred, gt, valid)
    n_gt = gt_pos.sum().item()
    for name, mask in (buckets or {}).items():
        mask = mask.to(valid.device)
        bucket_gt = gt_pos & mask
        n_bucket = bucket_gt.sum().item()
        out[f"{name}_coverage"] = (
            float((bucket_gt & rendered).sum().item()) / n_bucket
            if n_bucket > 0
            else float("nan")
        )
        out[f"{name}_fraction"] = n_bucket / n_gt if n_gt > 0 else float("nan")
        out[f"{name}_abs_rel"], out[f"{name}_inlier_103"] = _abs_rel_and_inliers(
            pred, gt, valid & mask
        )
    return out


class DepthMetricAccumulator:
    """
    Collects per-view metrics per scene and aggregates them (see module docstring).

    Keys follow the benchmark's JSON outputs: novel_z_depth_abs_rel, novel_covis_z_depth_inlier_103,
    novel_noncovis_coverage, input_z_depth_abs_rel, z_depth_abs_rel (novel + input), ...
    """

    def __init__(self):
        self.per_scene = defaultdict(lambda: defaultdict(list))

    def add(self, scene, novel_view_metrics, input_view_metrics, bucket_names=()):
        """
        Add the metrics of the novel and input views of one multi-view set of `scene`.

        The bucket metrics of a set are added only if at least one of its novel views has a finite
        covisible abs_rel (the rule of the paper's evaluation).
        """
        r = self.per_scene[str(scene)]
        # Views with fewer than MIN_VALID_PIXELS ground-truth pixels are left out of the overall
        # metrics (bucket metrics keep them as NaN), as in the paper's evaluation.
        novel_ok = [m for m in novel_view_metrics if m["n_valid"] >= MIN_VALID_PIXELS]
        input_ok = [m for m in input_view_metrics if m["n_valid"] >= MIN_VALID_PIXELS]
        novel_abs = [m["abs_rel"] for m in novel_ok]
        novel_in = [m["inlier_103"] for m in novel_ok]
        input_abs = [m["abs_rel"] for m in input_ok]
        input_in = [m["inlier_103"] for m in input_ok]
        if novel_abs:
            r["novel_z_depth_abs_rel"].extend(novel_abs)
            r["novel_z_depth_inlier_103"].extend(novel_in)
        if bucket_names and any(
            not np.isnan(m.get("covis_abs_rel", np.nan)) for m in novel_view_metrics
        ):
            for name in bucket_names:
                r[f"novel_{name}_z_depth_abs_rel"].extend(
                    m[f"{name}_abs_rel"] for m in novel_view_metrics
                )
                r[f"novel_{name}_z_depth_inlier_103"].extend(
                    m[f"{name}_inlier_103"] for m in novel_view_metrics
                )
                r[f"novel_{name}_coverage"].extend(
                    m[f"{name}_coverage"] for m in novel_view_metrics
                )
                r[f"novel_{name}_fraction"].extend(
                    m[f"{name}_fraction"] for m in novel_view_metrics
                )
        if input_abs:
            r["input_z_depth_abs_rel"].extend(input_abs)
            r["input_z_depth_inlier_103"].extend(input_in)
        if novel_abs or input_abs:
            r["z_depth_abs_rel"].extend(novel_abs + input_abs)
            r["z_depth_inlier_103"].extend(novel_in + input_in)

    def merge(self, other_per_scene_dicts):
        """Merge per-scene lists gathered from other processes."""
        for shard in other_per_scene_dicts:
            for scene, metrics in shard.items():
                for k, v in metrics.items():
                    self.per_scene[scene][k].extend(v)

    def state(self):
        return {scene: dict(m) for scene, m in self.per_scene.items()}

    def per_scene_means(self):
        with np.errstate(all="ignore"):
            return {
                scene: {k: float(np.nanmean(v)) for k, v in m.items()}
                for scene, m in self.per_scene.items()
            }

    def dataset_means(self):
        across = defaultdict(list)
        for means in self.per_scene_means().values():
            for k, v in means.items():
                across[k].append(v)
        with np.errstate(all="ignore"):
            return {k: float(np.nanmean(v)) for k, v in across.items()}


def average_over_datasets(per_dataset):
    """Mean of each metric over datasets (NaN-ignoring), as the "Average" column of Table 1."""
    keys = set()
    for v in per_dataset.values():
        keys.update(v.keys())
    with np.errstate(all="ignore"):
        return {
            k: float(np.nanmean([d[k] for d in per_dataset.values() if k in d]))
            if any(k in d for d in per_dataset.values())
            else float("nan")
            for k in keys
        }
