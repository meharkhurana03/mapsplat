# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Alignment of predicted Gaussians to a reference frame (used by MapSplat training and evaluation).

Quaternion convention: the Gaussian quaternions are (w, x, y, z), as consumed by gsplat. The rotation
utilities in `mapanything.utils.geometry` use (x, y, z, w); `apply_sim3_to_gaussians` converts.
"""

import numpy as np
import torch

from mapanything.utils.geometry import (
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)


def umeyama_sim3(X: np.ndarray, Y: np.ndarray):
    """
    Estimate the similarity transform (c, R, t) such that c * R @ X + t ~ Y (Umeyama, 1991).

    Args:
        X: (3, N) source points.
        Y: (3, N) target points.

    Returns:
        c (float), R (3, 3) ndarray, t (3, 1) ndarray
    """
    mu_x = X.mean(axis=1, keepdims=True)
    mu_y = Y.mean(axis=1, keepdims=True)
    var_x = np.square(X - mu_x).sum(axis=0).mean()
    cov_xy = ((Y - mu_y) @ (X - mu_x).T) / X.shape[1]
    U, D, VH = np.linalg.svd(cov_xy)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(VH) < 0:
        S[-1, -1] = -1
    c = float(np.trace(np.diag(D) @ S) / (var_x + 1e-8))
    R = U @ S @ VH
    t = mu_y - c * R @ mu_x
    return c, R, t


def compute_scale_from_pointclouds(
    pred_pts: torch.Tensor, gt_pts: torch.Tensor, eps: float = 1e-8
) -> float:
    """
    Scalar s such that s * pred_pts ~ gt_pts: the ratio of the median distances of the points of
    each cloud from the (per-coordinate) median of that cloud.

    Args:
        pred_pts: (N, 3) predicted points.
        gt_pts: (N, 3) corresponding ground-truth points.
    """
    pred_c = pred_pts.median(dim=0).values
    gt_c = gt_pts.median(dim=0).values
    pred_dists = ((pred_pts - pred_c) ** 2).sum(dim=-1).sqrt()
    gt_dists = ((gt_pts - gt_c) ** 2).sum(dim=-1).sqrt()
    return float((gt_dists.median() / (pred_dists.median() + eps)).item())


def apply_scale_to_gaussians(means: torch.Tensor, scales: torch.Tensor, s: float):
    "Scale Gaussian means (N, 3) and scales (N, 3) by s. Rotations are unchanged."
    return means * s, scales * s


def apply_sim3_to_gaussians(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    s: float,
    R: torch.Tensor,
    t: torch.Tensor,
):
    """
    Apply the similarity transform x -> s * R @ x + t to Gaussians.

    Args:
        means: (N, 3)
        quats: (N, 4) rotations, (w, x, y, z)
        scales: (N, 3)
        s: scale
        R: (3, 3) rotation
        t: (3,) translation

    Returns:
        means (N, 3), quats (N, 4) (w, x, y, z), scales (N, 3)
    """
    t = t.view(3)
    new_means = s * (R @ means.T).T + t
    # Compose rotations: R_new[i] = R @ R_gaussian[i]
    R_gaussian = quaternion_to_rotation_matrix(quats[..., [1, 2, 3, 0]])
    R_new = R.unsqueeze(0).expand(R_gaussian.shape[0], -1, -1) @ R_gaussian
    new_quats = rotation_matrix_to_quaternion(R_new)[..., [3, 0, 1, 2]]
    return new_means, new_quats, scales * s
