# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Unit tests of the evaluation definitions on hand-built cases (CPU, no data or checkpoints needed).
"""

import math

import numpy as np
import torch

from mapanything.eval.covisibility import (
    covisibility_depth_assoc,
    covisibility_depth_assoc_strict,
    covisibility_frustum,
)
from mapanything.eval.depth_metrics import DepthMetricAccumulator, evaluate_view

DEV = torch.device("cpu")


def _one_input_view():
    """Input camera at the origin looking along +z (8 x 8 image, f = 4); ground truth: plane z = 2,
    left half of the image without valid depth."""
    c2w = torch.eye(4)[None]
    K = torch.tensor([[[4.0, 0, 4.0], [0, 4.0, 4.0], [0, 0, 1]]])
    depth = torch.full((1, 8, 8), 2.0)
    valid = torch.ones(1, 8, 8)
    valid[:, :, :4] = 0
    return c2w, K, depth, valid


# Five novel-view points (a 1 x 5 "image"):
#   A (0.5, 0, 2)  on the observed plane               -> covisible
#   B (0.5, 0, 4)  behind the observed plane            -> occluded
#   C (0, 0, -1)   behind the input camera              -> outside every input frustum
#   D (-0.5, 0, 2) where the input view has no GT depth -> undecidable
#   E (0.5, 0, 1)  in front of the observed surface     -> inconsistent ground truth
POINTS = torch.tensor(
    [[[0.5, 0, 2], [0.5, 0, 4], [0, 0, -1], [-0.5, 0, 2], [0.5, 0, 1]]]
)
VALID = torch.ones(1, 5, dtype=torch.bool)


def test_frustum_ignores_occlusion():
    c2w, K, _, _ = _one_input_view()
    # Pad the five points to an 8 x 8 novel "image" (the frustum test bounds by the novel image size).
    pts = torch.cat([POINTS[0], POINTS[0, :1].expand(59, 3)]).reshape(8, 8, 3)
    m = covisibility_frustum(
        pts, torch.ones(8, 8, dtype=torch.bool), c2w, K, 8, 8, DEV
    ).reshape(-1)[:5]
    # occluded B and depth-less D count as covisible; only C (behind the camera) does not
    assert m.tolist() == [True, True, False, True, True]


def test_depth_assoc_and_strict_split():
    c2w, K, depth, valid = _one_input_view()
    da = covisibility_depth_assoc(POINTS, VALID, c2w, K, depth, valid, 1, 5, DEV)
    assert da[0].tolist() == [True, False, False, False, False]
    c, n, a = covisibility_depth_assoc_strict(
        POINTS, VALID, c2w, K, depth, valid, 1, 5, DEV
    )
    assert c[0].tolist() == [True, False, False, False, False]
    assert n[0].tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]  # occluded, behind the camera
    assert a[0].tolist() == [
        False,
        False,
        False,
        True,
        True,
    ]  # no input depth, inconsistent depth
    # covisible set identical to depth_assoc; buckets partition the valid pixels
    assert (
        torch.equal(c, da)
        and torch.equal(c | n | a, VALID)
        and not (c & n).any()
        and not (n & a).any()
    )


def test_depth_assoc_tolerance():
    """|z - d| < 0.1 + 0.005 z - log(0.5) * 0.1 ~= 0.179 at z = 2."""
    c2w, K, depth, valid = _one_input_view()
    tol = 0.1 + 0.005 * 2.0 - math.log(0.5) * 0.1
    pts = torch.tensor([[[0.5, 0, 2.0 + 0.9 * tol], [0.5, 0, 2.0 + 1.1 * tol]]])
    m = covisibility_depth_assoc(
        pts, torch.ones(1, 2, dtype=torch.bool), c2w, K, depth, valid, 1, 2, DEV
    )
    assert m[0].tolist() == [True, False]


def test_metrics_are_completion_aware():
    """Pixels with ground truth but no rendered depth count as relative error 1 and as outliers."""
    gt = torch.full((20, 20), 2.0)
    pred = gt.clone()
    pred[:, :10] = 0.0  # half the image not rendered
    covis = torch.zeros(20, 20, dtype=torch.bool)
    covis[:, 10:] = True
    m = evaluate_view(pred, gt, {"covis": covis, "noncovis": ~covis})
    assert np.isclose(m["abs_rel"], 0.5) and np.isclose(m["inlier_103"], 0.5)
    assert np.isclose(m["covis_abs_rel"], 0.0) and np.isclose(m["covis_coverage"], 1.0)
    assert np.isclose(m["noncovis_abs_rel"], 1.0) and np.isclose(
        m["noncovis_inlier_103"], 0.0
    )
    assert np.isclose(m["noncovis_coverage"], 0.0) and np.isclose(
        m["noncovis_fraction"], 0.5
    )


def test_aggregation_scene_then_dataset_mean():
    acc = DepthMetricAccumulator()
    mk = lambda a: {"abs_rel": a, "inlier_103": 1 - a, "n_valid": 1000}
    acc.add("s1", [mk(0.1), mk(0.3)], [mk(0.0)])
    acc.add("s1", [mk(0.2)], [])
    acc.add("s2", [mk(0.6)], [])
    means = acc.dataset_means()
    assert np.isclose(
        means["novel_z_depth_abs_rel"], (0.2 + 0.6) / 2
    )  # per-scene mean, then mean over scenes
    assert np.isclose(means["input_z_depth_abs_rel"], 0.0)
