# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Novel-view sampling for the input / novel view split used at evaluation.

Input views are chosen by a covisibility random walk and encoded by the model. Novel views
are held out of the encoder and used only as rendering targets, so they must overlap the
input views enough to be renderable from them. This module selects those novel views and
enforces a hard contract: a scene that cannot supply enough distinct qualifying candidates
raises `NovelViewShortfallError` (the dataset then retries on another scene) instead of
padding with duplicates or with views below the threshold.

Covisibility direction. `cov[a, b]` is the fraction of view a's pixels that view b also sees.
The score of a candidate novel view c against the input set I is

    candidate_to_input:  max_i cov[c, i]                      / cov[c, c]
    symmetric:           max_i (cov[c, i] + cov[i, c]) / 2    / cov[c, c]

`candidate_to_input` measures what the definition asks for (how much of the candidate the
inputs cover). `symmetric` averages in the opposite direction and can admit poorly covered
candidates on asymmetric pairs (e.g. TAv2 DesertGasStation frames 225/178: cov[225,178]=0.195
but cov[178,225]=0.867). The paper's ScanNet++V2 and TartanAirV2 splits were sampled with
`symmetric`, ETH3D with `candidate_to_input`; both are kept so the published splits can be
reproduced exactly.
"""

import numpy as np

NOVEL_COVISIBILITY_DIRECTIONS = ("candidate_to_input", "symmetric")


class NovelViewShortfallError(RuntimeError):
    """Raised when a scene cannot supply enough qualifying distinct novel views.

    BaseDataset.__getitem__ catches this and retries on a replacement scene.
    """


def normalized_covisibility_to_input_views(
    scene_pairwise_covisibility,
    input_view_indices,
    candidate_view_indices,
    direction="candidate_to_input",
):
    """
    Score candidate views by how well the input views cover them.

    The stored covisibility divides by the full image, so a view with sparse valid depth
    scores low even against a duplicate viewpoint. Dividing by the candidate's own
    self-covisibility rescales the score to "fraction of this view's valid content that the
    input views cover", the scale `covisibility_thres` is calibrated on in the random walk.

    Args:
        scene_pairwise_covisibility (np.ndarray): N x N covisibility matrix (may be a memmap).
        input_view_indices (np.ndarray): indices of the encoded input views.
        candidate_view_indices (np.ndarray): indices to score.
        direction (str): "candidate_to_input" or "symmetric" (see module docstring).

    Returns:
        np.ndarray: (len(candidate_view_indices),) normalized max-over-input score.
    """
    if direction not in NOVEL_COVISIBILITY_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {NOVEL_COVISIBILITY_DIRECTIONS}, got {direction!r}"
        )
    if candidate_view_indices.size == 0 or input_view_indices.size == 0:
        return np.zeros(0, dtype=np.float64)

    # (num_input, N): fraction of each view's content that each input view also sees.
    scores = np.asarray(
        scene_pairwise_covisibility[:, input_view_indices], dtype=np.float64
    ).T
    if direction == "symmetric":
        input_to_all = np.asarray(
            scene_pairwise_covisibility[input_view_indices, :], dtype=np.float64
        )
        scores = (input_to_all + scores) / 2.0

    candidate_self_covisibility = np.asarray(
        scene_pairwise_covisibility[candidate_view_indices, candidate_view_indices],
        dtype=np.float64,
    )
    candidate_scores = scores[:, candidate_view_indices]
    return candidate_scores.max(axis=0) / (candidate_self_covisibility + 1e-8)


def sample_novel_views_by_covisibility(
    rng,
    scene_pairwise_covisibility,
    input_view_indices,
    num_novel_views,
    min_covisibility,
    direction="candidate_to_input",
):
    """
    Select novel views that are covisible with at least one input view.

    Candidates are all views of the scene except the input views, so novel views are distinct
    from each other and disjoint from the input set. Selection among qualifying candidates is
    uniform: the threshold defines how hard the targets are, and weighting by covisibility on
    top of it would bias the targets toward the easiest views within that band.

    Args:
        rng (np.random.Generator): random generator for deterministic selection.
        scene_pairwise_covisibility (np.ndarray): N x N covisibility matrix.
        input_view_indices (np.ndarray): indices of the encoded input views.
        num_novel_views (int): exact number of novel views to return.
        min_covisibility (float): minimum normalized max-over-input covisibility.
        direction (str): "candidate_to_input" or "symmetric" (see module docstring).

    Returns:
        np.ndarray: (num_novel_views,) novel view indices.

    Raises:
        NovelViewShortfallError: if fewer than num_novel_views candidates qualify.
    """
    if num_novel_views <= 0:
        return np.zeros(0, dtype=int)

    num_views_in_scene = int(scene_pairwise_covisibility.shape[0])
    input_view_indices = np.unique(np.asarray(input_view_indices, dtype=np.int64))
    candidate_view_indices = np.setdiff1d(
        np.arange(num_views_in_scene, dtype=np.int64), input_view_indices
    )

    if candidate_view_indices.size < num_novel_views:
        raise NovelViewShortfallError(
            f"scene has {candidate_view_indices.size} non-input views, need {num_novel_views} novel views"
        )

    scores = normalized_covisibility_to_input_views(
        scene_pairwise_covisibility,
        input_view_indices,
        candidate_view_indices,
        direction=direction,
    )

    qualifying_view_indices = candidate_view_indices[scores >= min_covisibility]
    if qualifying_view_indices.size < num_novel_views:
        raise NovelViewShortfallError(
            f"only {qualifying_view_indices.size} of {candidate_view_indices.size} candidates "
            f"reach covisibility {min_covisibility}, need {num_novel_views}"
        )

    selected = rng.choice(
        qualifying_view_indices.size, size=num_novel_views, replace=False
    )
    return qualifying_view_indices[selected].astype(int)
