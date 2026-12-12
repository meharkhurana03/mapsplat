# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Unit tests of the view samplers with held-out novel views (CPU, synthetic covisibility).
"""

import numpy as np
import pytest

from mapanything.datasets.base.base_dataset import BaseDataset
from mapanything.datasets.base.novel_view_sampling import (
    normalized_covisibility_to_input_views,
    NovelViewShortfallError,
    sample_novel_views_by_covisibility,
)


def chain_covisibility(num_views, falloff=0.1):
    "Views on a line: covisibility decays linearly with the distance between view indices."
    idx = np.arange(num_views)
    return np.clip(1.0 - falloff * np.abs(idx[:, None] - idx[None, :]), 0.0, 1.0)


def sampler(seed=0, **attributes):
    "A BaseDataset with only the state that the view samplers read."
    dataset = object.__new__(BaseDataset)
    dataset._rng = np.random.default_rng(seed)
    dataset.covisibility_thres = 0.85  # neighbours in a chain: adjacent views only
    dataset.view_sampling_mode = "randomwalk"
    dataset.sample_reference_and_neighbors = False
    dataset.num_input_views = None
    dataset.novel_covisibility_thres = None
    dataset.novel_covisibility_direction = "candidate_to_input"
    for name, value in attributes.items():
        setattr(dataset, name, value)
    return dataset


def test_covisibility_direction():
    "symmetric averages both directions; candidate_to_input uses cov[candidate, input] only."
    cov = np.array(
        [
            [1.0, 0.867, 0.1],
            [0.195, 1.0, 0.1],
            [0.1, 0.1, 1.0],
        ]
    )
    inputs = np.array([0])
    candidates = np.array([1, 2])
    c2i = normalized_covisibility_to_input_views(
        cov, inputs, candidates, direction="candidate_to_input"
    )
    sym = normalized_covisibility_to_input_views(
        cov, inputs, candidates, direction="symmetric"
    )
    np.testing.assert_allclose(c2i, [0.195, 0.1], atol=1e-6)
    np.testing.assert_allclose(sym, [(0.195 + 0.867) / 2, 0.1], atol=1e-6)
    with pytest.raises(ValueError):
        normalized_covisibility_to_input_views(cov, inputs, candidates, direction="x")


def test_score_is_normalized_by_the_self_covisibility_of_the_candidate():
    "A candidate with sparse valid depth has a low diagonal; its score is relative to that."
    cov = np.array([[1.0, 0.2], [0.2, 0.25]])
    score = normalized_covisibility_to_input_views(cov, np.array([0]), np.array([1]))
    np.testing.assert_allclose(score, [0.8], atol=1e-6)


def test_novel_views_are_distinct_disjoint_and_above_the_threshold():
    cov = chain_covisibility(12)
    inputs = np.array([4, 5, 6])
    for seed in range(20):
        novel = sample_novel_views_by_covisibility(
            np.random.default_rng(seed),
            cov,
            inputs,
            num_novel_views=3,
            min_covisibility=0.75,
        )
        assert len(set(novel.tolist())) == 3
        assert not set(novel.tolist()) & set(inputs.tolist())
        # Covisibility >= 0.75 with the nearest input view means at most 2 indices away
        assert all(min(abs(n - i) for i in inputs) <= 2 for n in novel)


def test_shortfall_raises_instead_of_padding():
    cov = chain_covisibility(12)
    inputs = np.array([4, 5, 6])
    with pytest.raises(NovelViewShortfallError):
        # Only views 3 and 7 reach 0.85
        sample_novel_views_by_covisibility(
            np.random.default_rng(0),
            cov,
            inputs,
            num_novel_views=3,
            min_covisibility=0.85,
        )
    with pytest.raises(NovelViewShortfallError):
        # Fewer non-input views than requested
        sample_novel_views_by_covisibility(
            np.random.default_rng(0), chain_covisibility(4), inputs[:3] - 4, 3, 0.0
        )


def test_evaluation_sampler_returns_input_views_then_novel_views():
    cov = chain_covisibility(16)
    dataset = sampler(
        view_sampling_mode="covisibility",
        num_input_views=4,
        novel_covisibility_thres=0.55,
    )
    for _ in range(10):
        views = dataset._sample_view_indices(8, 16, cov)
        inputs, novel = views[:4], views[4:]
        assert len(set(views.tolist())) == 8
        # Input views form a connected walk at the threshold 0.85 (adjacent indices)
        assert sorted(inputs.tolist()) == list(range(min(inputs), min(inputs) + 4))
        # Covisibility >= 0.55 with the nearest input view means at most 4 indices away
        assert all(min(abs(n - i) for i in inputs) <= 4 for n in novel)


def test_evaluation_sampler_rejects_scenes_that_are_too_small():
    dataset = sampler(
        view_sampling_mode="covisibility",
        num_input_views=4,
        novel_covisibility_thres=0.55,
    )
    with pytest.raises(NovelViewShortfallError):
        dataset._sample_view_indices(8, 6, chain_covisibility(6))


def test_training_sampler_pairs_each_input_view_with_a_neighbour():
    cov = chain_covisibility(16)
    dataset = sampler(sample_reference_and_neighbors=True)
    for _ in range(10):
        views = dataset._sample_view_indices(8, 16, cov)
        inputs, novel = views[:4], views[4:]
        assert len(views) == 8
        # Each novel view is a one-hop neighbour (covisibility > 0.85) of the input view at the same position
        assert all(abs(int(n) - int(i)) == 1 for i, n in zip(inputs, novel))


def test_default_sampler_is_the_mapanything_random_walk():
    "Without the MapSplat options, _sample_view_indices is a plain random walk."
    cov = chain_covisibility(16)
    views = sampler(seed=3)._sample_view_indices(6, 16, cov)
    walk = sampler(seed=3)._random_walk_sampling(cov, 6)
    np.testing.assert_array_equal(views, walk)
