# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Non-divergence of the dataset samplers and loaders.

References: `ref_ds_{train,snpp,tav2,eth3d}.pt` from `tests/reference/dump_reference_datasets.py`:
  train           - training sampler of the released checkpoint: original 881-scene ScanNet++V2 train
                    list, input random walk + one-hop neighbours at covisibility 0.8, crop
                    augmentation, seed 42.
  snpp/tav2/eth3d - evaluation samplers of paper Table 1.

The datasets are built from the Hydra configs of this repository, so the test also checks that the
configs reproduce the protocol of the paper. Every selected view, image, depth map, pose and
intrinsics matrix must be identical.
"""

import hashlib
import os

import numpy as np
import pytest
import torch
from conftest import artifact, compose_config

pytestmark = pytest.mark.slow

DATA_ROOT = os.environ.get("MAPSPLAT_DATA_ROOT", "")
METADATA_DIR = os.environ.get("MAPSPLAT_METADATA_DIR", "")
# Metadata directory whose train list is the original 881-scene ScanNet++V2 list
METADATA_881 = os.environ.get("MAPSPLAT_METADATA_881", METADATA_DIR)
# Metadata directory listing the 4 TartanAirV2-WB test scenes of the paper
METADATA_TAV2_4SCENE = os.environ.get("MAPSPLAT_TAV2_METADATA_DIR", METADATA_DIR)


def digest(x):
    a = np.ascontiguousarray(np.asarray(x))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def build(which):
    from mapanything.datasets import build_dataset_from_string

    if not DATA_ROOT or not METADATA_DIR:
        pytest.skip(
            "MAPSPLAT_DATA_ROOT / MAPSPLAT_METADATA_DIR not set (see tests/README.md)"
        )
    overrides = [
        "model=mapsplat",
        "machine=default",
        f"machine.root_data_dir={DATA_ROOT}",
    ]
    if which == "train":
        overrides += [
            "dataset=mapsplat_train_snpp",
            f"machine.mapanything_dataset_metadata_dir={METADATA_881}",
        ]
    else:
        overrides += [
            f"dataset=mapsplat_benchmark_518_{which}",
            f"machine.mapanything_dataset_metadata_dir={METADATA_DIR}",
        ]
        if which == "tav2":
            overrides.append(
                f"dataset.tav2_wb_wai.test.dataset_metadata_dir={METADATA_TAV2_4SCENE}"
            )
    cfg = compose_config("train", overrides)
    spec = cfg.dataset.train_dataset if which == "train" else cfg.dataset.test_dataset
    dataset = build_dataset_from_string(spec)
    dataset.set_epoch(0)
    if which == "train":
        # The reference indexes the ScanNet++ dataset directly; "+ 10_000 @" only remaps indices
        dataset = dataset.dataset
        dataset.set_epoch(0)
    return dataset


@pytest.mark.parametrize("which", ["train", "snpp", "tav2", "eth3d"])
def test_sampler_matches_reference(which):
    ref = torch.load(artifact(f"ref_ds_{which}.pt"), weights_only=False)
    dataset = build(which)
    if which != "train":
        assert len(dataset) == ref["len"]
    for i, r in enumerate(ref["records"]):
        views = dataset[(i, 0) if which == "train" else i]
        assert str(views[0]["label"]) == r["label"], f"sample {i}: scene differs"
        assert [str(v["instance"]) for v in views] == r["instances"], (
            f"sample {i}: selected views differ"
        )
        assert [digest(v["img"].numpy()) for v in views] == r["img"], (
            f"sample {i}: images differ"
        )
        assert [digest(v["depthmap"]) for v in views] == r["depth"], (
            f"sample {i}: depth differs"
        )
        assert [digest(v["camera_pose"]) for v in views] == r["pose"], (
            f"sample {i}: poses differ"
        )
        assert [digest(v["camera_intrinsics"]) for v in views] == r["K"], (
            f"sample {i}: intrinsics differ"
        )
