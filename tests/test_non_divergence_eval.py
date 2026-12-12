# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Non-divergence of the evaluation path (paper Table 1).

Reference: `ref_eval_{dataset}_{method}.pt` from `tests/reference/dump_reference_eval.py`, which runs
the benchmark code that produced Table 1 on the first batches of each evaluation split ("mapa" is
MapSplat, "generic" is the MapAnything-V1.1 pointmap baseline). For each batch the reference stores the
rendered z-depth / RGB of every target (4 novel + 4 re-rendered input views) and the frustum and
depth-association covisibility masks of the novel views.
"""

import gc

import pytest
import torch
from conftest import (
    artifact,
    checkpoint,
    compose_config,
    MAPANYTHING_V11_CKPT,
    max_abs_diff,
    PAPER_CKPT,
)

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

CASES = [("snpp", "mapa"), ("tav2", "mapa"), ("eth3d", "mapa"), ("snpp", "generic")]


def _args(method):
    if method == "mapa":
        overrides = [
            "gaussian_method=mapsplat",
            f"model.pretrained={checkpoint(PAPER_CKPT)}",
        ]
    else:
        overrides = [
            "gaussian_method=pointmap",
            "model=mapanything",
            f"model.pretrained={checkpoint(MAPANYTHING_V11_CKPT)}",
        ]
    return compose_config("novel_view_depth_benchmark", ["machine=default", *overrides])


_MODELS = {}


def _benchmark_model(method, device):
    from mapanything.eval.gaussian_models import build_benchmark_model

    if method not in _MODELS:
        _MODELS.clear()
        gc.collect()
        torch.cuda.empty_cache()
        _MODELS[method] = build_benchmark_model(_args(method), device)
    return _MODELS[method]


def _to_device(batch, device):
    return [
        {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in view.items()
        }
        for view in batch
    ]


@pytest.mark.parametrize("dataset,method", CASES)
def test_renders_match_reference(dataset, method, device):
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

    ref = torch.load(artifact(f"ref_eval_{dataset}_{method}.pt"), weights_only=False)
    model = _benchmark_model(method, device)
    num_input = 4
    for rec in ref["records"]:
        batch = _to_device(rec["batch"], device)
        views = batch[:num_input] + batch[num_input:] + batch[:num_input]
        norm = IMAGE_NORMALIZATION_DICT[batch[0]["data_norm_type"][0]]
        _, _, H, W = views[0]["img"].shape
        results = model.render_targets(
            views, num_input, H, W, norm.mean.to(device), norm.std.to(device)
        )
        for b, res in enumerate(results):
            z = torch.stack([r.z_depth.cpu() for r in res])
            rgb = torch.stack([r.rgb.cpu() for r in res])
            dz = max_abs_diff(z, rec["z_depth"][b])
            drgb = max_abs_diff(rgb, rec["rgb"][b])
            assert dz <= 1e-4, (
                f"{dataset}/{method} {rec['labels'][b]}: rendered depth differs by {dz}"
            )
            assert drgb <= 1e-4, (
                f"{dataset}/{method} {rec['labels'][b]}: rendered RGB differs by {drgb}"
            )


@pytest.mark.parametrize("dataset", ["snpp", "tav2", "eth3d"])
def test_covisibility_masks_match_reference(dataset, device):
    from mapanything.eval.covisibility import novel_view_covisibility

    ref = torch.load(artifact(f"ref_eval_{dataset}_mapa.pt"), weights_only=False)
    num_input = 4
    for rec in ref["records"]:
        batch = _to_device(rec["batch"], device)
        inputs, novel = batch[:num_input], batch[num_input:]
        _, _, H, W = batch[0]["img"].shape
        for b in range(len(rec["labels"])):
            for t, view in enumerate(novel):
                for mode in ("frustum", "depth_assoc"):
                    m = novel_view_covisibility(mode, view, inputs, b, H, W, device)[
                        "covis"
                    ].cpu()
                    ref_m = rec[f"covis_{mode}"][b][t]
                    assert torch.equal(m, ref_m), (
                        f"{dataset} {mode} b={b} t={t}: {int((m != ref_m).sum())} pixels differ"
                    )
                strict = novel_view_covisibility(
                    "depth_assoc_strict", view, inputs, b, H, W, device
                )
                valid = view["valid_mask"][b].bool().cpu()
                c, n, a = (
                    strict["covis"].cpu(),
                    strict["noncovis"].cpu(),
                    strict["ambiguous"].cpu(),
                )
                assert torch.equal(c, rec["covis_depth_assoc"][b][t]), (
                    "strict covisible set must equal depth_assoc"
                )
                assert not (c & n).any() and not (c & a).any() and not (n & a).any(), (
                    "buckets must be disjoint"
                )
                assert torch.equal(c | n | a, valid), (
                    "buckets must cover the valid pixels"
                )
                assert not (n & rec["covis_depth_assoc"][b][t]).any()
