# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
The user-facing MapSplat API against the path used for training and evaluation.
"""

import numpy as np
import pytest
import torch
from conftest import (
    artifact,
    build_model,
    checkpoint,
    compose_config,
    max_abs_diff,
    NO_HUB_WEIGHTS,
    PAPER_CKPT,
)

from mapanything.models import MapAnything, MapSplat
from mapanything.utils.gaussian_inference import (
    gaussian_covariances,
    interpolate_camera_path,
    save_gaussians_ply,
)


def test_mapsplat_is_mapanything_with_helpers():
    assert issubclass(MapSplat, MapAnything)
    assert hasattr(MapSplat, "infer_gaussians") and hasattr(MapSplat, "render")


def fake_gaussians(n=50):
    g = torch.Generator().manual_seed(0)
    return {
        "means": torch.randn(n, 3, generator=g),
        "quats": torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1),
        "scales": 0.01 + 0.1 * torch.rand(n, 3, generator=g),
        "opacities": torch.rand(n, generator=g),
        "colors": torch.rand(n, 3, generator=g),
    }


def test_ply_export_uses_the_3dgs_layout(tmp_path):
    gaussians = fake_gaussians()
    n = save_gaussians_ply(tmp_path / "g.ply", gaussians, min_opacity=0.5)
    keep = gaussians["opacities"] >= 0.5
    assert n == int(keep.sum())
    raw = (tmp_path / "g.ply").read_bytes()
    header, body = raw.split(b"end_header\n")
    names = [
        line.split()[-1].decode()
        for line in header.split(b"\n")
        if line.startswith(b"property")
    ]
    assert names[:3] == ["x", "y", "z"] and names[-4:] == [
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    data = np.frombuffer(body, dtype="<f4").reshape(n, len(names))
    col = {name: data[:, i] for i, name in enumerate(names)}
    np.testing.assert_allclose(col["x"], gaussians["means"][keep, 0].numpy(), atol=1e-6)
    # Standard 3DGS encodings: log scale, logit opacity, degree-0 spherical harmonics
    np.testing.assert_allclose(
        np.exp(col["scale_1"]), gaussians["scales"][keep, 1].numpy(), rtol=1e-5
    )
    np.testing.assert_allclose(
        1 / (1 + np.exp(-col["opacity"])),
        gaussians["opacities"][keep].clamp(1e-4, 1 - 1e-4).numpy(),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        0.5 + 0.28209479177387814 * col["f_dc_2"],
        gaussians["colors"][keep, 2].numpy(),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        col["rot_0"], gaussians["quats"][keep, 0].numpy(), atol=1e-6
    )


def test_covariances_are_symmetric_with_the_scales_as_eigenvalues():
    gaussians = fake_gaussians(10)
    cov = gaussian_covariances(gaussians)
    np.testing.assert_allclose(cov, cov.transpose(0, 2, 1), atol=1e-7)
    eig = np.sort(np.linalg.eigvalsh(cov), axis=-1)
    np.testing.assert_allclose(
        eig, np.sort(gaussians["scales"].numpy() ** 2, axis=-1), rtol=1e-4, atol=1e-8
    )


def test_camera_path_passes_through_the_input_cameras():
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[1, :3, 3] = torch.tensor([1.0, 0, 0])
    poses[2, :3, 3] = torch.tensor([1.0, 2.0, 0])
    path = interpolate_camera_path(poses, frames_per_segment=4)
    assert path.shape == (9, 4, 4)
    torch.testing.assert_close(path[0], poses[0])
    torch.testing.assert_close(path[4], poses[1])
    torch.testing.assert_close(path[-1], poses[2])
    torch.testing.assert_close(path[2, :3, 3], torch.tensor([0.5, 0, 0]))


@pytest.mark.gpu
@pytest.mark.slow
def test_infer_gaussians_matches_the_evaluation_path(device):
    """
    `MapSplat.infer_gaussians` goes through `MapAnything.infer`. Its Gaussians must be those of the
    direct forward pass used in training and evaluation (reference: `ref_train.pt`).
    """
    from mapanything.utils.gaussian_render import merge_view_gaussians

    ref = torch.load(artifact("ref_train.pt"), weights_only=False)
    cfg = compose_config("train", ["model=mapsplat", "machine=default", NO_HUB_WEIGHTS])
    model, _ = build_model(cfg.model, checkpoint(PAPER_CKPT), device=device)
    assert isinstance(model, MapSplat)
    model.eval()
    views = [
        {"img": v["img"], "data_norm_type": v["data_norm_type"]}
        for v in ref["batch"][:4]
    ]

    gaussians = model.infer_gaussians(views, batch_index=1)
    ref_preds = [{k: v.to(device) for k, v in p.items()} for p in ref["preds_bf16"]]
    means, scales, opacities, quats, _ = merge_view_gaussians(ref_preds, 1)
    assert max_abs_diff(gaussians["means"], means) <= 1e-5
    assert max_abs_diff(gaussians["scales"], scales) <= 1e-6
    assert max_abs_diff(gaussians["opacities"], opacities) <= 1e-5
    assert max_abs_diff(gaussians["quats"], quats) <= 1e-5
    assert gaussians["camera_poses"].shape == (4, 4, 4) and gaussians[
        "intrinsics"
    ].shape == (4, 3, 3)
    # The pose of the first camera is predicted, not fixed: it is the identity up to a few millimetres
    torch.testing.assert_close(
        gaussians["camera_poses"][0], torch.eye(4, device=device), atol=1e-2, rtol=0
    )

    # Intrinsics from the central rays: the focal length is that of the ground-truth camera
    gt_fx = ref["batch"][0]["camera_intrinsics"][1, 0, 0].item()
    assert float(gaussians["intrinsics"][0, 0, 0]) == pytest.approx(gt_fx, rel=0.05)
    preds = model.infer(views, apply_mask=False, mask_edges=False)
    assert float(preds[0]["intrinsics"][1, 0, 0]) == pytest.approx(gt_fx, rel=0.05)

    # Rendering at the predicted input cameras reproduces the predicted depth where it is opaque
    rgb, depth, alpha = model.render(
        gaussians, gaussians["camera_poses"], gaussians["intrinsics"]
    )
    H, W = gaussians["height"], gaussians["width"]
    assert (
        rgb.shape == (4, H, W, 3)
        and depth.shape == (4, H, W)
        and alpha.shape == (4, H, W)
    )
    assert float(alpha.mean()) > 0.9
    centre = (slice(None), slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4))
    pred_z = torch.stack([p["pts3d_cam"][1, ..., 2] for p in ref_preds]).float()
    rel = ((depth / alpha.clamp_min(1e-3))[centre] - pred_z[centre]).abs() / pred_z[
        centre
    ]
    assert float(rel.median()) < 0.02
