# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
MapSplat: MapAnything with a Gaussian prediction head.

    from mapanything.models import MapSplat
    from mapanything.utils.image import load_images

    model = MapSplat.from_pretrained("<hub id or local folder>").cuda()
    views = load_images("path/to/images")
    gaussians = model.infer_gaussians(views)
    rgb, depth, alpha = model.render(gaussians, gaussians["camera_poses"], gaussians["intrinsics"])
"""

import os

import torch

from mapanything.models.mapanything.model import MapAnything
from mapanything.utils.gaussian_inference import (
    gaussians_from_predictions,
    render_views,
)
from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions


class MapSplat(MapAnything):
    """
    MapAnything with the Gaussian prediction head (configs/model/mapsplat.yaml), plus helpers to
    obtain and render its Gaussians. The network and its weights are those of `MapAnything` with
    the "+gauss" scene representation; this class adds no parameters.
    """

    # Gaussian scale settings the released model was trained and evaluated with
    depth_scale = True
    scale_clamp_max = 0.3

    def infer(self, views, *args, **kwargs):
        """
        `MapAnything.infer`, with the intrinsics recovered from the central rays of each view.

        The ray directions predicted by MapSplat are unreliable in a thin band at the image border
        (some point behind the camera), so the least-squares fit over all rays that MapAnything
        uses returns unusable intrinsics. `use_multiview_confidence` relies on that fit and is not
        supported.
        """
        if kwargs.get("use_multiview_confidence", False):
            raise ValueError("use_multiview_confidence is not supported by MapSplat")
        preds = super().infer(views, *args, **kwargs)
        for pred in preds:
            if "ray_directions" in pred:
                pred["intrinsics"] = recover_pinhole_intrinsics_from_ray_directions(
                    pred["ray_directions"], use_geometric_calculation=True
                )
        return preds

    @torch.inference_mode()
    def infer_gaussians(
        self,
        views,
        batch_index=0,
        gaussian_stride=1,
        min_opacity=0.0,
        memory_efficient_inference=False,
        use_amp=True,
        amp_dtype="bf16",
        **infer_kwargs,
    ):
        """
        Predict one 3D Gaussian per pixel of the input views and the cameras of the input views.

        Args:
            views: Input views as accepted by `MapAnything.infer` (e.g. from
                `mapanything.utils.image.load_images`); optional calibration and poses are used
                if present. The released model was trained with 4 input views.
            batch_index: Batch element to return.
            gaussian_stride: Keep every n-th per-pixel Gaussian in H and W.
            min_opacity: Drop Gaussians with a lower opacity.
            memory_efficient_inference, use_amp, amp_dtype, **infer_kwargs: Passed to `infer`.

        Returns:
            dict, see `mapanything.utils.gaussian_inference.gaussians_from_predictions`.
            All quantities are in the frame of the first input camera, in metres.
        """
        if "gauss" not in self.scene_rep_type:
            raise ValueError(
                f"This model has no Gaussian head (scene representation: {self.scene_rep_type})"
            )
        # The Gaussians of all pixels are used: do not mask the dense outputs
        infer_kwargs.setdefault("apply_mask", False)
        infer_kwargs.setdefault("mask_edges", False)
        preds = self.infer(
            views,
            memory_efficient_inference=memory_efficient_inference,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            **infer_kwargs,
        )
        return gaussians_from_predictions(
            preds,
            views,
            batch_index=batch_index,
            depth_scale=self.depth_scale,
            scale_clamp_max=self.scale_clamp_max,
            gaussian_stride=gaussian_stride,
            min_opacity=min_opacity,
        )

    @staticmethod
    @torch.inference_mode()
    def render(gaussians, camera_poses, intrinsics, width=None, height=None):
        """
        Render Gaussians from `infer_gaussians` at camera-to-world poses (T, 4, 4) with pinhole
        intrinsics (T, 3, 3) or (3, 3).

        Returns:
            rgb (T, H, W, 3) in [0, 1], depth (T, H, W) (alpha-composited z-depth, 0 where empty),
            alpha (T, H, W).
        """
        return render_views(gaussians, camera_poses, intrinsics, width, height)


def load_mapsplat(model="mehark/mapsplat", device="cuda"):
    """
    Load MapSplat for inference.

    Args:
        model: Hugging Face repository id, a local folder in Hugging Face format, or a ".pth"
            checkpoint ({"model": state_dict}) as written by training.
        device: Device to load the model on.

    Returns:
        MapSplat in eval mode.
    """
    if str(model).endswith(".pth"):
        from mapanything.models import _init_hydra_config, init_model

        cfg = _init_hydra_config(
            "configs/train.yaml",
            overrides=[
                "model=mapsplat",
                "model/task=pass_through",
                "machine=default",
                "+model.encoder.torch_hub_pretrained=false",
            ],
        )
        net = init_model(cfg.model.model_str, cfg.model.model_config)
        ckpt = torch.load(
            os.path.expanduser(model), map_location="cpu", weights_only=False
        )
        net.load_state_dict(ckpt.get("model", ckpt), strict=True)
    else:
        net = MapSplat.from_pretrained(model)
    return net.to(device).eval()
