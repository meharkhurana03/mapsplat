# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
MapSplat Gaussian head.

MapSplat adds one branch to the dense head of MapAnything. The DPT regressor of MapAnything maps the
upsampled DPT features to the per-pixel ray direction, depth along the ray, confidence and
non-ambiguity mask. `GaussianDPTRegressionProcessor` adds a second branch (`conv3`) with the same
structure that reads the same features and predicts, for every pixel, the remaining parameters of
one 3D Gaussian: anisotropic scale (3), opacity (1) and rotation quaternion (4). The Gaussian mean is
not predicted separately: it is the 3D point of the pixel (ray direction x depth, moved to the world
frame with the predicted camera pose).

The adaptors in this file turn the raw channels of that branch into Gaussian parameters:

    scale      = 1e-3 * softplus(x)            relative to the depth of the pixel; the absolute
                                               scale is scale * depth_along_ray, clamped (see
                                               `mapanything.utils.gaussian_render`)
    opacity    = sigmoid(x)
    quaternion = x / (|x| + 1e-8)              (w, x, y, z), as consumed by gsplat

Nothing in this file holds parameters except `conv3`, so a MapAnything checkpoint loads into the
MapSplat model with `conv3.*` as the only missing keys.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from uniception.models.libs.croco.dpt_block import make_nonlinearity
from uniception.models.prediction_heads.adaptors import (
    ConfidenceAdaptor,
    MaskAdaptor,
    RayDirectionsPlusDepthAdaptor,
    ValueWithConfidenceAndMaskAdaptor,
)
from uniception.models.prediction_heads.base import (
    AdaptorInput,
    PixelTaskOutput,
    RegressionAdaptorOutput,
    UniCeptionAdaptorBase,
)
from uniception.models.prediction_heads.dpt import (
    DPTFeatureInput,
    DPTRegressionProcessor,
)

# Channels predicted per pixel by the Gaussian branch
GAUSSIAN_SCALE_DIM = 3
GAUSSIAN_OPACITY_DIM = 1
GAUSSIAN_QUATERNION_DIM = 4
GAUSSIAN_PARAM_DIM = GAUSSIAN_SCALE_DIM + GAUSSIAN_OPACITY_DIM + GAUSSIAN_QUATERNION_DIM

# Per-pixel Gaussian scale relative to the depth of the pixel is GAUSSIAN_SCALE_FACTOR * softplus(x)
GAUSSIAN_SCALE_FACTOR = 0.001


class GaussianDPTRegressionProcessor(DPTRegressionProcessor):
    """
    DPT regression processor with an additional branch for per-pixel Gaussian parameters.

    The output is the concatenation [Gaussian channels, MapAnything channels] along the channel
    dimension. The MapAnything branch (`conv1`, `conv2`) is the unmodified UniCeption processor, so
    its outputs are those of MapAnything for the same weights.
    """

    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int,
        gaussian_dim: int = GAUSSIAN_PARAM_DIM,
        hidden_dims: list[int] | None = None,
        pretrained_checkpoint_path: str | None = None,
        checkpoint_gradient: bool = False,
        nonlinearity: str = "relu",
        *args,
        **kwargs,
    ):
        """
        Args:
            input_feature_dim: Dimension of the input feature.
            output_dim: Total number of output channels (Gaussian channels + MapAnything channels).
            gaussian_dim: Number of channels predicted by the Gaussian branch.
            hidden_dims: [h1, h2] hidden dimensions. Default: [input_feature_dim // 2] * 2.
            pretrained_checkpoint_path: Optional checkpoint for the MapAnything branch (conv1, conv2).
            checkpoint_gradient: Use gradient checkpointing for both branches.
            nonlinearity: Nonlinearity between the two convolutions of each branch.
        """
        assert output_dim > gaussian_dim, (
            f"output_dim ({output_dim}) must exceed gaussian_dim ({gaussian_dim})"
        )
        super().__init__(
            input_feature_dim,
            output_dim - gaussian_dim,
            hidden_dims,
            pretrained_checkpoint_path,
            checkpoint_gradient,
            nonlinearity,
            *args,
            **kwargs,
        )
        if hidden_dims is None:
            hidden_dims = [input_feature_dim // 2] * 2
        self.gaussian_dim = gaussian_dim

        # Gaussian branch: same structure as conv2 of the MapAnything branch
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                hidden_dims[0], hidden_dims[1], kernel_size=3, stride=1, padding=1
            ),
            make_nonlinearity(nonlinearity),
            nn.Conv2d(hidden_dims[1], gaussian_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, dpt_processor_input: DPTFeatureInput):
        """
        Args:
            dpt_processor_input (DPTFeatureInput): Input to the processor
            - features_upsampled_8x: BCHW Tensor representing the upsampled feature
            - target_output_shape: Tuple of (H, W) representing the target output shape

        Returns:
            PixelTaskOutput: Output of the processor
            - decoded_channels: BCHW Tensor, channels [Gaussian (gaussian_dim), MapAnything (rest)]
        """
        x = dpt_processor_input.features_upsampled_8x
        output_shape = dpt_processor_input.target_output_shape

        x = self.conv1(x)
        x = F.interpolate(x, size=output_shape, mode="bilinear", align_corners=True)
        if not self.checkpoint_gradient:
            x_main = self.conv2(x)
            x_gaussian = self.conv3(x)
        else:
            x_main = checkpoint(self.conv2, x, use_reentrant=False)
            x_gaussian = checkpoint(self.conv3, x, use_reentrant=False)

        return PixelTaskOutput(decoded_channels=torch.cat([x_gaussian, x_main], dim=1))


class GaussianScaleAdaptor(UniCeptionAdaptorBase):
    "Per-pixel Gaussian scale relative to the depth of the pixel: GAUSSIAN_SCALE_FACTOR * softplus(x)."

    def __init__(self, name: str, *args, **kwargs):
        super().__init__(name, GAUSSIAN_SCALE_DIM, *args, **kwargs)
        self.scaling_factor = GAUSSIAN_SCALE_FACTOR

    def forward(self, adaptor_input: AdaptorInput):
        scale = self.scaling_factor * F.softplus(adaptor_input.adaptor_feature)
        return RegressionAdaptorOutput(value=scale)


class GaussianOpacityAdaptor(UniCeptionAdaptorBase):
    "Per-pixel Gaussian opacity in (0, 1)."

    def __init__(self, name: str, *args, **kwargs):
        super().__init__(name, GAUSSIAN_OPACITY_DIM, *args, **kwargs)
        # Exponent schedule of pixelSplat's density-to-opacity mapping. MapSplat keeps it fixed
        # at 0 (exponent 1), where the mapping is the identity.
        self.initial = 0.0
        self.final = 0.0

    def map_density_to_opacity(self, density: torch.Tensor) -> torch.Tensor:
        """
        opacity = 0.5 * (1 - (1 - density)^e + density^(1/e)) with e = 2^x.
        At x = 0 this equals density up to floating-point rounding. The expression is evaluated as
        written so that outputs are bit-identical to those of the code the released model was
        trained with.
        """
        x = self.initial + (self.final - self.initial)
        exponent = 2**x
        return 0.5 * (1 - (1 - density) ** exponent + density ** (1 / exponent))

    def forward(self, adaptor_input: AdaptorInput):
        density = torch.sigmoid(adaptor_input.adaptor_feature)
        return RegressionAdaptorOutput(value=self.map_density_to_opacity(density))


class GaussianQuaternionAdaptor(UniCeptionAdaptorBase):
    "Per-pixel unit quaternion of the Gaussian rotation, (w, x, y, z) as consumed by gsplat."

    def __init__(self, name: str, *args, **kwargs):
        super().__init__(name, GAUSSIAN_QUATERNION_DIM, *args, **kwargs)
        self.eps = 1e-8

    def forward(self, adaptor_input: AdaptorInput):
        quaternion = adaptor_input.adaptor_feature
        quaternion = quaternion / (quaternion.norm(dim=1, keepdim=True) + self.eps)
        return RegressionAdaptorOutput(value=quaternion)


class GaussianParametersAdaptor(UniCeptionAdaptorBase):
    """
    Adaptor for the channels of the Gaussian branch, in the order [scale (3), opacity (1), quaternion (4)].
    The output has the same channel order.
    """

    def __init__(self, name: str, *args, **kwargs):
        super().__init__(name, GAUSSIAN_PARAM_DIM, *args, **kwargs)
        self.scale_adaptor = GaussianScaleAdaptor(name=f"{name}_scale")
        self.opacity_adaptor = GaussianOpacityAdaptor(name=f"{name}_opacity")
        self.quaternion_adaptor = GaussianQuaternionAdaptor(name=f"{name}_quaternions")

    def forward(self, adaptor_input: AdaptorInput):
        scale_input, opacity_input, quaternion_input = torch.split(
            adaptor_input.adaptor_feature,
            [
                self.scale_adaptor.required_channels,
                self.opacity_adaptor.required_channels,
                self.quaternion_adaptor.required_channels,
            ],
            dim=1,
        )
        shape_hw = adaptor_input.output_shape_hw
        scale = self.scale_adaptor(
            AdaptorInput(adaptor_feature=scale_input, output_shape_hw=shape_hw)
        ).value
        opacity = self.opacity_adaptor(
            AdaptorInput(adaptor_feature=opacity_input, output_shape_hw=shape_hw)
        ).value
        quaternion = self.quaternion_adaptor(
            AdaptorInput(adaptor_feature=quaternion_input, output_shape_hw=shape_hw)
        ).value

        return RegressionAdaptorOutput(
            value=torch.cat([scale, opacity, quaternion], dim=1)
        )


class RayDirectionsPlusDepthPlusGaussiansAdaptor(UniCeptionAdaptorBase):
    """
    Adaptor for the value channels of the MapSplat dense head.

    Input channels:  [Gaussian (8), ray directions (3), depth along ray (1)]
    Output channels: [ray directions (3), depth along ray (1), scale (3), opacity (1), quaternion (4)]
    """

    def __init__(
        self,
        name: str,
        # Ray directions adaptor
        ray_directions_mode: str,
        ray_directions_normalize_to_unit_sphere: bool,
        ray_directions_normalize_to_unit_image_plane: bool,
        ray_directions_vmin: float,
        ray_directions_vmax: float,
        ray_directions_clamp_min_of_z_dir: bool,
        ray_directions_z_dir_min: float,
        # Depth adaptor
        depth_mode: str,
        depth_vmin: float,
        depth_vmax: float,
        *args,
        **kwargs,
    ):
        raydirs_depth_adaptor = RayDirectionsPlusDepthAdaptor(
            name,
            ray_directions_mode,
            ray_directions_normalize_to_unit_sphere,
            ray_directions_normalize_to_unit_image_plane,
            ray_directions_vmin,
            ray_directions_vmax,
            ray_directions_clamp_min_of_z_dir,
            ray_directions_z_dir_min,
            depth_mode,
            depth_vmin,
            depth_vmax,
        )
        gaussian_adaptor = GaussianParametersAdaptor(name)
        super().__init__(
            name,
            gaussian_adaptor.required_channels
            + raydirs_depth_adaptor.required_channels,
            *args,
            **kwargs,
        )
        self.raydirs_depth_adaptor = raydirs_depth_adaptor
        self.gaussian_adaptor = gaussian_adaptor

    def forward(self, adaptor_input: AdaptorInput):
        gaussian_input, raydirs_depth_input = torch.split(
            adaptor_input.adaptor_feature,
            [
                self.gaussian_adaptor.required_channels,
                self.raydirs_depth_adaptor.required_channels,
            ],
            dim=1,
        )
        shape_hw = adaptor_input.output_shape_hw
        gaussians = self.gaussian_adaptor(
            AdaptorInput(adaptor_feature=gaussian_input, output_shape_hw=shape_hw)
        ).value
        raydirs_depth = self.raydirs_depth_adaptor(
            AdaptorInput(adaptor_feature=raydirs_depth_input, output_shape_hw=shape_hw)
        ).value

        return RegressionAdaptorOutput(
            value=torch.cat([raydirs_depth, gaussians], dim=1)
        )


class RayDirectionsPlusDepthPlusGaussiansWithConfidenceAndMaskAdaptor(
    ValueWithConfidenceAndMaskAdaptor
):
    """
    Adaptor for the MapSplat dense head: ray directions + depth along ray + Gaussian parameters,
    with confidence and non-ambiguity mask.

    Input channels: [Gaussian (8), ray directions (3), depth along ray (1), confidence (1), mask (1)]
    """

    def __init__(
        self,
        name: str,
        # Ray directions adaptor
        ray_directions_mode: str,
        ray_directions_normalize_to_unit_sphere: bool,
        ray_directions_normalize_to_unit_image_plane: bool,
        ray_directions_vmin: float,
        ray_directions_vmax: float,
        ray_directions_clamp_min_of_z_dir: bool,
        ray_directions_z_dir_min: float,
        # Depth adaptor
        depth_mode: str,
        depth_vmin: float,
        depth_vmax: float,
        # Confidence adaptor
        confidence_type: str,
        confidence_vmin: float,
        confidence_vmax: float,
        *args,
        **kwargs,
    ):
        value_adaptor = RayDirectionsPlusDepthPlusGaussiansAdaptor(
            name,
            ray_directions_mode,
            ray_directions_normalize_to_unit_sphere,
            ray_directions_normalize_to_unit_image_plane,
            ray_directions_vmin,
            ray_directions_vmax,
            ray_directions_clamp_min_of_z_dir,
            ray_directions_z_dir_min,
            depth_mode,
            depth_vmin,
            depth_vmax,
        )
        confidence_adaptor = ConfidenceAdaptor(
            name=f"{name}_confidence",
            confidence_type=confidence_type,
            vmin=confidence_vmin,
            vmax=confidence_vmax,
        )
        mask_adaptor = MaskAdaptor(name=f"{name}_mask")

        super().__init__(
            name, value_adaptor, confidence_adaptor, mask_adaptor, *args, **kwargs
        )
