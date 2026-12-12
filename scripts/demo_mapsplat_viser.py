# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Interactive 3D viewer of the Gaussians predicted by MapSplat (viser, in the browser).

    python scripts/demo_mapsplat_viser.py --image_folder path/to/images [--port 8080]

Open http://localhost:8080 (forward the port when running on a remote machine). The scene shows the
predicted Gaussians as splats (or as a point cloud of their centres) and the predicted input cameras
with their images. Gaussians come from all input views, including those that the model places
behind visible surfaces and outside the input frustums.
"""

import argparse
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mapanything.models.mapsplat import load_mapsplat
from mapanything.utils.gaussian_inference import gaussian_covariances, list_image_paths
from mapanything.utils.image import load_images
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image_folder", required=True)
    parser.add_argument(
        "--model",
        default="mehark/mapsplat",
        help="Hugging Face repository id, local folder in Hugging Face format, or .pth checkpoint",
    )
    parser.add_argument("--max_views", type=int, default=8)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    import viser

    paths = list_image_paths(args.image_folder, args.max_views)
    views = load_images([str(p) for p in paths])
    model = load_mapsplat(args.model, device=torch.device("cuda"))
    gaussians = model.infer_gaussians(views)

    centers = gaussians["means"].cpu().numpy()
    colors = gaussians["colors"].cpu().numpy()
    opacities = gaussians["opacities"].cpu().numpy()
    covariances = gaussian_covariances(gaussians)
    # The first input camera looks along +z with y down (OpenCV). Rotate the scene so that y is up.
    wxyz = Rotation.from_euler("x", 180, degrees=True).as_quat()[[3, 0, 1, 2]]

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+y")
    server.scene.add_frame("/scene", wxyz=wxyz, show_axes=False)

    gui_mode = server.gui.add_dropdown(
        "Show", ("Gaussian splats", "Gaussian centres"), initial_value="Gaussian splats"
    )
    gui_min_opacity = server.gui.add_slider(
        "Min opacity", min=0.0, max=0.99, step=0.01, initial_value=0.05
    )
    gui_point_size = server.gui.add_slider(
        "Point size", min=0.001, max=0.05, step=0.001, initial_value=0.005
    )
    gui_cameras = server.gui.add_checkbox("Show cameras", initial_value=True)
    handles = {}

    def update(_=None):
        for handle in handles.pop("geometry", []):
            handle.remove()
        keep = opacities >= gui_min_opacity.value
        if gui_mode.value == "Gaussian splats":
            handle = server.scene.add_gaussian_splats(
                "/scene/gaussians",
                centers=centers[keep],
                covariances=covariances[keep],
                rgbs=colors[keep],
                opacities=opacities[keep, None],
            )
        else:
            handle = server.scene.add_point_cloud(
                "/scene/centres",
                points=centers[keep],
                colors=colors[keep],
                point_size=gui_point_size.value,
            )
        handles["geometry"] = [handle]

    norm = IMAGE_NORMALIZATION_DICT[views[0]["data_norm_type"][0]]
    camera_handles = []
    for i, view in enumerate(views):
        img = (
            (view["img"][0].cpu().permute(1, 2, 0) * norm.std + norm.mean)
            .clamp(0, 1)
            .numpy()
        )
        K = gaussians["intrinsics"][i].cpu().numpy()
        pose = gaussians["camera_poses"][i].cpu().numpy()
        fov_y = 2 * np.arctan(gaussians["height"] / (2 * K[1, 1]))
        camera_handles.append(
            server.scene.add_camera_frustum(
                f"/scene/camera_{i}",
                fov=float(fov_y),
                aspect=gaussians["width"] / gaussians["height"],
                scale=0.15,
                image=(img[::4, ::4] * 255).astype(np.uint8),
                wxyz=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]],
                position=pose[:3, 3],
            )
        )

    @gui_cameras.on_update
    def _(_):
        for handle in camera_handles:
            handle.visible = gui_cameras.value

    for control in (gui_mode, gui_min_opacity, gui_point_size):
        control.on_update(update)
    update()
    print(
        f"Viewer running at http://localhost:{args.port} (Ctrl+C to stop)", flush=True
    )
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
