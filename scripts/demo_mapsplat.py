# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Run MapSplat on a folder of images and export its Gaussians and renderings.

    python scripts/demo_mapsplat.py --image_folder path/to/images --output_dir outputs/demo

Writes to --output_dir:
    gaussians.ply       the predicted Gaussians (3D Gaussian Splatting PLY format)
    views/view_XX.png   input image | rendered RGB | rendered depth, at each predicted input camera
    path.mp4 / .gif     RGB and depth rendered along a path through the predicted cameras
    cameras.json        predicted intrinsics and camera-to-world poses (world = first camera)

MapSplat was trained with 4 input views; it accepts other numbers of views (the paper reports
2 to 16).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mapanything.models.mapsplat import load_mapsplat
from mapanything.utils.gaussian_inference import (
    colorize_depth,
    interpolate_camera_path,
    list_image_paths,
    save_gaussians_ply,
)
from mapanything.utils.image import load_images
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT


def save_video(frames, path, fps=20):
    "Write frames (list of (H, W, 3) uint8) as .mp4 if imageio-ffmpeg is installed, else as .gif."
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401  (provides the H.264 encoder)
    except ImportError:
        images = [Image.fromarray(f) for f in frames]
        images[0].save(
            path.with_suffix(".gif"),
            save_all=True,
            append_images=images[1:],
            duration=int(1000 / fps),
            loop=0,
        )
        return path.with_suffix(".gif")
    h, w = frames[0].shape[:2]
    with imageio.get_writer(
        path.with_suffix(".mp4"), fps=fps, macro_block_size=1
    ) as writer:
        for frame in frames:
            writer.append_data(frame[: h - h % 2, : w - w % 2])  # even size for H.264
    return path.with_suffix(".mp4")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--image_folder", required=True, help="folder with images (sorted by name)"
    )
    parser.add_argument("--output_dir", default="outputs/demo_mapsplat")
    parser.add_argument(
        "--model",
        default="mehark/mapsplat",
        help="Hugging Face repository id, local folder in Hugging Face format, or .pth checkpoint",
    )
    parser.add_argument(
        "--max_views", type=int, default=8, help="use at most this many images"
    )
    parser.add_argument(
        "--min_opacity",
        type=float,
        default=0.0,
        help="drop Gaussians below this opacity",
    )
    parser.add_argument(
        "--frames_per_segment",
        type=int,
        default=20,
        help="path frames between consecutive cameras",
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    out = Path(args.output_dir)
    (out / "views").mkdir(parents=True, exist_ok=True)

    paths = list_image_paths(args.image_folder, args.max_views)
    print(f"Using {len(paths)} images: {[p.name for p in paths]}")
    views = load_images([str(p) for p in paths])

    model = load_mapsplat(args.model, device=device)
    gaussians = model.infer_gaussians(views, min_opacity=args.min_opacity)
    height, width = gaussians["height"], gaussians["width"]
    n = save_gaussians_ply(out / "gaussians.ply", gaussians)
    print(f"Saved {n} Gaussians to {out / 'gaussians.ply'}")

    with open(out / "cameras.json", "w") as f:
        json.dump(
            {
                "images": [p.name for p in paths],
                "width": width,
                "height": height,
                "intrinsics": gaussians["intrinsics"].cpu().tolist(),
                "camera_to_world": gaussians["camera_poses"].cpu().tolist(),
            },
            f,
            indent=1,
        )

    # Re-render the input views from the predicted cameras
    rgb, depth, _ = model.render(
        gaussians, gaussians["camera_poses"], gaussians["intrinsics"]
    )
    rendered = depth[depth > 0].float()
    # torch.quantile is limited to 2^24 elements: subsample
    rendered = rendered[:: max(1, rendered.numel() // 1_000_000)]
    vmax = float(torch.quantile(rendered, 0.99)) if rendered.numel() else 10.0
    norm = IMAGE_NORMALIZATION_DICT[views[0]["data_norm_type"][0]]
    for i, view in enumerate(views):
        img = (view["img"][0].cpu().permute(1, 2, 0) * norm.std + norm.mean).clamp(0, 1)
        panel = np.concatenate(
            [
                (img.numpy() * 255).astype(np.uint8),
                (rgb[i].cpu().numpy() * 255).astype(np.uint8),
                colorize_depth(depth[i], 0, vmax),
            ],
            axis=1,
        )
        Image.fromarray(panel).save(out / "views" / f"view_{i:02d}.png")

    # Render along a path through the predicted cameras (intrinsics of the first view)
    path = interpolate_camera_path(gaussians["camera_poses"], args.frames_per_segment)
    frames = []
    for chunk in torch.split(path, 16):
        rgb, depth, _ = model.render(gaussians, chunk, gaussians["intrinsics"][0])
        for r, d in zip(rgb, depth):
            frames.append(
                np.concatenate(
                    [
                        (r.cpu().numpy() * 255).astype(np.uint8),
                        colorize_depth(d, 0, vmax),
                    ],
                    axis=1,
                )
            )
    video = save_video(frames, out / "path")
    print(f"Saved renderings to {out} ({video.name}, views/)")


if __name__ == "__main__":
    main()
