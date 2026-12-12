"""
Dump the views selected by the reference dataset samplers.

  --which train : ScanNet++V2 train sampler of the paper run (fd2d543 tree, 881-scene list,
                  sample_reference_and_neighbors, covisibility 0.8, aug_crop 16).
  --which snpp | tav2 | eth3d : Table-1 eval samplers (eval tree, view_sampling_mode=covisibility,
                  symmetric novel covisibility for snpp/tav2, candidate->input for eth3d).

For each of the first `--num_samples` dataset indices it stores the scene label, the selected
view instances, and per-view checksums of the image, depth and pose tensors.
"""

import argparse
import hashlib
import os
import sys

import numpy as np

# name: (class, split, covis thres, symmetric novel covis, metadata dir, data subdir, resolution, N @)
EVAL = {
    "snpp": ("ScanNetPPWAI", "val", 0.8, True, "MAPSPLAT_METADATA_DIR", "scannetppv2", (518, 336), 300),
    "tav2": ("TartanAirV2WBWAI", "test", 0.7, True, "MAPSPLAT_TAV2_METADATA_DIR", "tav2_wb", (518, 518), 50),
    "eth3d": ("ETH3DWAI", "test", 0.18, False, "MAPSPLAT_METADATA_DIR", "eth3d", (518, 336), 130),
}
# Paths come from the environment (see tests/README.md)
DATA_ROOT = os.environ["MAPSPLAT_DATA_ROOT"].rstrip("/") + "/"


def digest(x):
    a = np.ascontiguousarray(np.asarray(x))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["train", *EVAL], required=True)
    ap.add_argument("--ref_root", required=True)
    ap.add_argument("--uniception_root", required=True)
    ap.add_argument("--num_samples", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref_root = os.path.abspath(os.path.expanduser(a.ref_root))
    uni_root = os.path.abspath(os.path.expanduser(a.uniception_root))
    sys.path[:0] = [uni_root, ref_root]
    os.chdir(ref_root)
    if a.which in EVAL and EVAL[a.which][3]:
        os.environ["LEGACY_NOVEL_COVIS"] = "1"
    else:
        os.environ.pop("LEGACY_NOVEL_COVIS", None)

    import torch

    import mapanything.datasets as D

    assert D.__file__.startswith(ref_root)

    if a.which == "train":
        ds = D.ScanNetPPWAI(
            split="train",
            resolution=(518, 336),
            principal_point_centered=False,
            aug_crop=16,
            transform="imgnorm",
            sample_specific_scene=False,
            seed=42,
            specific_scene_name="None",
            data_norm_type="dinov2",
            ROOT=DATA_ROOT + "scannetppv2/",
            dataset_metadata_dir=os.environ["MAPSPLAT_METADATA_881"],
            overfit_num_sets=None,
            variable_num_views=False,
            num_views=8,
            covisibility_thres=0.8,
            sample_reference_and_neighbors=True,
        )
    else:
        cls, split, thr, _, meta, sub, res, n_sets = EVAL[a.which]
        kwargs = dict(
            resolution=res,
            principal_point_centered=False,
            seed=777,
            transform="imgnorm",
            data_norm_type="dinov2",
            ROOT=DATA_ROOT + sub,
            dataset_metadata_dir=os.environ[meta],
            variable_num_views=False,
            num_views=8,
            covisibility_thres=thr,
            max_num_retries=32,
            view_sampling_mode="covisibility",
            num_input_views=4,
            num_novel_views=4,
            novel_covisibility_thres=thr,
        )
        if cls != "ETH3DWAI":
            kwargs["split"] = split
        ds = n_sets @ getattr(D, cls)(**kwargs)
    ds.set_epoch(0)

    records = []
    for i in range(a.num_samples):
        idx = (i, 0) if a.which == "train" else i
        views = ds[idx]
        records.append(
            {
                "label": str(views[0]["label"]),
                "instances": [str(v["instance"]) for v in views],
                "img": [digest(v["img"].numpy()) for v in views],
                "depth": [digest(v["depthmap"]) for v in views],
                "pose": [digest(v["camera_pose"]) for v in views],
                "K": [digest(v["camera_intrinsics"]) for v in views],
            }
        )
        print(i, records[-1]["label"], records[-1]["instances"])
    torch.save({"which": a.which, "len": len(ds), "records": records}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
