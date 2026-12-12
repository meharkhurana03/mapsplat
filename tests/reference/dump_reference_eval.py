"""
Dump reference outputs of the evaluation code that produced Table 1.

Runs against the *eval reference* tree: the uncommitted map-anything working tree
(`~/map-anything`) with the UniCeption working tree and GAUSS_SCALE_ACTIVATION=softplus,
exactly as the paper's evaluation scripts ran it. It records, for the first
`--num_batches` batches of one benchmark split:

  * the collated batch (input views, novel views),
  * per-target rendered RGB and z-depth from the benchmark model's `render_targets`
    (MapSplat = gaussian_method=mapa with the paper checkpoint, and/or the MapAnything-V1.1
    baseline = gaussian_method=generic),
  * frustum and depth_assoc covisibility masks of every novel view.

Usage:
    python dump_reference_eval.py --dataset snpp --method mapa --out ref_eval_snpp_mapa.pt
"""

import argparse
import importlib.util
import os
import sys

DATASETS = {
    # name: (hydra dataset config, split, input covis, novel covis, legacy symmetric novel covis, extra overrides)
    "snpp": ("benchmark_518_snpp", "val", 0.8, 0.8, True, []),
    "tav2": (
        "benchmark_518_tav2",
        "test",
        0.7,
        0.7,
        True,
        ["dataset.tav2_wb_wai.test.dataset_metadata_dir=${oc.env:MAPSPLAT_TAV2_METADATA_DIR}"],
    ),
    "eth3d": ("benchmark_518_eth3d", "test", 0.18, 0.18, False, []),
}

METHODS = {
    "mapa": [
        "model=mapanythingv11_gauss",
        "model.gaussian_method=mapa",
        "model.pretrained=${oc.env:MAPSPLAT_PAPER_CKPT}",
        "depth_scale=true",
        "gaussian_scale_clamp_max=0.3",
    ],
    "generic": [
        "model=mapanything",
        "model.gaussian_method=generic",
        "model.pretrained=${oc.env:MAPANYTHING_V11_CKPT}",
    ],
}


def eval_overrides(dataset, method, batch_size):
    ds_cfg, split, ic, nc, _, extra = DATASETS[dataset]
    return [
        "machine=your_machine_data3",  # machine config of the reference tree
        "machine.root_data_dir=${oc.env:MAPSPLAT_DATA_ROOT}",
        f"dataset={ds_cfg}",
        "dataset.num_views=8",
        f"batch_size={batch_size}",
        "dataset.num_workers=0",
        "num_input_views=4",
        "+train_params.num_novel_views=4",
        "alignment=none",
        "depth_normalization=true",
        "depth_metric_type=ray_depth",
        "gaussian_alignment_mode=scale",
        "max_batches=null",
        "eval_input_views=false",
        f"dataset.{split}.view_sampling_mode=covisibility",
        f"dataset.{split}.covisibility_thres={ic}",
        f"dataset.{split}.novel_covisibility_thres={nc}",
        f"dataset.{split}.max_num_retries=32",
        "model/task=images_only",
        "model.encoder.uses_torch_hub=false",
        *extra,
        *METHODS[method],
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_root", default="~/map-anything")
    ap.add_argument("--uniception_root", default="~/UniCeption")
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_batches", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref_root = os.path.abspath(os.path.expanduser(a.ref_root))
    uni_root = os.path.abspath(os.path.expanduser(a.uniception_root))
    os.environ["GAUSS_SCALE_ACTIVATION"] = "softplus"
    os.environ["SKIP_VIEW_COLORED"] = "1"
    if DATASETS[a.dataset][4]:
        os.environ["LEGACY_NOVEL_COVIS"] = "1"
    else:
        os.environ.pop("LEGACY_NOVEL_COVIS", None)
    sys.path[:0] = [uni_root, ref_root]
    os.chdir(ref_root)

    import torch
    from hydra import compose, initialize_config_dir

    import mapanything
    import uniception

    assert mapanything.__file__.startswith(ref_root), mapanything.__file__
    assert uniception.__file__.startswith(uni_root), uniception.__file__

    spec = importlib.util.spec_from_file_location(
        "ref_benchmark_gaussians", os.path.join(ref_root, "benchmarking/gaussians/benchmark_gaussians.py")
    )
    bg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bg  # dataclasses with postponed annotations look the module up
    spec.loader.exec_module(bg)

    from mapanything.datasets import get_test_data_loader
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    with initialize_config_dir(config_dir=os.path.join(ref_root, "configs"), version_base=None):
        cfg = compose(config_name="gaussian_benchmark", overrides=eval_overrides(a.dataset, a.method, a.batch_size))
    from omegaconf import OmegaConf

    cfg = OmegaConf.structured(OmegaConf.to_yaml(cfg))

    ds_str = [s.strip() for s in cfg.dataset.test_dataset.split("+") if "(" in s][0]
    loader = get_test_data_loader(
        dataset=ds_str, batch_size=a.batch_size, num_workers=0, pin_mem=True, shuffle=False, drop_last=False
    )
    loader.dataset.set_epoch(0)

    amp_dtype = torch.bfloat16 if cfg.amp else torch.float32
    model = bg.load_gaussian_model(cfg, device, amp_dtype, amp_enabled=bool(cfg.amp))

    ignore_keys = {"instance", "idx", "true_shape", "data_norm_type", "dataset", "label", "rng"}
    records = []
    num_input = 4
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= a.num_batches:
            break
        batch_cpu = [{k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in view.items()} for view in batch]
        for view in batch:
            for k in list(view.keys()):
                if k not in ignore_keys and isinstance(view[k], torch.Tensor):
                    view[k] = view[k].to(device)
        num_novel = len(batch) - num_input
        combined = list(batch[:num_input]) + list(batch[num_input:]) + list(batch[:num_input])
        norm = IMAGE_NORMALIZATION_DICT[batch[0]["data_norm_type"][0]]
        B, _, H, W = combined[0]["img"].shape
        results = model.render_targets(combined, num_input, H, W, norm.mean.to(device), norm.std.to(device))

        covis = {"frustum": [], "depth_assoc": []}
        for b in range(B):
            in_c2w = torch.stack([combined[k]["camera_pose"][b] for k in range(num_input)]).float()
            in_K = torch.stack([combined[k]["camera_intrinsics"][b] for k in range(num_input)]).float()
            in_z = torch.stack([combined[k]["pts3d_cam"][b][..., 2] for k in range(num_input)]).float()
            in_valid = torch.stack([combined[k]["valid_mask"][b] for k in range(num_input)]).float()
            fr, da = [], []
            for t in range(num_novel):
                v = combined[num_input + t]
                fr.append(
                    bg.compute_covisibility_mask(
                        v["pts3d"][b].float(), v["valid_mask"][b].bool(), in_c2w, in_K, H, W, device
                    ).cpu()
                )
                da.append(
                    bg.compute_covisibility_mask_depth_assoc(
                        v["pts3d"][b].float(), v["valid_mask"][b].bool(), in_c2w, in_K, in_z, in_valid, H, W, device
                    ).cpu()
                )
            covis["frustum"].append(torch.stack(fr))
            covis["depth_assoc"].append(torch.stack(da))

        records.append(
            {
                "batch": batch_cpu,
                "z_depth": [torch.stack([tr.z_depth.float().cpu() for tr in res]) for res in results],
                "rgb": [torch.stack([tr.rgb.float().cpu() for tr in res]) for res in results],
                "covis_frustum": covis["frustum"],
                "covis_depth_assoc": covis["depth_assoc"],
                "labels": list(batch[0]["label"]),
                "instances": [list(v["instance"]) for v in batch],
            }
        )
        print(f"batch {batch_idx}: labels={records[-1]['labels']}")

    torch.save(
        {
            "meta": {
                "ref_root": ref_root,
                "uniception_root": uni_root,
                "dataset": a.dataset,
                "method": a.method,
                "batch_size": a.batch_size,
                "overrides": eval_overrides(a.dataset, a.method, a.batch_size),
                "dataset_str": ds_str,
                "legacy_novel_covis": DATASETS[a.dataset][4],
            },
            "records": records,
        },
        a.out,
    )
    print("saved", a.out)


if __name__ == "__main__":
    main()
