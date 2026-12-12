# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Novel-view depth benchmark of MapSplat and pointmap baselines (paper Table 1).

For each multi-view set of a benchmark split (4 input + 4 novel views), the model predicts Gaussians
from the input views; they are aligned to the ground-truth frame (median scale by default) and
rendered with ground-truth cameras at the novel views and at the input views. Rendered depth is
scored against ground truth (abs_rel, inlier@1.03), over all valid pixels and split into covisible /
non-covisible novel-view pixels (`covis_mode`). See mapanything/eval/ for the definitions.

Single GPU:
    python benchmarking/novel_view_depth/benchmark.py machine=<your machine> \
        dataset=mapsplat_benchmark_518_snpp model.pretrained=checkpoints/mapsplat.pth
Multi-GPU (sets are sharded, metrics gathered on rank 0):
    torchrun --nproc_per_node 4 benchmarking/novel_view_depth/benchmark.py ...

Outputs in the Hydra run directory:
    <dataset>_per_scene_results.json, <dataset>_avg_across_all_scenes.json, per_dataset_results.json,
    and optionally per-view eval maps (save_eval_maps) and depth visualisations (save_visualizations).
"""

import json
import os
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.backends import cudnn

from mapanything.datasets import get_test_data_loader
from mapanything.eval.covisibility import novel_view_covisibility
from mapanything.eval.depth_metrics import (
    average_over_datasets,
    depth_pair,
    DepthMetricAccumulator,
    evaluate_view,
)
from mapanything.eval.gaussian_models import build_benchmark_model
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

# Batch keys that stay on the CPU (strings / python objects)
CPU_KEYS = {
    "instance",
    "idx",
    "true_shape",
    "data_norm_type",
    "dataset",
    "label",
    "rng",
}


def init_distributed():
    """Initialize torch.distributed from torchrun's environment; single process otherwise."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local_rank = int(
            os.environ.get("LOCAL_RANK", rank % max(torch.cuda.device_count(), 1))
        )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl", init_method="env://", world_size=world_size, rank=rank
        )
        dist.barrier()
        return rank, world_size, torch.device(f"cuda:{local_rank}")
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_eval_map(out_dir, set_index, t, pred, gt, alpha, buckets, metrics):
    """Store the arrays one novel view was scored on (float16 depth, bit-packed masks)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "pred_depth": pred.cpu().numpy().astype(np.float16),
        "gt_depth": gt.cpu().numpy().astype(np.float16),
        "pred_pos": np.packbits((pred > 0).cpu().numpy().ravel()),
        "gt_valid": np.packbits((gt > 0).cpu().numpy().ravel()),
        "shape": np.asarray(gt.shape, dtype=np.int64),
    }
    if alpha is not None:
        arrays["alpha"] = alpha.cpu().numpy().astype(np.float16)
    for name, mask in buckets.items():
        arrays[f"mask_{name}"] = np.packbits(mask.cpu().numpy().ravel())
    for k, v in metrics.items():
        arrays[f"metric_{k}"] = np.float64(v)
    np.savez_compressed(out_dir / f"s{set_index:05d}_t{t}.npz", **arrays)


def save_depth_visualization(path, pred, gt, abs_rel, vmax):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred, gt = pred.cpu().numpy(), gt.cpu().numpy()
    err = np.abs(pred - gt)
    err[gt <= 0] = 0
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, img, title, kw in (
        (axes[0], gt, "ground truth", {"cmap": "turbo", "vmin": 0, "vmax": vmax}),
        (axes[1], pred, "rendered", {"cmap": "turbo", "vmin": 0, "vmax": vmax}),
        (
            axes[2],
            err,
            f"|error|  abs_rel={abs_rel:.3f}",
            {"cmap": "hot", "vmin": 0, "vmax": 0.3 * vmax},
        ),
    ):
        im = ax.imshow(img, **kw)
        ax.set_title(title)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=90)
    plt.close(fig)


@torch.no_grad()
def benchmark(args: DictConfig):
    rank, world_size, device = init_distributed()
    is_main = rank == 0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        print(OmegaConf.to_yaml(args))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = not args.disable_cudnn_benchmark

    model = build_benchmark_model(args, device)
    num_input = args.num_input_views
    depth_assoc_kwargs = OmegaConf.to_container(args.depth_assoc, resolve=True)
    per_dataset = {}

    for ds_str in args.dataset.test_dataset.split("+"):
        ds_str = ds_str.strip()
        if "(" not in ds_str:
            continue
        ds_name = ds_str.split("(")[0].strip()
        loader = get_test_data_loader(
            dataset=ds_str,
            batch_size=args.batch_size,
            num_workers=args.dataset.num_workers,
            shuffle=False,
        )
        loader.dataset.set_epoch(0)
        if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(0)
        if is_main:
            print(
                f"\n=== {ds_name}: {len(loader)} batches per process ({world_size} processes) ==="
            )

        acc = DepthMetricAccumulator()
        for batch_idx, batch in enumerate(loader):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            if len(batch) <= num_input:
                continue
            for view in batch:
                for k, v in view.items():
                    if k not in CPU_KEYS and isinstance(v, torch.Tensor):
                        view[k] = v.to(device, non_blocking=True)
            num_novel = len(batch) - num_input
            # Targets: the novel views, then the input views (re-rendered).
            views = (
                list(batch[:num_input])
                + list(batch[num_input:])
                + list(batch[:num_input])
            )
            norm = IMAGE_NORMALIZATION_DICT[batch[0]["data_norm_type"][0]]
            B, _, H, W = views[0]["img"].shape
            try:
                renders = model.render_targets(
                    views, num_input, H, W, norm.mean.to(device), norm.std.to(device)
                )
            except torch.cuda.OutOfMemoryError as e:
                if not args.get("skip_batches_on_out_of_memory", False):
                    raise RuntimeError(
                        f"batch {batch_idx}: out of GPU memory while rendering. Free the GPU or lower "
                        "batch_size. With skip_batches_on_out_of_memory=true such batches are skipped, "
                        "and the reported averages then cover fewer sets."
                    ) from e
                print(
                    f"[r{rank}] batch {batch_idx}: skipped, out of GPU memory while rendering ({str(e)[:80]})"
                )
                torch.cuda.empty_cache()
                continue

            for b in range(B):
                scene = str(batch[0]["label"][b])
                gt_K = [v["camera_intrinsics"][b].float() for v in views]
                gt_depth = [v["depth_along_ray"][b].squeeze(-1) for v in views]
                novel_metrics, input_metrics = [], []
                bucket_names = ()
                for t in range(num_novel + num_input):
                    vi = num_input + t
                    pred, gt = depth_pair(
                        renders[b][t].z_depth,
                        gt_depth[vi],
                        gt_K[vi],
                        args.depth_metric_type,
                    )
                    if t < num_novel:
                        buckets = novel_view_covisibility(
                            args.covis_mode,
                            views[vi],
                            views[:num_input],
                            b,
                            H,
                            W,
                            device,
                            depth_assoc_kwargs,
                        )
                        # Additional splits from the same render are stored as <mode>_<bucket>.
                        for mode in args.extra_covis_modes or []:
                            extra = novel_view_covisibility(
                                mode,
                                views[vi],
                                views[:num_input],
                                b,
                                H,
                                W,
                                device,
                                depth_assoc_kwargs,
                            )
                            buckets.update({f"{mode}_{k}": v for k, v in extra.items()})
                        bucket_names = tuple(buckets)
                        m = evaluate_view(pred, gt, buckets)
                        novel_metrics.append(m)
                        if args.save_eval_maps:
                            set_index = (
                                batch_idx * world_size + rank
                            ) * args.batch_size + b
                            save_eval_map(
                                output_dir / "eval_maps" / ds_name,
                                set_index,
                                t,
                                pred,
                                gt,
                                renders[b][t].alpha,
                                buckets,
                                m,
                            )
                    else:
                        m = evaluate_view(pred, gt)
                        input_metrics.append(m)
                    if args.save_visualizations:
                        kind = "novel" if t < num_novel else "input"
                        vmax = (
                            float(torch.quantile(gt[gt > 0].float(), 0.99))
                            if (gt > 0).any()
                            else 10.0
                        )
                        save_depth_visualization(
                            output_dir
                            / "viz"
                            / ds_name
                            / scene
                            / f"{batch_idx:04d}_b{b}_{kind}{t % num_novel if t >= num_novel else t}.png",
                            pred,
                            gt,
                            m["abs_rel"],
                            vmax,
                        )
                acc.add(scene, novel_metrics, input_metrics, bucket_names)
                print(
                    f"[r{rank}] {ds_name} batch {batch_idx} {scene}: novel abs_rel "
                    + " ".join(f"{m['abs_rel']:.4f}" for m in novel_metrics)
                    + " | inlier@1.03 "
                    + " ".join(f"{m['inlier_103']:.4f}" for m in novel_metrics),
                    flush=True,
                )
            del renders
            torch.cuda.empty_cache()

        if world_size > 1:
            gathered = [None] * world_size
            dist.all_gather_object(gathered, acc.state())
            acc = DepthMetricAccumulator()
            acc.merge([g for g in gathered if g is not None])
        means = acc.dataset_means()
        per_dataset[ds_name] = means
        if is_main:
            with open(output_dir / f"{ds_name}_per_scene_results.json", "w") as f:
                json.dump(acc.per_scene_means(), f, indent=2)
            with open(output_dir / f"{ds_name}_avg_across_all_scenes.json", "w") as f:
                json.dump(means, f, indent=2)

    if per_dataset:
        per_dataset["Average"] = average_over_datasets(
            {k: v for k, v in per_dataset.items()}
        )
    if is_main:
        with open(output_dir / "per_dataset_results.json", "w") as f:
            json.dump(per_dataset, f, indent=2)
        print_summary(per_dataset)
        print(f"\nResults saved to {output_dir}")
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return per_dataset


def print_summary(per_dataset):
    keys = [
        ("input", "input_z_depth"),
        ("novel", "novel_z_depth"),
        ("covis", "novel_covis_z_depth"),
        ("non-covis", "novel_noncovis_z_depth"),
        ("ambiguous", "novel_ambiguous_z_depth"),
    ]
    prefixes = sorted(
        {
            k[len("novel_") : -len("_covis_z_depth_abs_rel")]
            for m in per_dataset.values()
            for k in m
            if k.endswith("_covis_z_depth_abs_rel")
            and k != "novel_covis_z_depth_abs_rel"
        }
    )
    for prefix in prefixes:
        keys += [
            (f"{prefix}:{b}", f"novel_{prefix}_{b}_z_depth")
            for b in ("covis", "noncovis", "ambiguous")
        ]
    print("\nabs_rel / inlier@1.03 (%)")
    for name, k in keys:
        if not any(f"{k}_abs_rel" in m for m in per_dataset.values()):
            continue
        row = "".join(
            f"{'-':>18s}"
            if f"{k}_abs_rel" not in m
            else f"{m[f'{k}_abs_rel']:>10.3f} / {100 * m[f'{k}_inlier_103']:5.1f}"
            for m in per_dataset.values()
        )
        print(f"{name:28s}{row}")
    print(f"{'':28s}" + "".join(f"{ds[:18]:>18s}" for ds in per_dataset))


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="novel_view_depth_benchmark",
)
def main(cfg: DictConfig):
    benchmark(cfg)


if __name__ == "__main__":
    main()
