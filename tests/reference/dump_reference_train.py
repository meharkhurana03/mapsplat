"""
Dump reference outputs from the code that trained the paper checkpoint.

Runs against the *reference* tree (map-anything fd2d543 + UniCeption e3410a2), never
against this repository, and writes one .pt file that the non-divergence tests compare
against. It records:

  * the exact training batch (two ScanNet++ train samples, 8 views each, collated),
  * per-view model outputs for the 4 input views (fp32 and bf16 autocast, eval mode),
  * one training step exactly as `train_one_epoch` runs it (train mode, bf16 autocast,
    `loss_of_one_batch_multi_view` -> loss * 2 / n_views -> backward), with the loss,
    loss details, rendered target depths and the gradients of every parameter group
    that has a non-zero learning rate in the paper recipe.

Usage (from any directory):
    python dump_reference_train.py --ref_root ~/mapsplat_k0_train \
        --uniception_root ~/uniception_k0 --ckpt <paper ckpt> --out ref_train.pt
"""

import argparse
import os
import sys

TRAINABLE_PREFIXES = (
    "dpt_regressor_head",
    "dpt_feature_head",
    "pose_head",
    "scale_head",
)

# Overrides of the paper run (fd2d543:bash_scripts/train/ablations/mapsplat/gm1_ds1.sh),
# minus the output / logging knobs. metadata_k0 serves the original 881-scene train list.
PAPER_TRAIN_OVERRIDES = [
    "machine=your_machine_data3",  # machine config of the reference tree
    "machine.root_data_dir=${oc.env:MAPSPLAT_DATA_ROOT}",
    "machine.mapanything_dataset_metadata_dir=${oc.env:MAPSPLAT_METADATA_881}",
    "dataset=snpp_train_small",
    "dataset.num_workers=0",
    "dataset.num_views=8",
    "dataset.train.covisibility_thres=0.8",
    "dataset.train.sample_reference_and_neighbors=true",
    "dataset.val.covisibility_thres=0.8",
    "dataset.val.sample_reference_and_neighbors=true",
    "dataset.test.covisibility_thres=0.8",
    "dataset.test.sample_reference_and_neighbors=true",
    "loss=depth_only_loss",
    "model=mapanythingv11_gauss",
    "model.encoder.uses_torch_hub=false",
    "model.encoder.gradient_checkpointing=true",
    "model.pred_head.gradient_checkpointing=true",
    "model.info_sharing.module_args.gradient_checkpointing=true",
    "train_params=new_ft_predhead_lr",
    "train_params.epochs=30",
    "train_params.lr=0",
    "train_params.min_lr=0",
    "train_params.warmup_epochs=3",
    "train_params.max_num_of_imgs_per_gpu=64",
    "train_params.input_view_ids=[0,1,2,3]",
    "train_params.reference_view_ids=[0,1,2,3]",
    "train_params.target_view_ids=[0,1,2,3,4,5,6,7]",
    "train_params.gaussian_stride=1",
    "train_params.rendering_inference=true",
    "train_params.merge_same_view_gaussians=false",
    "train_params.covisibility_mask=false",
    "train_params.ignore_colors=true",
    "train_params.ply_export_interval=0",
    "train_params.loss_viz_interval=0",
    "train_params.gaussian_alignment_mode=as_is",
    "train_params.gaussian_scale_clamp_max=0.3",
    "train_params.depth_scale=true",
]

PRED_KEYS = (
    "pts3d",
    "pts3d_cam",
    "ray_directions",
    "depth_along_ray",
    "cam_trans",
    "cam_quats",
    "metric_scaling_factor",
    "conf",
    "gauss_scale",
    "gauss_opacity",
    "gauss_quats",
)


def _cpu(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu() if x.is_floating_point() else x.detach().cpu()
    return x


def _preds_to_cpu(preds):
    return [{k: _cpu(p[k]) for k in PRED_KEYS if k in p and p[k] is not None} for p in preds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_root", required=True)
    ap.add_argument("--uniception_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample_ids", default="0,1")
    args_cli = ap.parse_args()

    ref_root = os.path.abspath(os.path.expanduser(args_cli.ref_root))
    uni_root = os.path.abspath(os.path.expanduser(args_cli.uniception_root))
    sys.path[:0] = [uni_root, ref_root]
    os.chdir(ref_root)

    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from torch.utils.data import default_collate

    import mapanything
    import uniception

    assert mapanything.__file__.startswith(ref_root), mapanything.__file__
    assert uniception.__file__.startswith(uni_root), uniception.__file__

    import importlib

    from mapanything.models import init_model
    from mapanything.utils.inference import loss_of_one_batch_multi_view

    # Namespace for eval() of the config's dataset / criterion strings, as training.py does.
    eval_ns = {}
    eval_ns.update(vars(importlib.import_module("mapanything.datasets")))
    eval_ns.update(vars(importlib.import_module("mapanything.train.losses")))

    # Precision flags are left as the code sets them (model.py enables TF32 matmuls at import, as
    # in training and in the benchmark); only cudnn autotuning is disabled for repeatability.
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    with initialize_config_dir(config_dir=os.path.join(ref_root, "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=PAPER_TRAIN_OVERRIDES)

    # ---- Batch: two training samples through the paper's train dataset ----
    ds_str = cfg.dataset.train_dataset.split("@")[1].strip()
    dataset = eval(ds_str, eval_ns)
    dataset.set_epoch(0)
    ids = [int(i) for i in args_cli.sample_ids.split(",")]
    samples = [dataset[(i, 0)] for i in ids]
    batch = default_collate(samples)  # list of 8 view dicts
    batch_cpu = [{k: _cpu(v) for k, v in view.items()} for view in batch]
    print("batch views:", len(batch), "instances:", [v["instance"] for v in batch])

    # ---- Model ----
    model = init_model(cfg.model.model_str, cfg.model.model_config, torch_hub_force_reload=False)
    ckpt = torch.load(args_cli.ckpt, map_location="cpu", weights_only=False)
    load_res = model.load_state_dict(ckpt["model"], strict=False)
    del ckpt
    model.to(device)

    def to_dev(views):
        out = []
        for v in views:
            out.append({k: (t.to(device) if isinstance(t, torch.Tensor) else t) for k, t in v.items()})
        return out

    input_views = to_dev([batch_cpu[i] for i in range(4)])

    # ---- Eval-mode forward, fp32 and bf16 ----
    model.eval()
    with torch.no_grad():
        preds_fp32 = _preds_to_cpu(model(input_views))
        with torch.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            preds_bf16 = _preds_to_cpu(model(input_views))

    # ---- One training step, exactly as train_one_epoch runs it ----
    criterion = eval(cfg.loss.train_criterion, eval_ns).to(device)
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    np.random.seed(0)
    result = loss_of_one_batch_multi_view(
        to_dev(batch_cpu),
        model,
        criterion,
        device,
        use_amp=bool(cfg.train_params.amp),
        amp_dtype=cfg.train_params.amp_dtype,
        ret=None,
        epoch=None,
        args=cfg,
    )
    loss, loss_details = result["loss"]
    n_views = len(batch_cpu)
    scaled_loss = loss * (2 / n_views) if n_views > 2 else loss
    scaled_loss.backward()
    grads = {
        n: p.grad.detach().float().cpu()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(TRAINABLE_PREFIXES)
    }
    print("loss", float(loss), loss_details, "n grads", len(grads))

    out = {
        "meta": {
            "ref_root": ref_root,
            "uniception_root": uni_root,
            "ckpt": os.path.abspath(args_cli.ckpt),
            "sample_ids": ids,
            "missing_keys": list(load_res.missing_keys),
            "unexpected_keys": list(load_res.unexpected_keys),
            "dataset_str": ds_str,
            "train_criterion": cfg.loss.train_criterion,
        },
        "batch": batch_cpu,
        "preds_fp32": preds_fp32,
        "preds_bf16": preds_bf16,
        "train_loss": float(loss),
        "train_loss_details": {k: float(v) for k, v in loss_details.items()},
        "train_render_depths": [d.float().cpu() for d in result["render_depths"]],
        "train_target_depths": [d.float().cpu() for d in result["target_depths"]],
        "train_preds": _preds_to_cpu([result[f"pred{i + 1}"] for i in range(4)]),
        "grads": grads,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    torch.save(out, args_cli.out)
    print("saved", args_cli.out)


if __name__ == "__main__":
    main()
