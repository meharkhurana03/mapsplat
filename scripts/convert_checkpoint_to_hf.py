# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Convert a training / benchmark checkpoint (.pth with {"model": state_dict}) to the Hugging Face
format (config.json + model.safetensors) that `MapSplat.from_pretrained` loads.

    python scripts/convert_checkpoint_to_hf.py \
        --checkpoint checkpoints/mapsplat.pth --output_dir checkpoints/mapsplat_hf

The inverse direction (Hugging Face -> .pth for the benchmark scripts) is
scripts/convert_hf_to_benchmark_checkpoint.py with --hf_model_name.
"""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from mapanything.models import _init_hydra_config, init_model, MODEL_CONFIGS


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", required=True, help=".pth checkpoint to convert"
    )
    parser.add_argument(
        "--output_dir", required=True, help="folder to write the model to"
    )
    parser.add_argument(
        "--model", default="mapsplat", help="model config name in configs/model/"
    )
    parser.add_argument(
        "--task",
        default="pass_through",
        help="geometric input config in configs/model/task/ stored with the model "
        "(pass_through: optional calibration, depth and poses are used when given to infer())",
    )
    parser.add_argument(
        "--push_to_hub", default=None, help="repository id to upload the folder to"
    )
    parser.add_argument(
        "--private", action="store_true", help="create the repository as private"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Build the model from its config, without fetching encoder weights from torch hub
    cfg = _init_hydra_config(
        "configs/train.yaml",
        overrides=[
            f"model={args.model}",
            f"model/task={args.task}",
            "machine=default",
            "+model.encoder.torch_hub_pretrained=false",
        ],
    )
    model = init_model(cfg.model.model_str, cfg.model.model_config)

    print(f"Loading {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    print(model.load_state_dict(state_dict, strict=True))
    model.eval()

    # The constructor arguments are stored as config.json. They are taken from the composed config,
    # because the model replaces some entries of its config dictionaries by classes when it is built.
    config = OmegaConf.to_container(cfg.model.model_config, resolve=True)
    config["torch_hub_force_reload"] = False

    output_dir = Path(args.output_dir)
    model.save_pretrained(output_dir, config=config)
    print(f"Saved {sorted(p.name for p in output_dir.iterdir())} to {output_dir}")

    # Verify: reload from the folder and compare all tensors
    model_class = MODEL_CONFIGS[cfg.model.model_str]["class"]
    reloaded = model_class.from_pretrained(str(output_dir))
    reloaded_state = reloaded.state_dict()
    assert reloaded_state.keys() == state_dict.keys(), (
        "state dict keys differ after reload"
    )
    for key, value in state_dict.items():
        assert torch.equal(reloaded_state[key], value), (
            f"tensor {key} differs after reload"
        )
    num_params = sum(v.numel() for v in state_dict.values())
    config = json.loads((output_dir / "config.json").read_text())
    print(
        f"Verified: {len(state_dict)} tensors ({num_params / 1e6:.1f}M values) identical after reload; "
        f"scene representation: {config['pred_head_config']['adaptor_type']}"
    )

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to_hub, private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(output_dir), repo_id=args.push_to_hub)
        print(f"Uploaded to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
