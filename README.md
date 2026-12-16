<div align="center">
<h1>MapSplat: Feed-Forward Geometry<br>Beyond Visible Surfaces</h1>

<a href="https://arxiv.org/abs/2612.25145"><img src="https://img.shields.io/badge/arXiv-2612.25145-b31b1b" alt="arXiv"></a>
<a href="https://meharkhurana03.github.io/mapsplat/"><img src="https://img.shields.io/badge/Project_Page-MapSplat-2ea44f" alt="Project page"></a>
<a href="https://huggingface.co/mehark/mapsplat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffc107" alt="Checkpoints on Hugging Face"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/Code_License-Apache_2.0-blue" alt="Code license: Apache 2.0"></a>
<br>
<br>
<strong>
Mehar Khurana<sup>1</sup>&nbsp;&nbsp;
Nikhil Keetha<sup>1</sup>&nbsp;&nbsp;
Khiem Vuong<sup>1</sup>&nbsp;&nbsp;
Marcel Schreiber<sup>2</sup>&nbsp;&nbsp;
Tarasha Khurana<sup>1*</sup>&nbsp;&nbsp;
Deva Ramanan<sup>1</sup>
</strong>
<br>
<sup>1</sup>Carnegie Mellon University&nbsp;&nbsp;&nbsp;<sup>2</sup>Robert Bosch GmbH, Corporate Research
<br>
<sub><sup>*</sup>Work done while at Carnegie Mellon University</sub>
<br>
<br>
<strong>3DV 2027</strong>
</div>

<br>

<p align="center">
  <img src="assets/mapsplat_comparison.webp" width="100%" alt="Depth rendered along a moving camera for AnySplat, ZipSplat, ReSplat, MapAnything-V1.1 and MapSplat from the same 4 unposed input views">
</p>

<p align="center"><em>
Depth rendered along a moving camera from the predictions of AnySplat, ZipSplat, ReSplat,
MapAnything-V1.1 and MapSplat for the same 4 unposed input views, scale-aligned to the ground truth
(TartanAirV2 supermarket, ETH3D office, TartanAirV2 desert gas station). Black marks pixels where
nothing is rendered.
</em></p>

MapSplat extends the feed-forward multi-view geometry model
[MapAnything](https://github.com/facebookresearch/map-anything) with a Gaussian head and trains it
with a depth-rendering loss. The model predicts one 3D Gaussian per input pixel. The Gaussians are
rendered into depth maps at the input views and at held-out novel views, and only these rendered
depth maps are supervised. Consequently, the model predicts geometry beyond the surfaces that are
visible in the input images, while the image encoder and the multi-view transformer of MapAnything
stay frozen.

**Paper** [arXiv:2612.25145](https://arxiv.org/abs/2612.25145) (3DV 2027) ·
**Project page** https://meharkhurana03.github.io/mapsplat/ ·
**Weights** https://huggingface.co/mehark/mapsplat

## Geometry from feed-forward Gaussian splatting

Feed-forward Gaussian splatting methods render images at novel views, yet supervising those renders
with RGB leaves their geometry poor. Table 1 of the paper evaluates depth at 4 held-out views, given 4
input views, after median scale alignment. It splits the pixels of the held-out views into covisible
pixels, whose ground-truth 3D point projects into at least one input image, and non-covisible pixels,
whose point projects into none of them. The metrics are abs_rel, the mean of |d − d\*| / d\* over the
pixels (d: rendered depth, d\*: ground-truth depth), and inlier@1.03, the percentage of pixels with
max(d / d\*, d\* / d) < 1.03.

* On covisible pixels, every feed-forward Gaussian splatting method in Table 1 has a higher average
  abs_rel than MapAnything-V1.1 (0.19 to 0.51 against 0.13). For example, AnySplat has a higher error
  than VGGT, its backbone (0.30 against 0.19). DepthSplat and ZipSplat, which add depth rendering
  losses to the RGB loss, also have higher errors (0.23 and 0.32). MapSplat matches or improves its
  backbone's error on covisible pixels (0.11 against 0.13 on average).
* On non-covisible pixels, MapSplat has an average abs_rel of 0.37 against 0.95 for MapAnything-V1.1
  (61% lower) and an inlier@1.03 of 22.5% against 0.9%. ReSplat and ZipSplat come close to MapSplat
  in average abs_rel (0.40 and 0.41), but no feed-forward Gaussian splatting method exceeds an
  inlier@1.03 of 8.8%. On ETH3D, ReSplat (0.32) and YoNoSplat (0.40) have a lower abs_rel on these
  pixels than MapSplat, which retains the highest inlier@1.03 there.

<details>
<summary>Table 1, average over ScanNet++V2, TartanAirV2 and ETH3D (abs_rel ↓ / inlier@1.03 % ↑)</summary>

| Method | Covisible | Non-covisible |
|---|---|---|
| *Geometry predictors* | | |
| VGGT | 0.19 / 32.8 | 0.97 / 1.0 |
| Depth Anything 3 | 0.47 / 12.2 | 0.88 / 2.0 |
| Depth Anything 3 (nested) | 0.50 / 12.3 | 0.89 / 1.9 |
| Nova3R\* | 0.59 / 2.7 | 0.80 / 1.2 |
| MapAnything-V1.1 | 0.13 / **44.5** | 0.95 / 0.9 |
| *Feed-forward Gaussian splatting, RGB loss* | | |
| AnySplat | 0.30 / 12.9 | 0.85 / 1.6 |
| NoPoSplat\* | 0.41 / 9.3 | 0.50 / 4.6 |
| YoNoSplat | 0.32 / 12.8 | 0.62 / 4.2 |
| ReSplat | 0.19 / 22.6 | 0.40 / 8.8 |
| TokenGS | 0.40 / 9.9 | 0.74 / 3.9 |
| GlobalSplat | 0.37 / 6.9 | 0.70 / 2.5 |
| C3G | 0.51 / 4.0 | 0.63 / 1.9 |
| *Feed-forward Gaussian splatting, RGB and depth losses* | | |
| DepthSplat | 0.23 / 19.9 | 0.73 / 2.7 |
| ZipSplat | 0.32 / 14.0 | 0.41 / 8.3 |
| **MapSplat** | **0.11** / 43.7 | **0.37** / **22.5** |

\* uses 2 input views. Per-dataset values are in the paper.
</details>

<p align="center">
  <img src="assets/mapsplat_heldout_view.png" width="100%" alt="One held-out view of TartanAirV2 supermarket with ground-truth depth and the depth of five methods">
</p>

<p align="center"><em>
One held-out view of TartanAirV2 supermarket. Pink marks the pixels whose ground-truth 3D point
projects into none of the 4 input images. The numbers under each method are its Table 1 averages on
non-covisible pixels over the three datasets, not values of this view.
</em></p>

This repository is MapAnything (commit `b9e220c`, version 1.1.4) followed by the commits that add
MapSplat. Everything in MapAnything works as before; its documentation is in
[README_MAPANYTHING.md](README_MAPANYTHING.md). What MapSplat adds is listed [below](#what-mapsplat-adds).

**Contents:** [Installation](#installation) · [Quick start](#quick-start) · [Weights](#weights) ·
[Reproducing the paper](#reproducing-the-paper-table-1) · [Training](#training) ·
[What MapSplat adds](#what-mapsplat-adds) · [Known limitations](#known-limitations) ·
[License](#license) · [Citation](#citation)

## Installation

```bash
conda create -n mapsplat python=3.12 -y && conda activate mapsplat
# Install torchaudio together with torch: a dependency requires it without a version, and pip
# otherwise replaces torch by the latest release.
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 xformers==0.0.29.post3 --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[mapsplat]"
# Only if the system compiler is older than GCC 9 (gsplat then fails to build on first use):
conda install -c conda-forge gxx=11.4.0 -y
```

The results of the paper were produced with torch 2.6.0 (CUDA 12.4), xformers 0.0.29.post3 and
gsplat 1.5.3. xformers is optional: the DINOv2 encoder uses its attention implementation when it is
installed, and without it the benchmark metrics differ by up to 0.005. gsplat
compiles its CUDA kernels on first use, which needs the CUDA toolkit (`nvcc`) and a C++17 compiler
(tested with GCC 11.4) and takes a few minutes. The compiled kernels are cached per Python and CUDA version, not per GPU model: on a
cluster with different GPU models and a shared home directory, set `TORCH_EXTENSIONS_DIR` to a
different directory per GPU model, otherwise the kernels are recompiled whenever the model changes.

## Quick start

```python
from mapanything.models import MapSplat
from mapanything.utils.image import load_images

model = MapSplat.from_pretrained("mehark/mapsplat").cuda().eval()
views = load_images("path/to/images")          # 2 to 16 images; the model was trained with 4
gaussians = model.infer_gaussians(views)       # means, quats (w, x, y, z), scales, opacities, colors,
                                               # camera_poses, intrinsics of the input views
rgb, depth, alpha = model.render(gaussians, gaussians["camera_poses"], gaussians["intrinsics"])
```

All quantities are in the frame of the first input camera (x right, y down, z forward), in metres.
The rendered depth is the alpha-composited z-depth; it is 0 where nothing is rendered.

```bash
# Gaussians as a 3D Gaussian Splatting .ply, re-rendered input views, a rendered camera path
python scripts/demo_mapsplat.py --image_folder path/to/images --output_dir outputs/demo
# Interactive viewer in the browser (http://localhost:8080)
python scripts/demo_mapsplat_viser.py --image_folder path/to/images
```

## Weights

| | |
|---|---|
| [mehark/mapsplat](https://huggingface.co/mehark/mapsplat) | The model of the paper. Fine-tuned from MapAnything-V1.1 ([facebook/map-anything](https://huggingface.co/facebook/map-anything)) on ScanNet++V2. License: CC BY-NC 4.0, inherited from the MapAnything weights. |

A model that is fine-tuned from the Apache-2.0 MapAnything weights is planned.

## Reproducing the paper (Table 1)

The benchmark uses the datasets in the WAI format of MapAnything and its metadata (scene lists,
precomputed covisibility); see the
[data processing instructions](https://github.com/facebookresearch/map-anything/tree/main/data_processing).

```bash
export MAPSPLAT_DATA_ROOT=/path/to/data            # contains scannetppv2/, tav2_wb/, eth3d/
export MAPSPLAT_METADATA_DIR=/path/to/metadata
export MAPSPLAT_CKPT_DIR=$PWD/checkpoints
python scripts/convert_hf_to_benchmark_checkpoint.py --hf_model_name mehark/mapsplat --output_path checkpoints/mapsplat.pth
python scripts/convert_hf_to_benchmark_checkpoint.py --output_path checkpoints/facebook_map-anything.pth

bash bash_scripts/benchmark/novel_view_depth/mapsplat_table1.sh mapsplat snpp      # snpp | tav2 | eth3d
bash bash_scripts/benchmark/novel_view_depth/mapsplat_table1.sh mapanything snpp   # MapAnything-V1.1 baseline
```

Each run writes `per_dataset_results.json` under `outputs/novel_view_depth_benchmark/<method>_<dataset>/`.
Depth rendered at the held-out novel views after median scale alignment, abs_rel / inlier@1.03 (%):

| | ScanNet++V2 covis. | non-covis. | TartanAirV2 covis. | non-covis. | ETH3D covis. | non-covis. | Average covis. | non-covis. |
|---|---|---|---|---|---|---|---|---|
| MapAnything-V1.1 | 0.095 / 63.2 | 0.975 / 0.5 | 0.155 / 35.0 | 0.940 / 0.9 | 0.153 / 35.1 | 0.946 / 1.4 | 0.134 / 44.5 | 0.953 / 0.9 |
| MapSplat | 0.091 / 65.2 | 0.108 / 45.6 | 0.131 / 27.6 | 0.509 / 9.9 | 0.097 / 38.3 | 0.493 / 12.1 | 0.106 / 43.7 | 0.370 / 22.5 |

These are the numbers of the paper, produced on RTX 6000 Ada GPUs. This repository reproduces them
there. On a different GPU model, or without xformers, the metrics differ slightly (on RTX A6000: at
most 0.004 in any metric, i.e. 0.4 percentage points of inlier@1.03 or coverage), because the
forward pass runs in bfloat16 and inlier@1.03 is a tight threshold.

* TartanAirV2-WB is evaluated on four test scenes (DesertGasStation, PolarSciFi, Sewerage,
  Supermarket). Point `MAPSPLAT_TAV2_METADATA_DIR` at a metadata directory whose
  `test/tav2_wb_scene_list_test.npy` lists these four.
* `covis_mode` selects how novel-view pixels are split into covisible and non-covisible: `frustum`
  (Table 1), `depth_assoc` and `depth_assoc_strict` (occlusion-aware). The script computes all three
  from the same renders. Definitions: [docs/mapsplat_implementation_details.md](docs/mapsplat_implementation_details.md).

## Training

```bash
torchrun --nproc_per_node 4 scripts/train.py --config-name train_mapsplat machine=<your machine> \
    hydra.run.dir=/path/to/run
```

This is the recipe of the paper: 4 GPUs with 48 GB, 8 multi-view sets of 8 views (4 input + 4 novel)
per GPU, 30 epochs of 312 iterations. The Gaussian branch is trained with a learning rate of
5e-5 -> 2e-5 and the MapAnything heads with 1e-6 -> 1e-7. It starts from
`facebook_map-anything.pth` in `machine.root_pretrained_checkpoints_dir`.

* Set `hydra.run.dir` explicitly. The default run directory contains the start time, so a restarted
  job would not find `checkpoint-last.pth` and would start again.
* With fewer GPUs, keep 32 sets per optimizer step, e.g. one GPU with `train_params.accum_iter=4`.
  Otherwise the number of steps and the loss normalization change.
* `configs/train_params/mapsplat_paper.yaml` documents two switches that deviate from the paper run
  (`freeze_params_with_zero_lr`, about 30% faster, and `exact_target_cameras`). The properties of
  the paper run that they address are described in
  [docs/mapsplat_implementation_details.md](docs/mapsplat_implementation_details.md).

## What MapSplat adds

| | |
|---|---|
| Model | `mapanything/models/mapanything/gaussian_head.py` (Gaussian branch of the DPT regressor and its adaptors), the `+gauss` scene representation in `model.py`, `mapanything/models/mapsplat.py`, `configs/model/mapsplat.yaml` |
| Rendering | `mapanything/utils/gaussian_render.py`, `gaussian_inference.py`, `gaussian_alignment.py` |
| Data | Samplers with held-out novel views in `mapanything/datasets/base/` (`base_dataset.py`, `novel_view_sampling.py`), `configs/dataset/mapsplat_*.yaml` |
| Training | `mapanything/train/render_loss.py`, `DepthOnlyLoss` in `losses.py`, `configs/train_mapsplat.yaml` |
| Evaluation | `mapanything/eval/`, `benchmarking/novel_view_depth/`, `configs/novel_view_depth_benchmark.yaml` |
| Tests | `tests/` (see [tests/README.md](tests/README.md)): unit tests, and tests that compare this repository with the code that produced the paper |

## Known limitations

* The model was trained with 4 input views on indoor scenes (ScanNet++V2).
* The predicted ray directions are unreliable in a thin band at the image border. Recover camera
  intrinsics from the central rays (`infer_gaussians` does this), not from a fit over all rays.
* Colours of the Gaussians are the input pixels; the model is trained for geometry, not appearance.

## License

The code is licensed under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The
MapSplat weights are licensed under CC BY-NC 4.0. Check the licenses of the datasets before use.

## Citation

```bibtex
@article{khurana2026mapsplat,
  title         = {MapSplat: Feed-Forward Geometry Beyond Visible Surfaces},
  author        = {Khurana, Mehar and Keetha, Nikhil and Vuong, Khiem and Schreiber, Marcel and Khurana, Tarasha and Ramanan, Deva},
  journal       = {arXiv preprint arXiv:2612.25145},
  eprint        = {2612.25145},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  year          = {2026},
  note          = {Accepted to 3DV 2027}
}
```

MapSplat builds on [MapAnything](https://github.com/facebookresearch/map-anything); please cite it as well.
