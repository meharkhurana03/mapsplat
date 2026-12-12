# Implementation details

This page states what the released code does, with the file that does it. Where the paper's text
and the code differ, the code (which produced the checkpoint and Table 1) is described.

## Model

MapSplat is MapAnything-V1.1 (DINOv2 ViT-G encoder, 16-layer alternating-attention transformer,
DPT dense head, pose head, metric scale head) with Gaussian channels added to the DPT regressor
(`configs/model/mapsplat.yaml`).

* The DPT regressor has a second output convolution (`conv3`, in parallel to the original `conv2`,
  sharing `conv1`) that predicts per pixel: scale (3), opacity (1), rotation (4). The original branch
  still predicts ray direction (3), depth along the ray (1), confidence and mask
  (`mapanything/models/mapanything/gaussian_head.py`).
* Gaussian center = predicted point `pts3d` = metric scale x (R_i d r + t_i) in the frame of the first
  input camera (`mapanything/models/mapanything/model.py`).
* Gaussian scale = 1e-3 x softplus(s) x depth along the ray, clamped to [1e-6, 0.3]
  (`GaussianScaleAdaptor` + `mapanything/utils/gaussian_render.py:merge_view_gaussians`).
* Opacity: sigmoid. Rotation: L2-normalized quaternion,
  consumed by gsplat in (w, x, y, z) order.
* The Gaussians are not constrained to their pixel rays. After training, the predicted ray directions
  of a thin band of border pixels point away from the camera (0.3% of the pixels of a ScanNet++
  view have z <= 0): their Gaussians are placed outside the input frustum. Camera intrinsics should
  therefore not be fitted to all ray directions of MapSplat; `mapanything/utils/gaussian_inference.py` uses the rays
  at the image center and quarter points, which recover the ground-truth focal length to ~1%.

## Training (`configs/train_mapsplat.yaml`)

| | |
|---|---|
| Initialization | MapAnything-V1.1 (HF `facebook/map-anything`); Gaussian channels randomly initialized |
| Data | ScanNet++V2 train split, the original 881-scene list of the MapAnything metadata, 10,000 sets per epoch |
| Set | 8 views at 518 x 336: 4 input views from a covisibility random walk (threshold 0.8) + one 1-hop covisible neighbour of each input view |
| Rendering | Gaussians of the 4 input views, rendered with ground-truth cameras at all 8 views (N = 4 input + K = 4 novel), no alignment |
| Batch | 8 sets per GPU x 4 GPUs = 32 sets per iteration |
| Schedule | 30 epochs x 312 iterations = 9,360 iterations; linear warmup for 3 epochs, then half-cycle cosine decay |
| Learning rates | Gaussian conv branch 5e-5 -> 2e-5; DPT feature head, DPT regressor, pose head, scale head 1e-6 -> 1e-7; everything else (encoder, alternating-attention transformer, geometric input encoders) 0 |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.05 (not on biases / norms), gradient clipping at norm 1, bf16 autocast |

**Loss** (`mapanything/train/losses.py:DepthOnlyLoss`), for every rendered view (depth along the
ray, gsplat `RGB+D` mode, i.e. the alpha-composited depth, not divided by the accumulated alpha) on
pixels with ground-truth depth:

1. Rendered and ground-truth depths are each divided by a normalization factor. The factor is
   computed per image row: it is the mean valid depth of that row over all rendered views of the
   batch. (`invalid_to_zeros` counts valid pixels along the first axis of the unbatched (H, W, 1)
   maps.) The loss is therefore invariant to an independent rescaling of each row of the
   prediction (`tests/test_depth_render_loss.py`); in particular it does not supervise absolute (metric) scale.
   The evaluation aligns scale per set (below).
2. f(x) = x / |x| log(1 + |x|).
3. Robust loss (Barron, alpha = 0.5, c = 0.25), mean over valid pixels, mean over views.
4. \+ 0.04 x multi-scale (4 scales) gradient-matching loss on the same quantities.
5. The total is multiplied by 2 / 8 (MapAnything's per-view loss scaling).

### Properties of the run that produced the released model

An audit of the training code after the paper was written found the following. They describe the
released model; none of them affects inference or evaluation. The switches named below exist so
that a new training run can differ; they are off in `configs/train_params/mapsplat_paper.yaml`.

* **Sets per epoch.** The training split uses a fixed seed (42), so the 10,000 sets of an epoch
  are the same sets in every epoch (10,572 distinct sets over the 30 epochs). `seed=None` for the
  training split draws new sets every epoch.
* **Target cameras.** The matrices of the target cameras were computed inside the autocast region
  (bfloat16). Over one epoch this displaces the target cameras by 1.1 cm on average (95th
  percentile 2.6 cm, maximum 15 cm; larger for scenes far from the world origin).
  `train_params.exact_target_cameras=true` computes them in float64.
* **Loss normalization.** Per image row, as described under "Loss" above.
* **Parameters with learning rate 0.** The multi-view transformer was not updated but stayed in
  the optimizer, so its gradients were computed and counted in the clipping norm (below 0.05% of
  its square). `train_params.freeze_params_with_zero_lr=true` freezes it: same loss and same
  gradients of the trained parameters, about 30% less time per step.

## Evaluation (`configs/novel_view_depth_benchmark.yaml`, `configs/dataset/mapsplat_benchmark_518_*.yaml`)

| | ScanNet++V2 | TartanAirV2-WB | ETH3D |
|---|---|---|---|
| Split | val (38 scenes) | test, 4 scenes (all but OldScandinavia) | test |
| Sets | 300 | 50 | 130 |
| Resolution | 518 x 336 | 518 x 518 | 518 x 336 |
| Input-view random walk threshold | 0.8 | 0.7 | 0.18 |
| Novel-view covisibility threshold | 0.8 | 0.7 | 0.18 |
| Novel-view covisibility direction | symmetric | symmetric | candidate_to_input |

* Each set: 4 input views (random walk on the precomputed covisibility graph) and 4 novel views drawn
  uniformly among the non-input views whose normalized max-over-input covisibility reaches the
  threshold (`mapanything/datasets/base/novel_view_sampling.py`). Scenes without 4 such views are
  replaced (up to 32 times).
* Gaussians are aligned to the ground truth by a single median-based scale
  (`compute_scale_from_pointclouds`), estimated from depth rendered at the input views (pixels with
  alpha > 0.5) against ground-truth points; pointmap baselines use their predicted points.
* Rendered depth along the ray is scored on every pixel with ground-truth depth; unrendered pixels
  count as relative error 1 and as outliers. abs_rel and inlier@1.03 are averaged per view, per scene,
  over scenes, and over datasets.
* Baselines without a Gaussian head (MapAnything-V1.1): one isotropic Gaussian per predicted point,
  sigma = clamp(1e-3 x depth along the ray, 1e-6, 0.3), opacity 0.9.

## Covisible / non-covisible split (`mapanything/eval/covisibility.py`)

Table 1 uses `frustum`. It is occlusion-blind: a novel-view pixel whose 3D point lies inside an
input frustum but behind a surface counts as covisible. `depth_assoc` adds a ground-truth depth
test, but it counts pixels as non-covisible when the input views simply have no ground-truth depth
there. On ETH3D (sparse laser scans, about 27% of input pixels valid) these pixels are 26.6% of the
novel-view pixels. `depth_assoc_strict` separates them into an `ambiguous` bucket. Its covisible set
equals `depth_assoc`'s, and its non-covisible set contains only pixels that lie outside every input
frustum or behind valid input geometry. All three splits are computed from the same renders with
`covis_mode=frustum extra_covis_modes=[depth_assoc,depth_assoc_strict]`.
