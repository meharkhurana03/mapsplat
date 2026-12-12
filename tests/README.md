# Tests

Two kinds of tests live here.

**Unit tests** (CPU, no data or checkpoints): the covisibility definitions, the completion-aware
depth metrics and their aggregation, and the training loss.

```bash
pytest tests/test_gaussian_head.py tests/test_novel_view_sampling.py tests/test_depth_render_loss.py tests/test_novel_view_depth_eval.py
```

**Non-divergence tests** check that this repository reproduces, numerically, the research code that
trained and evaluated the paper checkpoint. They compare against reference dumps that are produced by
running the *original* code (not this repository) with the scripts in `tests/reference/`:

| Reference script | Original code | What is dumped | Test |
|---|---|---|---|
| `dump_reference_train.py` | the research code that trained the released checkpoint | a ScanNet++ training batch, per-view model outputs (fp32 and bf16), one full training step: loss, loss terms, rendered depths, head gradients | `test_non_divergence_model.py` |
| `dump_reference_datasets.py --which train` | `fd2d543` | views, images, depths, poses of the training sampler (881-scene list, seed 42) | `test_non_divergence_datasets.py` |
| `dump_reference_datasets.py --which snpp/tav2/eth3d` | the evaluation code of Table 1 | the same for the three evaluation samplers | `test_non_divergence_datasets.py` |
| `dump_reference_eval.py` | the evaluation code of Table 1  | rendered depth / RGB of MapSplat and of the MapAnything-V1.1 baseline at 8 targets per set, frustum and depth-association covisibility masks | `test_non_divergence_eval.py` |

The dumps are written to `tests/_artifacts/` (or `$MAPSPLAT_TEST_ARTIFACTS`); tests whose dump is
missing are skipped. Tolerances: model outputs 1e-6 (bit-identical in practice on a given GPU),
rendered depth and RGB 1e-4, loss 1e-6 relative, gradients 1e-3 relative (gsplat accumulates
gradients with atomics), sampled views / images / masks exactly.

TF32 matmuls are enabled by `mapanything/models/mapanything/model.py` at import, as during training
and evaluation; the reference dumps are produced the same way. Disabling TF32 in only one of the two
runs changes the model outputs by up to ~1e-2.

`compare_with_paper.py` compares the `per_dataset_results.json` of a full benchmark run with the
paper's evaluation output; all depth metrics of Table 1 (MapSplat and MapAnything-V1.1, three
datasets) agree to within 1e-8.

Environment variables used by the non-divergence tests and the reference scripts:

| Variable | Meaning |
|---|---|
| `MAPSPLAT_DATA_ROOT`, `MAPSPLAT_METADATA_DIR` | datasets and metadata (as for the benchmark) |
| `MAPSPLAT_METADATA_881` | metadata directory whose ScanNet++V2 train list is the original 881-scene list |
| `MAPSPLAT_TAV2_METADATA_DIR` | metadata directory listing the 4 TartanAirV2-WB test scenes |
| `MAPSPLAT_PAPER_CKPT`, `MAPANYTHING_V11_CKPT` | paper checkpoint and MapAnything-V1.1 checkpoint (default: `checkpoints/`) |
| `MAPSPLAT_TEST_ARTIFACTS` | location of the reference dumps (default: `tests/_artifacts/`) |

```bash
# needs a GPU, the datasets, the checkpoints and the reference dumps
pytest tests/
```
