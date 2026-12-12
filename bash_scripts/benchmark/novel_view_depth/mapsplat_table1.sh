#!/bin/bash
# Copyright (c) MapSplat authors.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Novel-view depth evaluation of MapSplat paper Table 1 on one dataset.
#
#   bash bash_scripts/benchmark/novel_view_depth/mapsplat_table1.sh <mapsplat|mapanything> <snpp|tav2|eth3d> [hydra overrides]
#   CKPT=/path/to/other_mapsplat.pth NAME=mapsplat_k0 bash bash_scripts/benchmark/novel_view_depth/mapsplat_table1.sh mapsplat snpp
#
# Environment:
#   MAPSPLAT_DATA_ROOT          directory with scannetppv2/, tav2_wb/, eth3d/ in WAI format
#   MAPSPLAT_METADATA_DIR       MapAnything dataset metadata directory
#   MAPSPLAT_TAV2_METADATA_DIR  (optional) metadata directory whose test/tav2_wb_scene_list_test.npy lists the
#                               TartanAirV2-WB test scenes to evaluate (see the README)
#   MAPSPLAT_CKPT_DIR           directory with mapsplat.pth and facebook_map-anything.pth (default: checkpoints/)
#   MAPSPLAT_OUTPUT_DIR         output directory (default: outputs/)
# The batch sizes are those of the paper runs; the results depend on them only through floating-point rounding.
set -eu
METHOD=${1:?mapsplat|mapanything}
DATASET=${2:?snpp|tav2|eth3d}
shift 2
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
CKPT_DIR=${MAPSPLAT_CKPT_DIR:-$REPO/checkpoints}

case "$METHOD" in
  mapsplat)    MODEL_ARGS=(gaussian_method=mapsplat model=mapsplat "model.pretrained=${CKPT:-$CKPT_DIR/mapsplat.pth}")
               case "$DATASET" in snpp) BATCH=1 ;; tav2) BATCH=1 ;; eth3d) BATCH=4 ;; esac ;;
  mapanything) MODEL_ARGS=(gaussian_method=pointmap model=mapanything "model.pretrained=${CKPT:-$CKPT_DIR/facebook_map-anything.pth}")
               case "$DATASET" in snpp) BATCH=2 ;; tav2) BATCH=1 ;; eth3d) BATCH=2 ;; esac ;;
  *) echo "unknown method $METHOD"; exit 1 ;;
esac
DS_ARGS=()
if [ "$DATASET" = "tav2" ] && [ -n "${MAPSPLAT_TAV2_METADATA_DIR:-}" ]; then
  DS_ARGS=("dataset.tav2_wb_wai.test.dataset_metadata_dir=$MAPSPLAT_TAV2_METADATA_DIR")
fi

OUT=${MAPSPLAT_OUTPUT_DIR:-$REPO/outputs}/novel_view_depth_benchmark/${NAME:-$METHOD}_${DATASET}
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
python "$REPO/benchmarking/novel_view_depth/benchmark.py" machine=default \
  "machine.root_data_dir=$MAPSPLAT_DATA_ROOT" "machine.mapanything_dataset_metadata_dir=$MAPSPLAT_METADATA_DIR" \
  "machine.root_pretrained_checkpoints_dir=$CKPT_DIR" "machine.root_experiments_dir=${MAPSPLAT_OUTPUT_DIR:-$REPO/outputs}" \
  "dataset=mapsplat_benchmark_518_$DATASET" batch_size=$BATCH \
  "${MODEL_ARGS[@]}" "${DS_ARGS[@]}" \
  covis_mode=frustum "extra_covis_modes=[depth_assoc,depth_assoc_strict]" \
  "hydra.run.dir=$OUT" "$@"
