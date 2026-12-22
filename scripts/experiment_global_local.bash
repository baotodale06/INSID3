#!/usr/bin/env bash

fold="${FOLD:--1}"
data_root="${DATA_ROOT:-data}"
image_size="${IMAGE_SIZE:-1024}"
crf_size="${CRF_SIZE:-$image_size}"
seed="${SEED:-42}"
output_dir="${OUTPUT_DIR:-output/global_local_insid/coco-fold-1-full-setting}"

for exp in ${EXPERIMENTS:-B0 M4 G4-100 G4-025 G4-050 G4-075}; do
    python inference_segmentation.py \
        --dataset coco --data-root "$data_root" --fold "$fold" \
        --model-size large --image-size "$image_size" --shots 1 --seed "$seed" \
        --svd-comps 500 --tau 0.6 --merge-thresh 0.2 \
        --crf-mask-refinement --crf-size "$crf_size" \
        --output-dir "$output_dir" --experiment "$exp" \
        --exp-name "coco-fold${fold}-${exp}-${image_size}-crf${crf_size}-seed${seed}" || exit $?
done
