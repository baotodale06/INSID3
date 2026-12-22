#!/usr/bin/env bash

fold="${FOLD:--1}"
data_root="${DATA_ROOT:-data}"
image_size="${IMAGE_SIZE:-512}"
seed="${SEED:-42}"
output_dir="${OUTPUT_DIR:-output}"

for exp in ${EXPERIMENTS:-B0 M4 G4-100 G4-025 G4-050 G4-075}; do
    python inference_segmentation.py \
        --dataset coco --data-root "$data_root" --fold "$fold" \
        --image-size "$image_size" --shots 1 --seed "$seed" \
        --output-dir "$output_dir" --experiment "$exp" \
        --exp-name "coco-fold${fold}-${exp}-${image_size}-seed${seed}" || exit $?
done
