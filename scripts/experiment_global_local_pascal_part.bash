#!/usr/bin/env bash

set -o pipefail

folds="${FOLDS:-${FOLD:-0 1 2 3}}"
data_root="${DATA_ROOT:-data}"
image_size="${IMAGE_SIZE:-512}"
seed="${SEED:-0}"
output_dir="${OUTPUT_DIR:-output/global_local_insid/pascal-part-full-${image_size}-crf-off}"

for fold in $folds; do
    case "$fold" in
        0|1|2|3) ;;
        *) echo "Invalid PASCAL-Part fold: $fold (expected 0, 1, 2 or 3)" >&2; exit 1 ;;
    esac
done

mkdir -p "$output_dir" || exit $?
summary_file="$output_dir/summary-$(date +%Y%m%d_%H%M%S)-seed${seed}.txt"
run_log="$(mktemp)" || exit $?
trap 'rm -f "$run_log"' EXIT

for exp in ${EXPERIMENTS:-B0 M4 G4-100 G4-025 G4-050 G4-075}; do
    scores=()
    for fold in $folds; do
        python -u inference_segmentation.py \
            --dataset pascal_part --data-root "$data_root" --fold "$fold" \
            --model-size large --image-size "$image_size" --shots 1 --seed "$seed" \
            --svd-comps 500 --tau 0.6 --merge-thresh 0.2 \
            --output-dir "$output_dir" --experiment "$exp" \
            --exp-name "pascal-part-fold${fold}-${exp}-${image_size}-bilinear-seed${seed}" \
            | tee "$run_log" || exit $?

        score="$(awk '/^mIoU = / { score = $3 } END { if (score == "") exit 1; print score }' "$run_log")" || exit $?
        scores+=("$score")
        printf '%s fold %s mIoU = %s\n' "$exp" "$fold" "$score" | tee -a "$summary_file" || exit $?
    done

    mean="$(printf '%s\n' "${scores[@]}" | awk '{ sum += $1 } END { printf "%.2f", sum / NR }')" || exit $?
    printf '%s mean mIoU across folds (%s) = %s\n\n' "$exp" "$folds" "$mean" | tee -a "$summary_file" || exit $?
done
