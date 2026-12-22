fold="${FOLD:-0}"
data_root="${DATA_ROOT:-data}"

for exp in B0 B1 M2 M4 M8; do
    python inference_segmentation.py \
        --dataset coco --data-root "$data_root" --fold "$fold" \
        --image-size 512 --shots 1 --seed 42 \
        --experiment "$exp" --exp-name "coco-fold${fold}-$exp" || exit $?
done
