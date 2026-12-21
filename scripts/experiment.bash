for exp in B0 B1 M2 M4 M8; do
    python inference_segmentation.py \
        --dataset suim --image-size 512 --shots 1 \
        --seed 42 --experiment "$exp" --exp-name "suim-$exp"
done