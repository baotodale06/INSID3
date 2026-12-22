"""Gradio comparison of INSID3 (B0) and GL-INSID3 (G4-025)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 512
CASES = json.loads((ROOT / "assets/demo_cases.json").read_text(encoding="utf-8"))


def case_key(case: dict) -> str:
    return f"{case['dataset']}:{case['fold']}:{case['episode_id']}"


def case_label(case: dict) -> str:
    dataset = "COCO" if case["dataset"] == "coco" else "PASCAL-Part"
    return (
        f"{dataset} · Fold {case['fold']} · Episode {case['episode_id']} · "
        f"IoU {case['baseline_iou']:.1%} → {case['g4_iou']:.1%}"
    )


def binary_image(mask) -> Image.Image:
    return Image.fromarray(np.asarray(mask, dtype=bool).astype(np.uint8) * 255)


def resize_mask(mask: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    tensor = torch.from_numpy(np.array(mask) > 0).float()[None, None]
    return F.interpolate(tensor, size=(size, size), mode="nearest")[0, 0] > 0.5


def check_target_mask(mask: Image.Image, case: dict) -> None:
    pixels = int(resize_mask(mask).sum())
    if pixels != case["target_foreground_pixels"]:
        raise ValueError(
            f"Ground-truth foreground differs from the benchmark "
            f"({pixels} vs {case['target_foreground_pixels']} pixels). "
            "Check that the dataset and annotations match the original run."
        )


def load_case_data(case: dict, data_root: Path):
    """Load a logged episode, using the original dataset's binary mask convention."""
    if case["dataset"] == "coco":
        with Image.open(data_root / case["target"]) as image:
            target = image.convert("RGB")
        with Image.open(data_root / case["reference"]) as image:
            reference = image.convert("RGB")
        with Image.open(data_root / case["reference_annotation"]) as annotation:
            mask = binary_image(np.asarray(annotation) == case["mask_label"])
        target_annotation = data_root / case["target_annotation"]
        if target_annotation.is_file():
            with Image.open(target_annotation) as annotation:
                check_target_mask(
                    binary_image(np.asarray(annotation) == case["mask_label"]), case
                )
        return target, reference, mask

    # PASCAL-Part samples objects and parts using NumPy's RNG. Replay the
    # original dataset at seed 0 to preserve its object crops and sampling order.
    from datasets.pascal_part import DatasetPASCALPart

    dataset = DatasetPASCALPart(str(data_root), case["fold"], shot=1)
    previous_state = np.random.get_state()
    try:
        np.random.seed(case["seed"])
        for index in range(case["episode_id"] + 1):
            episode = dataset[index]
    finally:
        np.random.set_state(previous_state)

    if episode["class_id"].item() != case["class_id"]:
        raise ValueError("The replayed class ID differs from the benchmark log.")
    check_target_mask(binary_image(episode["tgt_mask"].numpy()), case)
    return (
        episode["tgt_img"],
        episode["ref_imgs"][0],
        binary_image(episode["ref_masks"][0].numpy()),
    )


def overlay_segmentation(target: Image.Image, prediction: torch.Tensor) -> Image.Image:
    mask = binary_image(prediction.detach().cpu().numpy())
    mask = mask.resize(target.size, Image.Resampling.NEAREST)
    target = target.convert("RGB")
    foreground = Image.blend(target, Image.new("RGB", target.size, (18, 220, 143)), 0.48)
    return Image.composite(foreground, target, mask)


class SegmentationDemo:
    def __init__(self, device: str):
        self.device = device
        self.models = None

    def get_models(self):
        if self.models is None:
            from models import build_insid3

            # Match the full benchmark settings and share the frozen encoder
            # to avoid keeping two DINOv3-Large backbones in GPU memory.
            config = dict(
                model_size="large",
                image_size=IMAGE_SIZE,
                svd_components=500,
                tau=0.6,
                merge_threshold=0.2,
                mask_refiner="bilinear",
                resize_to_orig_size=False,
                device=self.device,
            )
            torch.manual_seed(0)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if self.device.startswith("cuda"):
                if torch.cuda.get_device_properties(self.device).major >= 8:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True

            baseline = build_insid3(**config, experiment="B0").to(self.device).eval()
            improved = build_insid3(
                **config, experiment="G4-025", encoder=baseline.encoder
            ).to(self.device).eval()
            self.models = baseline, improved
        return self.models

    @torch.no_grad()
    def compare(self, target, reference, mask, progress=gr.Progress()):
        if target is None or reference is None or mask is None:
            raise gr.Error("Upload the target, reference and reference mask.")
        if reference.size != mask.size:
            raise gr.Error("The reference and its mask must have the same dimensions.")

        target = target.convert("RGB")
        reference = reference.convert("RGB")
        mask = binary_image(np.asarray(mask.convert("L")) > 0)
        if not resize_mask(mask).any():
            raise gr.Error("The reference mask must contain foreground at 512 × 512.")

        progress(0.05, desc="Loading DINOv3-Large")
        try:
            models = self.get_models()
            predictions = []
            for step, (model, name) in enumerate(zip(models, ("Baseline B0", "G4-025"))):
                progress(0.25 + 0.35 * step, desc=f"Segmenting with {name}")
                torch.manual_seed(0)
                model.reset_state()
                try:
                    model.set_reference(reference, mask)
                    model.set_target(target)
                    predictions.append(overlay_segmentation(target, model.segment()))
                finally:
                    model.reset_state()
        except Exception as exc:
            raise gr.Error(f"Inference failed: {exc}") from exc

        progress(1, desc="Complete")
        return tuple(predictions)


def build_demo(data_root: Path, device: str):
    runner = SegmentationDemo(device)
    cases = {case_key(case): case for case in CASES}

    def load_example(key):
        if key is None:
            raise gr.Error("Choose a benchmark episode first.")
        case = cases[key]
        try:
            target, reference, mask = load_case_data(case, data_root)
        except FileNotFoundError as exc:
            raise gr.Error(f"Dataset file missing: {exc.filename}. Check --data-root.") from exc
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc

        info = (
            f"**Logged benchmark IoU:** B0 {case['baseline_iou']:.2%} · "
            f"G4-025 {case['g4_iou']:.2%} · "
            f"Δ {(case['g4_iou'] - case['baseline_iou']) * 100:+.2f} pp"
        )
        return target, reference, mask, None, None, info

    with gr.Blocks(title="INSID3 | Global-local comparison", analytics_enabled=False) as demo:
        gr.Markdown(
            "# INSID3 · In-context segmentation\n"
            "Give the models a reference image and binary mask, then compare how they "
            "segment the same target. Green highlights the predicted foreground."
        )
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Inputs")
                target = gr.Image(
                    label="Target", type="pil", format="png", height=260,
                    value=str(ROOT / "assets/target_cat_image.jpg"), sources=["upload"],
                )
                with gr.Row():
                    reference = gr.Image(
                        label="Reference", type="pil", format="png", height=220,
                        value=str(ROOT / "assets/ref_cat_image.jpg"), sources=["upload"],
                    )
                    mask = gr.Image(
                        label="Reference mask", type="pil", image_mode="L",
                        format="png", height=220, sources=["upload"],
                        value=str(ROOT / "assets/ref_cat_mask.png"),
                    )
                gr.Markdown("Mask: black background (0), white foreground (255 or 1).")
                run = gr.Button("Segment with both models", variant="primary")
                with gr.Accordion("Benchmark cases improved by G4-025", open=False):
                    choices = [(case_label(case), key) for key, case in cases.items()]
                    case_choice = gr.Dropdown(choices=choices, label="Episode")
                    load_button = gr.Button("Load episode")
                    case_info = gr.Markdown(
                        "Requires original COCO or PASCAL-Part files in the configured data root."
                    )
            with gr.Column(scale=2):
                gr.Markdown("### Segmentation results")
                with gr.Row():
                    baseline_output = gr.Image(
                        label="Baseline · B0", type="pil", format="png",
                        interactive=False, height=480,
                    )
                    improved_output = gr.Image(
                        label="Global-local · G4-025", type="pil", format="png",
                        interactive=False, height=480,
                    )
                gr.Markdown(
                    "DINOv3-Large · 512 × 512 inference · one-shot · CRF off  \n"
                    "Both outputs use the original target image size."
                )

        run.click(
            runner.compare,
            inputs=[target, reference, mask],
            outputs=[baseline_output, improved_output],
            concurrency_limit=1,
            concurrency_id="segmentation",
        )
        load_button.click(
            load_example,
            inputs=[case_choice],
            outputs=[target, reference, mask, baseline_output, improved_output, case_info],
            concurrency_limit=1,
            concurrency_id="segmentation",
        )
        for image in (target, reference, mask):
            image.upload(
                lambda: (None, None, ""),
                outputs=[baseline_output, improved_output, case_info],
                queue=False,
            )
    return demo.queue(default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--export-case", choices=[case_key(case) for case in CASES],
        help="Export the three input images for an episode instead of launching the web app.",
    )
    parser.add_argument("--export-dir", type=Path, default=ROOT / "output/demo_cases")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    export_dir = args.export_dir.resolve()
    os.chdir(ROOT)

    if args.export_case:
        case = next(case for case in CASES if case_key(case) == args.export_case)
        images = load_case_data(case, data_root)
        destination = export_dir / case_key(case).replace(":", "-")
        destination.mkdir(parents=True, exist_ok=True)
        for image, name in zip(images, ("target.png", "reference.png", "ref_mask.png")):
            image.save(destination / name)
        print(f"Exported {case_label(case)} to {destination}")
        return

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu.")
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
    build_demo(data_root, device).launch(
        server_name=args.host,
        server_port=args.port,
        theme=theme,
        show_error=True,
        share=False,
    )


if __name__ == "__main__":
    main()
