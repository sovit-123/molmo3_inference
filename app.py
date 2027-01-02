"""Local Gradio interface for Molmo 3 image inference."""

import gc
import json
from datetime import datetime

import gradio as gr
import torch

from utils import (
    BF16_WEIGHT_BYTES,
    DEFAULT_GPU_GIB,
    OUTPUTS_DIR,
    ROOT,
    generate,
    gpu_memory_bytes,
    load_model,
    overlay_points,
    overlay_segmentation,
    save_binary_mask,
)

MAX_NEW_TOKENS = 2048


def _infer_image(image, prompt, processor, model):
    image = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    answer, elements, _ = generate(
        model,
        processor,
        messages,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    return image, prompt, answer, elements


def _save_run(prompt, answer, overlay, filename):
    run_dir = OUTPUTS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    overlay.save(run_dir / filename)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (run_dir / "response.txt").write_text(answer, encoding="utf-8")
    return run_dir


def segment_image(
    image,
    prompt,
    alpha,
    outline,
    draw_labels,
    processor,
    model,
):
    """Save a timestamped run and return the overlay and model response."""
    image, prompt, answer, elements = _infer_image(image, prompt, processor, model)
    has_masks = any(
        element.get("masks") is not None and len(element["masks"]) > 0
        for element in elements
    )
    if not has_masks:
        gr.Warning(
            "The model returned no segmentation masks. "
            "Try a different or more specific prompt."
        )

    overlay = overlay_segmentation(
        image,
        elements,
        processor,
        alpha=alpha,
        outline=outline,
        draw_labels=draw_labels,
        show_mask=False,
    )
    run_dir = _save_run(prompt, answer, overlay, "molmo3_seg_image.png")
    save_binary_mask(image, elements, "image", output_dir=run_dir)
    return overlay, answer


def point_image(image, prompt, draw_labels, processor, model):
    """Save a point overlay and the corresponding original-image coordinates."""
    image, prompt, answer, elements = _infer_image(image, prompt, processor, model)
    overlay, points = overlay_points(image, elements, draw_labels=draw_labels)
    if not points:
        gr.Warning("No 2D points returned. Try a prompt such as 'Point to the cat.'")

    run_dir = _save_run(prompt, answer, overlay, "molmo3_point_image.png")
    (run_dir / "points.json").write_text(
        json.dumps(points, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return overlay, points, answer


def create_app():
    """Share one lazily loaded model across both serialized inference events."""
    capacity = gpu_memory_bytes()
    capacity_gib = capacity / 2**30
    max_gib = int(capacity_gib * 2) / 2
    fits_on_gpu = capacity >= BF16_WEIGHT_BYTES
    loaded = None
    loaded_budget = None

    def predict(task, gpu_gib, full_gpu, image, prompt, *options):
        nonlocal loaded, loaded_budget
        if image is None:
            raise gr.Error("Please upload an image.")
        prompt = (prompt or "").strip()
        if not prompt:
            raise gr.Error("Please enter a prompt.")

        budget = None if full_gpu else gpu_gib
        if full_gpu and not fits_on_gpu:
            raise gr.Error("The model won't fit on this GPU. Uncheck full GPU loading.")

        try:
            if loaded is None or budget != loaded_budget:
                # Release old weights and Accelerate hooks, including after a failed run.
                loaded = None
                gc.collect()
                torch.cuda.empty_cache()
                placement = "entirely on GPU 0" if full_gpu else f"with a {budget:g} GiB GPU budget"
                gr.Info(f"Loading Molmo 3 {placement}…")
                loaded = load_model(budget, int4=load_int4.value)
                loaded_budget = budget
            return task(image, prompt, *options, *loaded)
        except torch.cuda.OutOfMemoryError:
            loaded = None
        raise gr.Error(
            "GPU memory ran out. Disable full GPU loading and lower the GPU budget."
        )

    def predict_segmentation(image, prompt, alpha, outline, draw_labels, gpu_gib, full_gpu):
        return predict(
            segment_image, gpu_gib, full_gpu, image, prompt, alpha, outline, draw_labels
        )

    def predict_points(image, prompt, draw_labels, gpu_gib, full_gpu):
        return predict(point_image, gpu_gib, full_gpu, image, prompt, draw_labels)

    with gr.Blocks(title="Molmo 3 Inference") as demo:
        gr.Markdown(
            "# Molmo 3 Inference\n\n"
            "Upload an image and enter a complete prompt for `allenai/Molmo3-4B`."
        )

        with gr.Row():
            gpu_limit = gr.Slider(
                label="GPU memory for model weights (GiB)",
                minimum=1,
                maximum=max_gib,
                step=0.5,
                value=min(DEFAULT_GPU_GIB, max_gib),
                interactive=True,
                info="Remaining layers use CPU memory. Leave VRAM free for inference.",
            )
            full_gpu = gr.Checkbox(
                label="Load entire model on GPU",
                value=False,
                interactive=fits_on_gpu,
                info=(
                    f"GPU 0 has {capacity_gib:.1f} GiB. "
                    f"Requires {BF16_WEIGHT_BYTES / 2**30:.1f} GiB for weights "
                    "plus extra memory for inference."
                ),
            )
        full_gpu.change(
            lambda enabled: gr.update(interactive=not enabled),
            inputs=full_gpu,
            outputs=gpu_limit,
            queue=False,
            api_visibility="private",
        )
        with gr.Row():
            load_int4 = gr.Checkbox(
                label="Load model weights in 4-bit precision",
                value=True,
                interactive=True,
                info="Reduces GPU memory usage and speeds up inference.",
            )
        gr.Markdown("Both tabs use these settings. Changes reload the model on the next run.")

        with gr.Tab("Segmentation"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(
                        label="Input image",
                        type="pil",
                    )
                    prompt_input = gr.Textbox(
                        label="Segmentation prompt",
                        placeholder="For example: Segment the cat.",
                        value="Segment the cat.",
                        lines=2,
                    )

                    with gr.Accordion("Visualization options", open=False):
                        alpha_input = gr.Slider(
                            label="Mask opacity",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.5,
                        )
                        outline_input = gr.Checkbox(
                            label="Draw mask outlines",
                            value=True,
                        )
                        labels_input = gr.Checkbox(
                            label="Draw category labels",
                            value=True,
                        )

                    submit_button = gr.Button(
                        "Segment Image",
                        variant="primary",
                    )

                with gr.Column():
                    image_output = gr.Image(
                        label="Segmentation overlay",
                        type="pil",
                        interactive=False,
                    )
                    response_output = gr.Textbox(
                        label="Raw model response",
                        lines=4,
                        interactive=False,
                    )

            inputs = [
                image_input,
                prompt_input,
                alpha_input,
                outline_input,
                labels_input,
            ]
            outputs = [image_output, response_output]

            submit_button.click(
                fn=predict_segmentation,
                inputs=[*inputs, gpu_limit, full_gpu],
                outputs=outputs,
                concurrency_id="molmo3",
                concurrency_limit=1,
            )

            gr.Examples(
                examples=[
                    [
                        str(ROOT / "input" / "cat.jpg"),
                        "Segment the cat.",
                        0.5,
                        True,
                        True,
                    ],
                    [
                        str(ROOT / "input" / "coffee.jpg"),
                        "Segment all the spoons.",
                        0.5,
                        True,
                        True,
                    ],
                    [
                        str(ROOT / "input" / "living_room.jpg"),
                        "Segment the chairs and sofa.",
                        0.5,
                        True,
                        True,
                    ],
                ],
                inputs=inputs,
                label="Example inputs (click to load, then click Segment Image)",
            )

        with gr.Tab("Pointing"):
            with gr.Row():
                with gr.Column():
                    point_input = gr.Image(label="Input image", type="pil")
                    point_prompt = gr.Textbox(
                        label="Pointing prompt",
                        value="Point to the cat.",
                        lines=2,
                    )
                    point_labels = gr.Checkbox(label="Draw point labels", value=True)
                    point_button = gr.Button("Point to Objects", variant="primary")

                with gr.Column():
                    point_output = gr.Image(label="Pointing overlay", interactive=False)
                    coordinates = gr.JSON(label="Point coordinates (pixels)")
                    point_response = gr.Textbox(
                        label="Raw model response", lines=4, interactive=False
                    )

            point_button.click(
                fn=predict_points,
                inputs=[point_input, point_prompt, point_labels, gpu_limit, full_gpu],
                outputs=[point_output, coordinates, point_response],
                concurrency_id="molmo3",
                concurrency_limit=1,
            )
            gr.Examples(
                examples=[
                    [str(ROOT / "input" / "cat.jpg"), "Point to the cat."],
                    [str(ROOT / "input" / "coffee.jpg"), "Point to the spoon on the left."],
                    [str(ROOT / "input" / "living_room.jpg"), "Point to all the chairs."],
                ],
                inputs=[point_input, point_prompt],
                label="Example inputs (click to load, then click Point to Objects)",
            )

    return demo


def main():
    """Launch the local Gradio server."""
    demo = create_app()
    demo.queue(default_concurrency_limit=1).launch(share=False)


if __name__ == "__main__":
    main()
