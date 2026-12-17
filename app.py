"""Gradio interface for image segmentation with Molmo 3."""

from datetime import datetime

import gradio as gr

from utils import OUTPUTS_DIR, ROOT, generate, load_model, overlay_segmentation, save_binary_mask

MAX_NEW_TOKENS = 128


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
    if image is None:
        raise gr.Error("Please upload an image.")

    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please enter a segmentation prompt.")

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
    run_dir = OUTPUTS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    overlay.save(run_dir / "molmo3_seg_image.png")
    save_binary_mask(image, elements, "image", output_dir=run_dir)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (run_dir / "response.txt").write_text(answer, encoding="utf-8")
    return overlay, answer


def create_app(processor, model):
    """Build the Gradio app around an already loaded processor and model."""

    def predict(image, prompt, alpha, outline, draw_labels):
        return segment_image(
            image,
            prompt,
            alpha,
            outline,
            draw_labels,
            processor,
            model,
        )

    with gr.Blocks(title="Molmo 3 Image Segmentation") as demo:
        gr.Markdown(
            "# Molmo 3 Image Segmentation\n\n"
            "Upload an image and describe what you want to segment using a "
            "natural-language prompt. The app uses `allenai/Molmo3-4B` and "
            "displays the predicted masks over the original image."
        )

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
            fn=predict,
            inputs=inputs,
            outputs=outputs,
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

    return demo


def main():
    """Load Molmo once and launch the local Gradio server."""
    processor, model = load_model()
    demo = create_app(processor, model)
    demo.queue(default_concurrency_limit=1).launch(share=False)


if __name__ == "__main__":
    main()
