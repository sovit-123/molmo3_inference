"""Shared model loading, generation, JSON output, and annotation helpers."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODEL_ID = "allenai/Molmo3-4B"
MODEL_REVISION = "820a65da1a4174c20f04a7dbbea1c6ccccd8451a"
DEFAULT_GPU_GIB = 6
# Parameter count from this revision's checkpoint, at two bytes per BF16 weight.
BF16_WEIGHT_BYTES = 4_876_182_016 * 2
OUTPUTS_DIR = ROOT / "outputs"

# A diverse 20-color palette (one distinct color per object category) used when
# overlaying segmentation masks on top of the source image.
PALETTE_20 = [
    (230, 25, 75),    # red
    (60, 180, 75),    # green
    (255, 225, 25),   # yellow
    (0, 130, 200),    # blue
    (245, 130, 48),   # orange
    (145, 30, 180),   # purple
    (70, 240, 240),   # cyan
    (240, 50, 230),   # magenta
    (210, 245, 60),   # lime
    (250, 190, 190),  # pink
    (0, 128, 128),    # teal
    (230, 190, 255),  # lavender
    (170, 110, 40),   # brown
    (255, 250, 200),  # beige
    (128, 0, 0),      # maroon
    (170, 255, 195),  # mint
    (128, 128, 0),    # olive
    (255, 215, 180),  # apricot
    (0, 0, 128),      # navy
    (255, 0, 43),  # saturated red
]


def gpu_memory_bytes():
    """Return the capacity of the CUDA device used for inference."""
    if not torch.cuda.is_available():
        raise RuntimeError("These examples require a CUDA GPU.")
    return torch.cuda.get_device_properties(0).total_memory


def load_model(gpu_memory_gib: float | None = DEFAULT_GPU_GIB, int4: bool = False):
    """Load BF16 weights with a GPU budget, or put all weights on GPU 0 for None.
       If int4 is True, load the model in 4-bit precision (experimental).
    """
    if int4:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_skip_modules=[
                "model.vision_tower",
                "model.patch_position_embedding",
                "model.multi_modal_projector",
                "model.grounding_subpatch_proj",
                "model.grounding_embed",
                "model.grounding",
                "model.grounding_point_decoder",
                "model.grounding_mask_decoder",
                "lm_head",
            ],
        )
        placement = {"device_map": {"": 0}, "quantization_config": bnb_config}

        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            revision=MODEL_REVISION,
            dtype=torch.bfloat16,
            **placement,
        ).eval()
        processor = AutoProcessor.from_pretrained(
            MODEL_ID, trust_remote_code=True, revision=MODEL_REVISION
        )
        return processor, model
    else:
        capacity = gpu_memory_bytes()
        if gpu_memory_gib is None:
            if capacity < BF16_WEIGHT_BYTES:
                raise ValueError(
                    f"GPU 0 has {capacity / 2**30:.1f} GiB. The BF16 weights alone need "
                    f"{BF16_WEIGHT_BYTES / 2**30:.1f} GiB. Use CPU offload instead."
                )
            placement = {"device_map": {"": 0}}
        else:
            if not 0 < gpu_memory_gib <= capacity / 2**30:
                raise ValueError("GPU budget must be positive and fit in GPU 0's memory.")
            placement = {
                "device_map": "auto",
                "max_memory": {0: int(gpu_memory_gib * 2**30), "cpu": "12GiB"},
            }

        processor = AutoProcessor.from_pretrained(
            MODEL_ID, trust_remote_code=True, revision=MODEL_REVISION
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            revision=MODEL_REVISION,
            **placement,
        ).eval()
        return processor, model


def generate(
    model, 
    processor, 
    messages, 
    max_new_tokens=512
):
    """Run one chat and decode the answer, including its points and masks."""
    inputs = processor.apply_chat_template(
        messages, 
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"return_metadata": True}
    ).to(model.device)

    video_metadata = inputs.pop("video_metadata", None)

    out = model.generate(
        **inputs, 
        max_new_tokens=max_new_tokens, 
        do_sample=False,
        return_dict_in_generate=True
    )

    ids = out.sequences[:, inputs["input_ids"].shape[1]:]

    if video_metadata:
        sizes = [(video.height, video.width) for video in video_metadata]
    else:
        sizes = [(part["image"].height, part["image"].width) for message in messages
                 if isinstance(message["content"], list)
                 for part in message["content"] if part["type"] == "image"]
    elements = processor.post_process_grounding(
        ids, out.grounding, inputs, target_sizes=[sizes], video_metadata=video_metadata)[0]
    reply = processor.parse_response(ids[0], prefix=inputs["input_ids"][0], grounding=out.grounding[0])
    return processor.decode(ids[0], skip_special_tokens=True), elements, reply


def category_color(category):
    """Return a stable palette color for a category name.

    The same category always maps to the same color across images so masks can
    be compared between runs.
    """
    if category is None:
        category = "object"
    # Stable, Python-independent hash so colors do not change between runs.
    digest = 0
    for ch in str(category).strip().lower():
        digest = (digest * 131 + ord(ch)) & 0xFFFFFFFF
    return PALETTE_20[digest % len(PALETTE_20)]


def overlay_points(image, elements, draw_labels=True):
    """Draw single-image 2D points and return JSON-ready pixel coordinates."""
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    radius = max(5, min(image.size) // 80)
    font = ImageFont.load_default(size=max(14, radius * 2))
    records = []

    for element in elements:
        if element.get("type") != "points":
            continue
        label = element.get("label") or "object"
        color = category_color(label)
        # post_process_grounding already scales points to the original image.
        for x, y in element["points"].tolist():
            index = len(records) + 1
            records.append({"id": index, "label": label, "x": x, "y": y})
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color, outline="white", width=2,
            )
            if draw_labels:
                text = f"{index}. {label}"
                left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
                tx = x + radius + 4
                if tx + right > image.width:
                    tx = max(0, x - radius - right - 4)
                ty = max(0, min(y - (top + bottom) / 2, image.height - bottom - 2))
                draw.rectangle((tx + left, ty + top - 2, tx + right, ty + bottom + 2), fill="black")
                draw.text((tx, ty), text, font=font, fill="white")

    return overlay, records


def _boundary(mask):
    """Return a boolean mask of the outline of a boolean mask."""
    edge = np.zeros_like(mask)
    edge[1:, :] |= mask[1:, :] & ~mask[:-1, :]
    edge[:-1, :] |= mask[:-1, :] & ~mask[1:, :]
    edge[:, 1:] |= mask[:, 1:] & ~mask[:, :-1]
    edge[:, :-1] |= mask[:, :-1] & ~mask[:, 1:]
    return edge


def overlay_masks(image, masks, categories=None, alpha=0.5, outline=True,
                  draw_labels=True):
    """Overlay one or more binary masks on an image using the 20-color palette.

    Args:
        image: PIL Image (RGB) or HxWx3 numpy array to draw on top of.
        masks: Iterable of boolean/0-1 masks, each shaped [H, W]. They are
            resized to the image size if needed.
        categories: Optional list of category names, one per mask. Each unique
            category gets a distinct color from ``PALETTE_20``.
        alpha: Opacity of the colored fill (0-1).
        outline: Draw a solid outline around each mask for readability.
        draw_labels: Draw the category name near each mask.

    Returns:
        A new RGB PIL Image with the masks overlaid.
    """
    base = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image)
    base = base.convert("RGB")
    arr = np.asarray(base).astype(np.float32)
    h, w = arr.shape[:2]

    if categories is None:
        categories = [None] * len(masks)

    label_positions = []
    for i, mask in enumerate(masks):
        m = np.asarray(mask, dtype=np.float32)
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m.astype(np.uint8)).resize((w, h), Image.NEAREST))
        m = m.astype(bool)
        if not m.any():
            continue

        category = categories[i] if i < len(categories) else None
        color = np.array(category_color(category), dtype=np.float32)

        # Alpha-blend the solid color inside the mask.
        m3 = m[..., None]
        arr = np.where(m3, arr * (1 - alpha) + color * alpha, arr)

        if outline:
            edge = _boundary(m)
            if edge.any():
                arr[edge] = color

        ys, xs = np.where(m)
        label_positions.append((category, int(xs.mean()), int(ys.mean())))

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if draw_labels:
        draw = ImageDraw.Draw(out)
        try:
            font = ImageFont.load_default(size=max(14, h // 45))
        except TypeError:  # older Pillow: no size argument
            font = ImageFont.load_default()
        for category, cx, cy in label_positions:
            if not category:
                continue
            text = str(category)
            color = category_color(category)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = min(max(cx - tw // 2, 2), w - tw - 4)
            ty = min(max(cy - th // 2, 2), h - th - 4)
            draw.rectangle([tx - 2, ty - 2, tx + tw + 2, ty + th + 2], fill=(0, 0, 0))
            draw.text((tx, ty), text, fill=color, font=font)

    return out


def _combine_masks(image, masks):
    """Combine instance masks at the original image resolution."""
    combined = np.zeros((image.height, image.width), dtype=bool)
    for mask in masks:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != combined.shape:
            mask = np.asarray(Image.fromarray(mask).resize(image.size, Image.NEAREST))
        combined |= mask
    return combined


def save_binary_mask(image, elements, filename, output_dir=None):
    """Save all predicted instances as one grayscale PNG and return its path.

    Pass the original PIL image, the elements returned by generate(), and the
    source filename. Foreground is 255 and background is 0. No detections
    produce an all-black mask.
    """
    masks = (mask for element in elements for mask in element.get("masks") or [])
    combined = _combine_masks(image, masks)
    output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"molmo3_mask_{Path(filename).stem}.png"
    Image.fromarray(combined.astype(np.uint8) * 255).save(save_path)
    return save_path


def overlay_segmentation(
        image, 
        elements, 
        processor, 
        alpha=0.5, 
        outline=True,
        draw_labels=True, 
        show_mask=False
):
    """Overlay every mask in a Molmo ``answer["multi_modal"]`` list on an image.

    Args:
        image: The original PIL image.
        elements: ``answer["multi_modal"]`` from :func:`generate`.
        processor: The Molmo processor, used to decode RLE masks.
        alpha, outline, draw_labels: Passed through to :func:`overlay_masks`.

    Returns:
        A new RGB PIL Image with all object categories overlaid.
    """
    masks = []
    categories = []

    for element in elements:
        label = element.get("label")
        for mask in element.get("masks") or []:
            masks.append(mask)
            categories.append(label)

    # Visualize final mask if show_mask is True.
    if show_mask:
        import matplotlib.pyplot as plt
        plt.imshow(_combine_masks(image, masks), cmap='gray', vmin=0, vmax=1)
        plt.title("Combined binary mask")
        plt.axis('off')
        plt.show()

    if not masks:
        return image.convert("RGB")

    return overlay_masks(
        image, 
        masks, 
        categories, 
        alpha=alpha, 
        outline=outline,
        draw_labels=draw_labels
    )


def save_segmentation_overlay(
    image, 
    elements, 
    processor, 
    filename,
    output_dir=None, 
    alpha=0.5, 
    outline=True,
    draw_labels=True,
    show_mask=False
):
    """Overlay segmentation masks and save to ``outputs/molmo3_seg_<filename>.png``.

    Args:
        image: The original PIL image.
        elements: ``answer["multi_modal"]`` from :func:`generate`.
        processor: The Molmo processor, used to decode RLE masks.
        filename: Source image name (e.g. ``"coffee.jpg"``) or a path. Only the
            stem is used, so ``coffee.jpg`` becomes ``molmo3_seg_coffee.png``.
        output_dir: Where to save. Defaults to ``<project>/outputs``.
        alpha, outline, draw_labels: Passed through to :func:`overlay_segmentation`.

    Returns:
        The ``pathlib.Path`` of the saved PNG.
    """
    output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    out = overlay_segmentation(
        image, 
        elements, 
        processor, 
        alpha=alpha,
        outline=outline, 
        draw_labels=draw_labels,
        show_mask=show_mask
    )

    save_path = output_dir / f"molmo3_seg_{Path(filename).stem}.png"
    out.save(save_path)
    return save_path
