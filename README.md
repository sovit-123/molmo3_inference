# Molmo 3 Inference

Run image segmentation and 2D pointing with [Molmo 3 4B](https://huggingface.co/allenai/Molmo3-4B)
in a local Gradio app. Both tabs share one model and process one request at a time.
Each tab has independent images, prompts, examples, and results.

## Setup

The project requires a CUDA-capable GPU. The dependencies are pinned in `requirements.txt` for the Python 3.13 environment used by the project.

```bash
pip install -r requirements.txt
```

The current model loader in `utils.py` uses BF16 weights, automatic device mapping, up to 6 GiB of GPU memory, and CPU offload. Adjust these settings for your hardware if necessary.

## Launch the Gradio app

From the project root, run:

```bash
python app.py
```

Gradio will print the local URL, normally `http://127.0.0.1:7860`. The first launch downloads the Molmo 3 checkpoint from the Hugging Face Hub, so model loading can take some time.

### Segmentation

Enter a complete segmentation prompt, for example:

- `Segment the cat.`
- `Segment all the spoons.`
- `Segment the chair on the left.`

Click **Segment Image** to run inference. Each completed request creates a folder under
`outputs/` using the server's local timestamp, including microseconds.

```text
outputs/2026-12-16_14-32-05_123456/
├── molmo3_seg_image.png
├── molmo3_mask_image.png
├── prompt.txt
└── response.txt
```

The binary mask combines all detected instances in white on a black background.
If the model returns no masks, the app saves the unchanged image as the overlay
and an all-black mask. Files stay on disk until you delete them.

### Pointing

Choose **Pointing**, upload an image or select an example, and enter a prompt
such as `Point to the spoon on the left.` or `Point to all the chairs.`
Click **Point to Objects** to see the markers, coordinates, and raw response.
Disable **Draw point labels** for markers alone.

Each run creates its own timestamped folder under `outputs/` containing
`molmo3_point_image.png`, `points.json`, `prompt.txt`, and `response.txt`.
Each JSON record contains the marker ID, label, and original-image pixel
coordinates (`x` from the left, `y` from the top). If no 2D points are returned,
the app warns you and saves the unchanged image and an empty list.

The application runs locally by default and does not create a public Gradio share link.

## Command-line inference

The original image-segmentation CLI is also available:

```bash
python run_seg.py --image_path input/living_room.jpg
```

Its prompt is currently defined in `run_seg.py`, and the resulting overlay is saved in `outputs/`.
