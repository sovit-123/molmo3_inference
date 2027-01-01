from utils import DEFAULT_GPU_GIB, load_model, generate, save_segmentation_overlay
from transformers.image_utils import load_image

from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument(
    "--image_path", 
    type=str, 
    default="input/living_room.jpg", 
    help="Path to the input image."
)
parser.add_argument(
    "--show_mask",
    action="store_true",
    help="Whether to show the segmentation mask overlay."
)
placement = parser.add_mutually_exclusive_group()
placement.add_argument(
    "--gpu_memory_gib",
    type=float,
    default=DEFAULT_GPU_GIB,
    help="GPU budget for model weights in GiB (default: %(default)s).",
)
placement.add_argument(
    "--full_gpu",
    action="store_true",
    help="Load all model weights on GPU 0 without CPU offload.",
)

args = parser.parse_args()

IMAGE_PATH = args.image_path

# image = load_image(IMAGE_PATH)
image = load_image(IMAGE_PATH)

try:
    processor, model = load_model(None if args.full_gpu else args.gpu_memory_gib)
except ValueError as error:
    parser.error(str(error))

prompt = "Segment the chair and sofa."

messages = [
    {
        "role": "user", 
        "content": [
            {"type": "image", "image": image}, 
            {"type": "text", "text": prompt}
        ]
    }
]

answer, elements, reply = generate(model, processor, messages)

save_path = save_segmentation_overlay(
    image, 
    elements, 
    processor, 
    IMAGE_PATH,
    show_mask=args.show_mask
)
print(f"Saved overlay to {save_path}")
