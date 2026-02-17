"""Opening detection using Grounding DINO (step 4).

Runs zero-shot object detection on facade images to find windows and doors.
Uses the HuggingFace transformers implementation of Grounding DINO.
"""

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-base"
TEXT_PROMPT = "window. door."
VALID_LABELS = {"window", "door"}
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.2


def load_model(
    model_id: str = MODEL_ID, device: str | None = None
) -> tuple[AutoProcessor, AutoModelForZeroShotObjectDetection]:
    """Load Grounding DINO model and processor."""
    if device is None:
        device = "cpu"
    print(f"Loading Grounding DINO ({model_id}) on {device}...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def detect_openings(
    image: Image.Image | np.ndarray,
    processor: AutoProcessor,
    model: AutoModelForZeroShotObjectDetection,
    text_prompt: str = TEXT_PROMPT,
    box_threshold: float = BOX_THRESHOLD,
    text_threshold: float = TEXT_THRESHOLD,
) -> list[dict]:
    """Detect windows and doors in a facade image.

    Returns list of dicts with keys: bbox (x1,y1,x2,y2 in pixels),
    label (str), confidence (float).
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Skip very small images
    if image.width < 20 or image.height < 20:
        return []

    device = next(model.parameters()).device
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],  # (height, width)
    )[0]

    detections = []
    for box, score, label in zip(
        results["boxes"], results["scores"], results["labels"]
    ):
        clean_label = label.strip().lower()
        if clean_label not in VALID_LABELS:
            continue
        box_np = box.cpu().numpy()
        detections.append({
            "bbox": box_np.tolist(),  # [x1, y1, x2, y2] in pixels
            "label": clean_label,
            "confidence": score.item(),
        })

    return detections
