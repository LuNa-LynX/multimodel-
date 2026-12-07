from pathlib import Path
from PIL import Image
from transformers import pipeline
import sys
import time

if len(sys.argv) < 2:
    raise SystemExit("Usage: python test_grounding_dino.py <image_path>")

image_path = Path(sys.argv[1])
if not image_path.is_file():
    raise SystemExit(f"Image not found: {image_path}")

labels = [
    "person",
    "identification card",
    "ID card",
    "wristwatch",
    "watch",
    "blackboard",
    "chalkboard",
    "pen",
    "pencil",
    "notebook",
    "book",
    "chair",
    "table",
    "mobile phone",
    "water bottle",
    "laptop",
    "whiteboard",
]

print("Loading cached Grounding DINO...")
detector = pipeline(
    "zero-shot-object-detection",
    model="IDEA-Research/grounding-dino-tiny",
    device=-1
)

image = Image.open(image_path).convert("RGB")
print(f"Image: {image_path.name}, size: {image.size}")
print("Running detection...")
start = time.perf_counter()
results = detector(image, candidate_labels=labels, threshold=0.15)
elapsed = time.perf_counter() - start

print(f"\nInference time: {elapsed:.2f} seconds")
print(f"Raw detections: {len(results)}")
for item in sorted(results, key=lambda x: x["score"], reverse=True):
    print(
        f"{item['label']} | confidence={item['score']:.3f} | "
        f"box={item['box']}"
    )

if not results:
    print("No detections passed the threshold.")
