"""
image_service.py

Open-vocabulary image analysis and visual question answering for the
Multi-Modal NLP System.

Uses:
- YOLO-World (open-vocabulary YOLO) for detection of arbitrary classes
  such as "pen", "marker", "paper", "sign", "person", "watch", etc.
- BLIP (Salesforce/blip-image-captioning-base) for AI image captioning.
- Grounded Visual Question Answering (VQA) based on visual detections and captions.
"""

from pathlib import Path
import re
from PIL import Image

# ------------------------------------------------------------------
# Global model handles (loaded lazily, cached for process lifetime)
# ------------------------------------------------------------------

YOLO_MODEL = None
CAPTION_PROCESSOR = None
CAPTION_MODEL = None

# ------------------------------------------------------------------
# Open-vocabulary class list for YOLO-World
# ------------------------------------------------------------------

WORLD_CLASSES = [
    # People & body parts
    "person", "hand", "face",
    # Stationery / desk objects
    "pen", "pencil", "marker", "highlighter", "eraser",
    "paper", "notebook", "book", "clipboard", "whiteboard",
    "ruler", "scissors", "stapler", "folder",
    # Electronics
    "phone", "laptop", "tablet", "keyboard", "mouse",
    "monitor", "charger", "cable", "headphones",
    # Everyday items
    "cup", "bottle", "glass", "bag", "backpack", "wallet",
    "keys", "watch", "glasses",
    # Furniture & interior
    "chair", "table", "desk", "door", "window", "wall",
    "floor", "ceiling", "sign", "poster", "screen", "bed",
    # Outdoors & vehicles
    "road", "sidewalk", "crosswalk", "traffic light",
    "car", "bicycle", "motorcycle", "bus", "truck",
    "tree", "plant", "building",
    # Food
    "apple", "banana", "sandwich", "pizza",
]

# ------------------------------------------------------------------
# YOLO-World loader
# ------------------------------------------------------------------

def _load_yolo():
    """Load YOLO-World once. Falls back to yolov8n or yolo11n if needed."""
    global YOLO_MODEL
    if YOLO_MODEL is not None:
        return YOLO_MODEL
    try:
        from ultralytics import YOLO
        root_dir = Path(__file__).resolve().parent.parent.parent
        world_pt = root_dir / "yolov8s-worldv2.pt"
        target = str(world_pt) if world_pt.exists() else "yolov8s-worldv2.pt"
        
        model = YOLO(target)
        try:
            model.set_classes(WORLD_CLASSES)
        except Exception:
            pass
        YOLO_MODEL = model
        print(f"[image_service] YOLO-World loaded with {len(WORLD_CLASSES)} classes.")
        return YOLO_MODEL
    except Exception as e:
        print("[image_service] YOLO-World load failed, attempting fallback:", repr(e))
        try:
            from ultralytics import YOLO
            for alt in ["yolo11n.pt", "yolov8n.pt"]:
                alt_path = Path(__file__).resolve().parent.parent.parent / alt
                if alt_path.exists():
                    YOLO_MODEL = YOLO(str(alt_path))
                    print(f"[image_service] Fallback loaded {alt}")
                    return YOLO_MODEL
        except Exception as alt_err:
            print("[image_service] YOLO fallback failed:", repr(alt_err))
        return None


# ------------------------------------------------------------------
# BLIP captioner
# ------------------------------------------------------------------

def _load_captioner():
    """Load BLIP processor and model directly from cached HuggingFace weights."""
    global CAPTION_PROCESSOR, CAPTION_MODEL
    if CAPTION_PROCESSOR is not None and CAPTION_MODEL is not None:
        return CAPTION_PROCESSOR, CAPTION_MODEL
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        model_id = "Salesforce/blip-image-captioning-base"
        CAPTION_PROCESSOR = BlipProcessor.from_pretrained(model_id)
        CAPTION_MODEL = BlipForConditionalGeneration.from_pretrained(model_id)
        print("[image_service] BLIP captioner loaded successfully.")
        return CAPTION_PROCESSOR, CAPTION_MODEL
    except Exception as e:
        print("[image_service] BLIP load failed:", repr(e))
        return None, None


def _generate_caption(image: Image.Image) -> str | None:
    """Generate image caption using BLIP."""
    proc, model = _load_captioner()
    if proc is None or model is None:
        return None
    try:
        inputs = proc(image, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=60)
        caption = proc.decode(out[0], skip_special_tokens=True).strip()
        if caption:
            caption = caption[0].upper() + caption[1:]
        return caption
    except Exception as e:
        print("[image_service] BLIP inference failed:", repr(e))
        return None


# ------------------------------------------------------------------
# Main Image Analysis
# ------------------------------------------------------------------

def analyze_image(image_path):
    path = Path(image_path)
    image = Image.open(path).convert("RGB")
    width, height = image.size

    objects = []
    annotated_url = None
    backend = "fallback"
    caption = "Image uploaded successfully."
    ocr_text = ""

    # 1. Detection via YOLO-World
    model = _load_yolo()
    if model:
        try:
            results = model.predict(source=str(path), conf=0.20, verbose=False)
            result = results[0]
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
                objects.append({
                    "label": label_name,
                    "confidence": round(float(box.conf[0]), 3),
                    "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()]
                })
            # Save annotated image visualization
            result_path = (
                path.parent.parent / "results" / f"{path.stem}_detected.jpg"
            )
            result_path.parent.mkdir(parents=True, exist_ok=True)
            import cv2
            cv2.imwrite(str(result_path), result.plot())
            annotated_url = f"/uploads/results/{result_path.name}"
            backend = "YOLO-World"
        except Exception as e:
            print("[image_service] YOLO-World inference failed:", repr(e))
            backend = f"YOLO error: {type(e).__name__}"

    # 2. AI Captioning via BLIP
    generated_cap = _generate_caption(image)
    if generated_cap:
        caption = generated_cap
        if backend == "fallback":
            backend = "BLIP"
        else:
            backend = f"{backend} + BLIP"
    else:
        if objects:
            unique_labels = sorted(set(o["label"] for o in objects))
            caption = f"Image containing {', '.join(unique_labels)}."
        else:
            caption = "Image uploaded. No prominent objects detected."

    return {
        "filename": path.name,
        "width": width,
        "height": height,
        "objects": objects,
        "caption": caption,
        "ocr_text": ocr_text,
        "annotated_url": annotated_url,
        "detection_backend": backend,
    }


# ------------------------------------------------------------------
# Visual Question Answering (VQA)
# ------------------------------------------------------------------

def vqa(image_path, question):
    path = Path(image_path)
    if not path.exists():
        return {
            "question": question,
            "answer": "Image file not found.",
            "backend": "error"
        }

    image = Image.open(path).convert("RGB")
    q_lower = question.lower().strip()

    # Get visual analysis context
    cap = _generate_caption(image)
    
    # Run YOLO detection to ground objects
    model = _load_yolo()
    detected_labels = []
    if model:
        try:
            results = model.predict(source=str(path), conf=0.20, verbose=False)
            res = results[0]
            names = res.names
            for b in res.boxes:
                cls_id = int(b.cls[0])
                lbl = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
                detected_labels.append(lbl)
        except Exception:
            pass

    label_counts = {}
    for l in detected_labels:
        label_counts[l] = label_counts.get(l, 0) + 1

    # 1. General scene description queries
    if any(k in q_lower for k in ["what do you see", "what can you see", "describe", "what is this", "what is in", "what is here", "what is happening"]):
        answer_parts = []
        if cap:
            answer_parts.append(cap)
        if detected_labels:
            items_str = ", ".join(f"{count} {lbl}" if count > 1 else f"a {lbl}" for lbl, count in label_counts.items())
            answer_parts.append(f"Detected objects: {items_str}.")
        answer = " ".join(answer_parts) if answer_parts else "No specific objects or clear details could be identified."
        return {
            "question": question,
            "answer": answer,
            "backend": "YOLO-World + BLIP Visual Reasoning"
        }

    # 2. "How many [item]" questions
    count_match = re.search(r"how many\s+([\w\s]+?)(?:\s+are|\s+is|\s+in|\s+do|\?|$)", q_lower)
    if count_match:
        target = count_match.group(1).strip()
        # Normalization map for common words
        norm = {
            "people": "person", "men": "person", "women": "person", "man": "person", "woman": "person",
            "phones": "phone", "watches": "watch", "chairs": "chair", "tables": "table",
            "books": "book", "bottles": "bottle", "pens": "pen", "cars": "car", "bicycles": "bicycle"
        }
        target_norm = norm.get(target, target.rstrip("s"))
        matched_count = 0
        matched_name = target
        for lbl, count in label_counts.items():
            lbl_norm = norm.get(lbl, lbl.rstrip("s"))
            if target == lbl or target_norm == lbl or target_norm == lbl_norm or target in lbl or lbl in target:
                matched_count += count
                matched_name = lbl
                break
        if matched_count > 0:
            plural_name = "people" if matched_name == "person" else f"{matched_name}s"
            answer = f"There {'is 1 ' + matched_name if matched_count == 1 else f'are {matched_count} ' + plural_name} detected in this view."
        else:
            answer = f"I do not detect any {target} in this view."
        return {
            "question": question,
            "answer": answer,
            "backend": "YOLO-World Visual Reasoning"
        }

    # 3. "Is there [item]" or "Do you see [item]" questions
    exist_match = re.search(r"(?:^|\b)(?:is there|are there|can you see|do you see)\s+(?:a|an|any)?\s*([\w\s]+?)(?:\s+in|\?|$)", q_lower)
    if exist_match:
        target = exist_match.group(1).strip()
        norm = {
            "people": "person", "men": "person", "women": "person", "man": "person", "woman": "person"
        }
        target_norm = norm.get(target, target.rstrip("s"))
        matched = False
        for lbl in label_counts:
            lbl_norm = norm.get(lbl, lbl.rstrip("s"))
            if target == lbl or target_norm == lbl or target_norm == lbl_norm or target in lbl or lbl in target:
                matched = True
                break
        if not matched and cap and (target in cap.lower() or target_norm in cap.lower()):
            matched = True

        if matched:
            answer = f"Yes, {target} is visible in this image."
        else:
            answer = f"No, I do not detect any {target} in this view."
        return {
            "question": question,
            "answer": answer,
            "backend": "YOLO-World + BLIP Visual Reasoning"
        }

    # Default grounded answer
    answer_parts = []
    if cap:
        answer_parts.append(f"This image shows: {cap}.")
    if detected_labels:
        items_str = ", ".join(sorted(set(detected_labels)))
        answer_parts.append(f"Identified objects include {items_str}.")

    answer = " ".join(answer_parts) if answer_parts else "I could not identify details to answer that question specifically."
    return {
        "question": question,
        "answer": answer,
        "backend": "YOLO-World + BLIP"
    }