"""
image_service.py

Multi-engine computer vision and grounded visual reasoning for MULTI MODEL AI:
- Pure-PyTorch torchvision::nms safety shim so YOLO never fails on missing C++ ops.
- YOLO11n (fast high-precision COCO detection) + YOLO-World (open-vocabulary detection).
- BLIP (Salesforce/blip-image-captioning-base) for scene captioning.
- Grounded Visual Question Answering (VQA) combining BLIP captions, spatial YOLO detections,
  and CLIP zero-shot verification.
"""

from pathlib import Path
import re
import threading
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

_MODEL_LOCK = threading.Lock()
_NMS_CHECKED = False
_NMS_MODE = "unknown"

YOLO11_MODEL = None
YOLO_WORLD_MODEL = None
_CURRENT_WORLD_CLASSES: tuple[str, ...] | None = None

CAPTION_PROCESSOR = None
CAPTION_MODEL = None

# Clean open-vocabulary additions beyond standard COCO classes
WORLD_EXTRA_CLASSES = [
    "face", "hand", "glasses", "watch", "pen", "pencil", "marker",
    "notebook", "paper", "whiteboard", "door", "window", "sign",
    "poster", "headphones", "cable", "charger", "wallet", "keys",
    "shirt", "jacket", "hat", "shoes", "desk", "monitor", "tablet",
]

WORLD_ALL_CLASSES = [
    "person", "face", "hand",
    "pen", "pencil", "marker", "paper", "notebook", "book", "whiteboard",
    "phone", "laptop", "tablet", "keyboard", "mouse", "monitor", "headphones", "charger", "cable",
    "cup", "bottle", "glass", "bag", "backpack", "wallet", "keys", "watch", "glasses",
    "chair", "table", "desk", "door", "window", "sign", "poster", "bed", "couch",
    "shirt", "jacket", "hat", "shoes",
    "car", "bicycle", "motorcycle", "bus", "truck", "traffic light", "tree", "plant",
]


def _ensure_nms_op() -> str:
    """Ensure torch.ops.torchvision.nms works; register a pure-PyTorch fallback if missing."""
    global _NMS_CHECKED, _NMS_MODE
    if _NMS_CHECKED:
        return _NMS_MODE
    with _MODEL_LOCK:
        if _NMS_CHECKED:
            return _NMS_MODE
        try:
            import torch
            import torchvision

            try:
                _b = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32)
                _s = torch.tensor([0.9], dtype=torch.float32)
                torchvision.ops.nms(_b, _s, 0.5)
                _NMS_MODE = "torchvision"
                _NMS_CHECKED = True
                return _NMS_MODE
            except Exception as tv_err:
                print("[image_service] torchvision::nms unavailable, registering pure-PyTorch fallback:", repr(tv_err))

                def _pure_nms(dets: "torch.Tensor", scores: "torch.Tensor", iou_threshold: float) -> "torch.Tensor":
                    if dets.numel() == 0:
                        return torch.empty((0,), dtype=torch.int64, device=dets.device)
                    x1 = dets[:, 0]
                    y1 = dets[:, 1]
                    x2 = dets[:, 2]
                    y2 = dets[:, 3]
                    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
                    order = scores.argsort(descending=True)
                    keep = []
                    while order.numel() > 0:
                        i = int(order[0].item())
                        keep.append(i)
                        if order.numel() == 1:
                            break
                        rest = order[1:]
                        xx1 = torch.maximum(x1[i], x1[rest])
                        yy1 = torch.maximum(y1[i], y1[rest])
                        xx2 = torch.minimum(x2[i], x2[rest])
                        yy2 = torch.minimum(y2[i], y2[rest])
                        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
                        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
                        order = rest[iou <= iou_threshold]
                    return torch.tensor(keep, dtype=torch.int64, device=dets.device)

                lib = torch.library.Library("torchvision", "DEF")
                lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
                impl_lib = torch.library.Library("torchvision", "IMPL")
                impl_lib.impl("nms", _pure_nms, "CompositeExplicitAutograd")
                _NMS_MODE = "pytorch-fallback"
                _NMS_CHECKED = True
                return _NMS_MODE
        except Exception as e:
            print("[image_service] NMS shim check failed:", repr(e))
            _NMS_MODE = "unavailable"
            _NMS_CHECKED = True
            return _NMS_MODE


def _load_yolo11():
    """Load fast COCO YOLO11n (fallback to YOLOv8n) once."""
    global YOLO11_MODEL
    if YOLO11_MODEL is not None:
        return YOLO11_MODEL
    _ensure_nms_op()
    with _MODEL_LOCK:
        if YOLO11_MODEL is not None:
            return YOLO11_MODEL
        try:
            from ultralytics import YOLO
            for fname in ("yolo11n.pt", "yolov8n.pt"):
                candidate = ROOT_DIR / fname
                if candidate.exists():
                    YOLO11_MODEL = YOLO(str(candidate))
                    print(f"[image_service] Loaded {fname}.")
                    return YOLO11_MODEL
            YOLO11_MODEL = YOLO("yolo11n.pt")
            return YOLO11_MODEL
        except Exception as e:
            print("[image_service] YOLO11 load failed:", repr(e))
            return None


def _load_yolo_world(classes: list[str] | None = None):
    """Load open-vocabulary YOLO-World once and set active class vocabulary."""
    global YOLO_WORLD_MODEL, _CURRENT_WORLD_CLASSES
    _ensure_nms_op()
    target_classes = tuple(classes) if classes else tuple(WORLD_ALL_CLASSES)
    with _MODEL_LOCK:
        if YOLO_WORLD_MODEL is None:
            try:
                from ultralytics import YOLO
                world_pt = ROOT_DIR / "yolov8s-worldv2.pt"
                target = str(world_pt) if world_pt.exists() else "yolov8s-worldv2.pt"
                YOLO_WORLD_MODEL = YOLO(target)
                print("[image_service] YOLO-World model loaded.")
            except Exception as e:
                print("[image_service] YOLO-World load failed:", repr(e))
                return None
        if _CURRENT_WORLD_CLASSES != target_classes:
            try:
                YOLO_WORLD_MODEL.set_classes(list(target_classes))
                _CURRENT_WORLD_CLASSES = target_classes
            except Exception as e:
                print("[image_service] YOLO-World set_classes failed:", repr(e))
        return YOLO_WORLD_MODEL


def _load_yolo():
    """Compatibility helper used by video_service and other modules."""
    model = _load_yolo11()
    if model is not None:
        return model
    return _load_yolo_world()


def _load_captioner():
    """Load BLIP processor and conditional generation model cleanly."""
    global CAPTION_PROCESSOR, CAPTION_MODEL
    if CAPTION_PROCESSOR is not None and CAPTION_MODEL is not None:
        return CAPTION_PROCESSOR, CAPTION_MODEL
    with _MODEL_LOCK:
        if CAPTION_PROCESSOR is not None and CAPTION_MODEL is not None:
            return CAPTION_PROCESSOR, CAPTION_MODEL
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            model_id = "Salesforce/blip-image-captioning-base"
            try:
                CAPTION_PROCESSOR = BlipProcessor.from_pretrained(model_id, local_files_only=True)
                CAPTION_MODEL = BlipForConditionalGeneration.from_pretrained(model_id, local_files_only=True)
            except Exception:
                CAPTION_PROCESSOR = BlipProcessor.from_pretrained(model_id)
                CAPTION_MODEL = BlipForConditionalGeneration.from_pretrained(model_id)
            CAPTION_MODEL.eval()
            print("[image_service] BLIP captioner loaded successfully.")
            return CAPTION_PROCESSOR, CAPTION_MODEL
        except Exception as e:
            print("[image_service] BLIP load failed:", repr(e))
            return None, None


def _generate_caption(image: Image.Image, prompt: str | None = None) -> str | None:
    """Generate image caption (or prompt-conditioned completion) using BLIP."""
    proc, model = _load_captioner()
    if proc is None or model is None:
        return None
    try:
        import torch
        with torch.no_grad():
            if prompt:
                inputs = proc(image, text=prompt, return_tensors="pt")
            else:
                inputs = proc(image, return_tensors="pt")
            out = model.generate(**inputs, max_new_tokens=50)
        caption = proc.decode(out[0], skip_special_tokens=True).strip()
        if caption:
            caption = caption[0].upper() + caption[1:]
        return caption
    except Exception as e:
        print("[image_service] BLIP inference failed:", repr(e))
        return None


def _iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(1e-6, area_a + area_b - inter)


def _spatial_zone(bbox: list[float], width: int, height: int) -> str:
    cx = ((bbox[0] + bbox[2]) / 2.0) / max(1, width)
    cy = ((bbox[1] + bbox[3]) / 2.0) / max(1, height)
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "top" if cy < 0.33 else ("bottom" if cy > 0.67 else "middle")
    if vert == "middle":
        return horiz
    if horiz == "center":
        return vert
    return f"{vert}-{horiz}"


def _run_predictor(model, image_or_path, conf: float, width: int, height: int, source_tag: str) -> list[dict]:
    results = model.predict(source=image_or_path, conf=conf, verbose=False)
    res = results[0]
    names = res.names
    items = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        bbox = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        items.append({
            "label": str(label),
            "confidence": round(float(box.conf[0]), 3),
            "bbox": bbox,
            "zone": _spatial_zone(bbox, width, height),
            "source": source_tag,
        })
    return items


def _draw_annotations(image_path: Path, objects: list[dict]) -> str | None:
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        palette = [
            (141, 240, 200),
            (138, 213, 255),
            (255, 213, 138),
            (196, 178, 255),
            (170, 235, 160),
        ]
        for idx, obj in enumerate(objects):
            x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox"]]
            color = palette[idx % len(palette)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label_text = f"{obj['label']} {int(round(obj['confidence'] * 100))}%"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
            cv2.putText(img, label_text, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (12, 24, 22), 2)

        result_path = image_path.parent.parent / "results" / f"{image_path.stem}_detected.jpg"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(result_path), img)
        return f"/uploads/results/{result_path.name}"
    except Exception as e:
        print("[image_service] Annotation draw failed:", repr(e))
        return None


def _parse_classes(classes: str | list[str] | None) -> list[str] | None:
    if not classes:
        return None
    if isinstance(classes, list):
        cleaned = [str(c).strip().lower() for c in classes if str(c).strip()]
    else:
        cleaned = [c.strip().lower() for c in str(classes).split(",") if c.strip()]
    return cleaned or None


def warmup_vision():
    """Preload YOLO11, YOLO-World, and BLIP cleanly on server startup."""
    _ensure_nms_op()
    _load_yolo11()
    _load_yolo_world()
    _load_captioner()


def get_vision_status() -> dict:
    return {
        "nms_mode": _NMS_MODE,
        "yolo11_loaded": YOLO11_MODEL is not None,
        "yolo_world_loaded": YOLO_WORLD_MODEL is not None,
        "blip_loaded": CAPTION_MODEL is not None and CAPTION_PROCESSOR is not None,
    }


def analyze_image(image_path: str, detector: str = "auto", classes: str | list[str] | None = None) -> dict:
    """Analyze an image with YOLO11 / YOLO-World object detection and BLIP captioning."""
    path = Path(image_path)
    image = Image.open(path).convert("RGB")
    width, height = image.size

    custom_classes = _parse_classes(classes)
    mode = (detector or "auto").lower().strip()

    objects: list[dict] = []
    active_engines: list[str] = []
    errors: list[str] = []

    # 1. Run YOLO11n for high-precision COCO detection when in 'auto' (without custom-only override) or 'yolo11'
    if mode in ("auto", "yolo11") and not (mode == "yolo_world"):
        m11 = _load_yolo11()
        if m11 is not None:
            try:
                objs11 = _run_predictor(m11, str(path), conf=0.28, width=width, height=height, source_tag="YOLO11")
                objects.extend(objs11)
                active_engines.append("YOLO11")
            except Exception as e:
                print("[image_service] YOLO11 inference failed:", repr(e))
                errors.append(f"YOLO11: {type(e).__name__}")

    # 2. Run YOLO-World for open-vocabulary / custom class detection
    if mode in ("auto", "yolo_world") or custom_classes:
        world_vocab = custom_classes if custom_classes else (WORLD_EXTRA_CLASSES if mode == "auto" else WORLD_ALL_CLASSES)
        mw = _load_yolo_world(world_vocab)
        if mw is not None:
            try:
                world_conf = 0.22 if custom_classes else 0.28
                objs_w = _run_predictor(mw, str(path), conf=world_conf, width=width, height=height, source_tag="YOLO-World")
                for ow in objs_w:
                    # Avoid duplicating an object already found at the same spot with the same label
                    dup = any(
                        o["label"].lower() == ow["label"].lower() and _iou(o["bbox"], ow["bbox"]) >= 0.55
                        for o in objects
                    )
                    if not dup:
                        objects.append(ow)
                active_engines.append("YOLO-World")
            except Exception as e:
                print("[image_service] YOLO-World inference failed:", repr(e))
                errors.append(f"YOLO-World: {type(e).__name__}")

    objects.sort(key=lambda x: x["confidence"], reverse=True)
    annotated_url = _draw_annotations(path, objects)

    # 3. BLIP scene captioning
    generated_cap = _generate_caption(image)
    if generated_cap:
        caption = generated_cap
        active_engines.append("BLIP")
    elif objects:
        unique_labels = sorted(set(o["label"] for o in objects))
        caption = f"Scene containing {', '.join(unique_labels)}."
    else:
        caption = "Image analyzed. No prominent objects above confidence threshold."

    backend = " + ".join(active_engines) if active_engines else ("; ".join(errors) if errors else "fallback")

    return {
        "filename": path.name,
        "width": width,
        "height": height,
        "objects": objects,
        "caption": caption,
        "ocr_text": "",
        "annotated_url": annotated_url,
        "detection_backend": backend,
        "custom_classes": custom_classes or [],
    }


def _clip_verify_concept(image_path: Path, target: str) -> float | None:
    """Use CLIP zero-shot scoring to verify whether a concept is present in the image."""
    try:
        from .retrieval_service import zero_shot_image
        res = zero_shot_image(str(image_path), [f"{target}", f"background without {target}"])
        if res.get("backend") == "CLIP" and res.get("results"):
            for item in res["results"]:
                if item["label"] == target:
                    return float(item["score"])
    except Exception:
        pass
    return None


def vqa(image_path: str, question: str) -> dict:
    """Grounded Visual Question Answering using YOLO11 + YOLO-World + BLIP + CLIP."""
    path = Path(image_path)
    if not path.exists():
        return {"question": question, "answer": "Image file not found.", "backend": "error"}

    image = Image.open(path).convert("RGB")
    q_lower = question.lower().strip()

    analysis = analyze_image(str(path), detector="auto")
    cap = analysis.get("caption")
    objects = analysis.get("objects", [])
    engines = [analysis.get("detection_backend", "Vision")]

    label_counts: dict[str, int] = {}
    label_zones: dict[str, list[str]] = {}
    for obj in objects:
        lbl = obj["label"]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        label_zones.setdefault(lbl, []).append(obj.get("zone", "center"))

    # 1. General scene description
    if any(k in q_lower for k in ["what do you see", "what can you see", "describe", "what is this", "what is in", "what is here", "what is happening"]):
        parts = []
        if cap:
            parts.append(cap + ("" if cap.endswith(".") else "."))
        if objects:
            summary_items = [
                f"{c} {lbl}" if c > 1 else f"a {lbl} ({label_zones[lbl][0]})"
                for lbl, c in label_counts.items()
            ]
            parts.append(f"Detected objects: {', '.join(summary_items)}.")
        answer = " ".join(parts) if parts else "No specific objects or clear details could be identified."
        return {"question": question, "answer": answer, "backend": " + ".join(engines)}

    # 2. Counting queries ("how many ...")
    count_match = re.search(r"how many\s+([\w\s]+?)(?:\s+are|\s+is|\s+in|\s+do|\?|$)", q_lower)
    if count_match:
        target = count_match.group(1).strip()
        norm = {
            "people": "person", "men": "person", "women": "person", "man": "person", "woman": "person",
            "phones": "phone", "cell phones": "cell phone", "watches": "watch", "chairs": "chair",
            "tables": "table", "books": "book", "bottles": "bottle", "pens": "pen", "cars": "car",
        }
        target_norm = norm.get(target, target.rstrip("s"))
        matched_count = 0
        matched_name = target
        for lbl, count in label_counts.items():
            lbl_norm = norm.get(lbl, lbl.rstrip("s"))
            if target == lbl or target_norm == lbl or target_norm == lbl_norm or target in lbl or lbl in target:
                matched_count += count
                matched_name = lbl
        if matched_count > 0:
            plural = "people" if matched_name == "person" else f"{matched_name}s"
            answer = f"I detected {matched_count} {matched_name if matched_count == 1 else plural} in this image."
        else:
            # Re-run targeted open-vocab check for the asked item
            targeted = analyze_image(str(path), detector="yolo_world", classes=[target_norm, target])
            t_objs = targeted.get("objects", [])
            if t_objs:
                answer = f"I detected {len(t_objs)} {target} in this image."
            else:
                answer = f"I do not detect any {target} in this view."
        return {"question": question, "answer": answer, "backend": " + ".join(engines)}

    # 3. Spatial / location queries ("where is ...")
    where_match = re.search(r"where (?:is|are)\s+(?:the|a|an)?\s*([\w\s]+?)(?:\?|$)", q_lower)
    if where_match:
        target = where_match.group(1).strip().rstrip("s")
        found_zones = [
            f"{obj['label']} in the {obj['zone']} ({int(obj['confidence']*100)}%)"
            for obj in objects
            if target in obj["label"].lower() or obj["label"].lower() in target
        ]
        if not found_zones:
            targeted = analyze_image(str(path), detector="yolo_world", classes=[target])
            found_zones = [
                f"{obj['label']} in the {obj['zone']} ({int(obj['confidence']*100)}%)"
                for obj in targeted.get("objects", [])
            ]
        answer = f"Located {', '.join(found_zones)}." if found_zones else f"I could not locate {target} in the frame."
        return {"question": question, "answer": answer, "backend": " + ".join(engines)}

    # 4. Existence / presence queries ("is there ..." / "do you see ...")
    exist_match = re.search(r"(?:^|\b)(?:is there|are there|can you see|do you see)\s+(?:a|an|any)?\s*([\w\s]+?)(?:\s+in|\?|$)", q_lower)
    if exist_match:
        target = exist_match.group(1).strip()
        target_norm = {"people": "person", "men": "person", "women": "person"}.get(target, target.rstrip("s"))
        matched = any(
            target == lbl.lower() or target_norm == lbl.lower() or target in lbl.lower() or lbl.lower() in target
            for lbl in label_counts
        )
        if not matched and cap and (target in cap.lower() or target_norm in cap.lower()):
            matched = True
        if not matched:
            targeted = analyze_image(str(path), detector="yolo_world", classes=[target, target_norm])
            if targeted.get("objects"):
                matched = True
        if not matched:
            clip_score = _clip_verify_concept(path, target)
            if clip_score is not None and clip_score >= 0.70:
                matched = True
                engines.append("CLIP")
        answer = (
            f"Yes, {target} appears to be visible in this image."
            if matched
            else f"No, I do not detect {target} in this view."
        )
        return {"question": question, "answer": answer, "backend": " + ".join(engines)}

    # 5. Color / attribute / general fallback using BLIP prompted caption + detections
    prompt_cap = _generate_caption(image, prompt="a photo showing")
    parts = []
    if cap:
        parts.append(f"Scene: {cap}.")
    if prompt_cap and prompt_cap.lower() != (cap or "").lower():
        parts.append(f"Detail: {prompt_cap}.")
    if objects:
        items_str = ", ".join(f"{o['label']} ({o['zone']})" for o in objects[:6])
        parts.append(f"Detected objects: {items_str}.")
    answer = " ".join(parts) if parts else "I could not identify details to answer that question."
    return {"question": question, "answer": answer, "backend": " + ".join(engines)}
