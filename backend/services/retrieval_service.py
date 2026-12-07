"""
retrieval_service.py

Semantic text-to-image retrieval and zero-shot classification using CLIP
(openai/clip-vit-base-patch32) with metadata matching fallback.
"""

from pathlib import Path
import csv
import os
import re
import tempfile
import threading

ROOT = Path(__file__).resolve().parent.parent.parent
IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or not os.access(ROOT, os.W_OK))
IMAGE_DIR = ROOT / "data" / "images"
UPLOADS_IMAGE_DIR = (Path(tempfile.gettempdir()) / "uploads" if IS_SERVERLESS else (ROOT / "uploads")) / "images"
METADATA = ROOT / "data" / "metadata.csv"

_CLIP_LOCK = threading.Lock()
CLIP_MODEL = None
CLIP_PROCESSOR = None


def _load_clip():
    global CLIP_MODEL, CLIP_PROCESSOR
    if CLIP_MODEL is not None and CLIP_PROCESSOR is not None:
        return CLIP_MODEL, CLIP_PROCESSOR
    with _CLIP_LOCK:
        if CLIP_MODEL is not None and CLIP_PROCESSOR is not None:
            return CLIP_MODEL, CLIP_PROCESSOR
        try:
            from transformers import CLIPModel, CLIPProcessor
            model_id = "openai/clip-vit-base-patch32"
            try:
                CLIP_MODEL = CLIPModel.from_pretrained(model_id, local_files_only=True)
                CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
            except Exception:
                CLIP_MODEL = CLIPModel.from_pretrained(model_id)
                CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_id)
            CLIP_MODEL.eval()
            print("[retrieval_service] CLIP loaded successfully.")
            return CLIP_MODEL, CLIP_PROCESSOR
        except Exception as e:
            print("[retrieval_service] CLIP load failed:", repr(e))
            return None, None


def warmup_clip():
    _load_clip()


def get_clip_status() -> dict:
    return {"clip_loaded": CLIP_MODEL is not None and CLIP_PROCESSOR is not None}


def _rows() -> list[dict]:
    if not METADATA.exists():
        return []
    with open(METADATA, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _metadata_map() -> dict[str, dict]:
    return {row.get("image", ""): row for row in _rows() if row.get("image")}


def fallback_search(query: str, top_k: int = 6) -> list[dict]:
    qw = set(re.findall(r"\w+", query.lower()))
    scored = []
    for row in _rows():
        text = " ".join([
            row.get("image", ""),
            row.get("caption", ""),
            row.get("label", ""),
            row.get("transcript", ""),
        ]).lower()
        words = set(re.findall(r"\w+", text))
        score = len(qw & words) / max(1, len(qw))
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "image": r.get("image", ""),
            "url": f"/dataset/images/{r.get('image', '')}",
            "caption": r.get("caption", ""),
            "label": r.get("label", ""),
            "source": "dataset",
            "score": round(s, 3),
            "backend": "metadata matching",
        }
        for s, r in scored[:top_k]
    ]


def _get_search_files() -> list[tuple[Path, str, str]]:
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    entries: list[tuple[Path, str, str]] = []
    if IMAGE_DIR.exists():
        for p in sorted(IMAGE_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in valid_exts:
                entries.append((p, f"/dataset/images/{p.name}", "dataset"))
    if UPLOADS_IMAGE_DIR.exists():
        uploads = sorted(
            (p for p in UPLOADS_IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in valid_exts),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )
        for p in uploads[:60]:
            entries.append((p, f"/uploads/images/{p.name}", "uploads"))
    return entries


def list_searchable_images() -> list[dict]:
    meta = _metadata_map()
    return [
        {
            "image": p.name,
            "url": url,
            "source": src,
            "caption": meta.get(p.name, {}).get("caption", ""),
            "label": meta.get(p.name, {}).get("label", ""),
        }
        for p, url, src in _get_search_files()
    ]


def _extract_tensor(output):
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0, :]
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


def search_images(query: str, top_k: int = 6) -> list[dict]:
    model, processor = _load_clip()
    if model is None:
        return fallback_search(query, top_k)
    try:
        import torch
        from PIL import Image

        file_entries = _get_search_files()
        if not file_entries:
            return fallback_search(query, top_k)

        meta = _metadata_map()
        ti = processor(text=[query], return_tensors="pt", padding=True)
        with torch.no_grad():
            raw_tf = model.get_text_features(**ti)
            tf = _extract_tensor(raw_tf)
            tf = tf / tf.norm(dim=-1, keepdim=True)

        scored = []
        for p, url, src in file_entries:
            try:
                ii = processor(images=Image.open(p).convert("RGB"), return_tensors="pt")
                with torch.no_grad():
                    raw_im = model.get_image_features(**ii)
                    im = _extract_tensor(raw_im)
                    im = im / im.norm(dim=-1, keepdim=True)
                    s = float((im @ tf.T)[0][0])
                scored.append((s, p, url, src))
            except Exception:
                continue

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "image": p.name,
                "url": url,
                "source": src,
                "caption": meta.get(p.name, {}).get("caption", ""),
                "label": meta.get(p.name, {}).get("label", ""),
                "score": round(s, 4),
                "backend": "CLIP",
            }
            for s, p, url, src in scored[:top_k]
        ]
    except Exception as e:
        print("[retrieval_service] search_images exception:", repr(e))
        return fallback_search(query, top_k)


def zero_shot_image(image_path: str, labels: list[str]) -> dict:
    model, processor = _load_clip()
    if model is None:
        return {
            "backend": "fallback",
            "results": [{"label": x, "score": None} for x in labels],
            "message": "Install transformers + torch to enable CLIP zero-shot scoring.",
        }
    try:
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        prompts = [f"a photo of {x}" for x in labels]
        inp = processor(text=prompts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            probs = model(**inp).logits_per_image.softmax(dim=1)[0]
        res = [{"label": x, "score": round(float(p), 4)} for x, p in zip(labels, probs)]
        res.sort(key=lambda x: x["score"], reverse=True)
        return {"backend": "CLIP", "results": res}
    except Exception as e:
        return {"backend": "error", "results": [], "message": str(e)}
