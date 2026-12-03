from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parent.parent.parent
IMAGE_DIR = ROOT / 'data' / 'images'
UPLOADS_IMAGE_DIR = ROOT / 'uploads' / 'images'
METADATA = ROOT / 'data' / 'metadata.csv'

CLIP_MODEL = None
CLIP_PROCESSOR = None

def _load_clip():
    global CLIP_MODEL, CLIP_PROCESSOR
    if CLIP_MODEL is not None and CLIP_PROCESSOR is not None:
        return CLIP_MODEL, CLIP_PROCESSOR
    try:
        from transformers import CLIPModel, CLIPProcessor
        model_id = 'openai/clip-vit-base-patch32'
        CLIP_MODEL = CLIPModel.from_pretrained(model_id)
        CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_id)
        return CLIP_MODEL, CLIP_PROCESSOR
    except Exception as e:
        print("[retrieval_service] CLIP load failed:", e)
        return None, None

def _rows():
    if not METADATA.exists():
        return []
    with open(METADATA, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def fallback_search(query, top_k=6):
    qw = set(re.findall(r'\w+', query.lower()))
    scored = []
    for row in _rows():
        text = ' '.join([
            row.get('image', ''),
            row.get('caption', ''),
            row.get('label', ''),
            row.get('transcript', '')
        ]).lower()
        words = set(re.findall(r'\w+', text))
        score = len(qw & words) / max(1, len(qw))
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            'image': r.get('image', ''),
            'url': f"/dataset/images/{r.get('image', '')}",
            'caption': r.get('caption', ''),
            'label': r.get('label', ''),
            'score': round(s, 3),
            'backend': 'metadata matching'
        }
        for s, r in scored[:top_k]
    ]

def _get_search_files():
    valid_exts = {'.jpg', '.jpeg', '.png', '.webp'}
    # First check data/images
    if IMAGE_DIR.exists():
        data_files = [(p, f"/dataset/images/{p.name}") for p in IMAGE_DIR.iterdir() if p.suffix.lower() in valid_exts]
        if data_files:
            return data_files
    # If data/images is empty, fall back to uploads/images
    if UPLOADS_IMAGE_DIR.exists():
        upload_files = [(p, f"/uploads/images/{p.name}") for p in UPLOADS_IMAGE_DIR.iterdir() if p.suffix.lower() in valid_exts]
        if upload_files:
            return upload_files
    return []

def _extract_tensor(output):
    if hasattr(output, 'pooler_output') and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, 'last_hidden_state') and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0, :]
    if isinstance(output, (list, tuple)):
        return output[0]
    return output

def search_images(query, top_k=6):
    model, processor = _load_clip()
    if model is None:
        return fallback_search(query, top_k)
    try:
        import torch
        from PIL import Image

        file_entries = _get_search_files()
        if not file_entries:
            return fallback_search(query, top_k)

        ti = processor(text=[query], return_tensors='pt', padding=True)
        with torch.no_grad():
            raw_tf = model.get_text_features(**ti)
            tf = _extract_tensor(raw_tf)
            tf = tf / tf.norm(dim=-1, keepdim=True)

        scored = []
        for p, url in file_entries:
            try:
                ii = processor(images=Image.open(p).convert('RGB'), return_tensors='pt')
                with torch.no_grad():
                    raw_im = model.get_image_features(**ii)
                    im = _extract_tensor(raw_im)
                    im = im / im.norm(dim=-1, keepdim=True)
                    s = float((im @ tf.T)[0][0])
                scored.append((s, p, url))
            except Exception:
                continue

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                'image': p.name,
                'url': url,
                'caption': '',
                'label': '',
                'score': round(s, 4),
                'backend': 'CLIP'
            }
            for s, p, url in scored[:top_k]
        ]
    except Exception as e:
        print("[retrieval_service] search_images exception:", e)
        return fallback_search(query, top_k)

def zero_shot_image(image_path, labels):
    model, processor = _load_clip()
    if model is None:
        return {
            'backend': 'fallback',
            'results': [{'label': x, 'score': None} for x in labels],
            'message': 'Install transformers + torch to enable CLIP zero-shot scoring.'
        }
    try:
        import torch
        from PIL import Image

        image = Image.open(image_path).convert('RGB')
        prompts = [f'a photo of {x}' for x in labels]
        inp = processor(text=prompts, images=image, return_tensors='pt', padding=True)
        with torch.no_grad():
            probs = model(**inp).logits_per_image.softmax(dim=1)[0]
        res = [{'label': x, 'score': round(float(p), 4)} for x, p in zip(labels, probs)]
        res.sort(key=lambda x: x['score'], reverse=True)
        return {'backend': 'CLIP', 'results': res}
    except Exception as e:
        return {'backend': 'error', 'results': [], 'message': str(e)}
