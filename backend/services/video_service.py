from pathlib import Path
import cv2
from .image_service import _load_yolo

def analyze_video(video_path, sample_every_seconds=2.0, max_frames=30):
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            'filename': path.name,
            'error': 'Could not open video.',
            'duration': 0,
            'fps': 0,
            'events': []
        }

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = count / fps if fps else 0
    model = _load_yolo()
    events = []
    t = 0.0
    processed = 0

    while t <= duration and processed < max_frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        labels = []
        if model:
            try:
                r = model.predict(source=frame, conf=0.30, verbose=False)[0]
                names = r.names
                labels = sorted(set(
                    names.get(int(b.cls[0]), str(int(b.cls[0]))) if isinstance(names, dict)
                    else names[int(b.cls[0])]
                    for b in r.boxes
                ))
            except Exception:
                labels = []

        if labels:
            desc = f"Detected: {', '.join(labels)}"
        elif model:
            desc = "Frame sampled (no objects above threshold)"
        else:
            desc = "Frame sampled; install YOLO for object-level events."

        events.append({
            'time': round(t, 2),
            'objects': labels,
            'description': desc
        })
        processed += 1
        t += sample_every_seconds

    cap.release()
    return {
        'filename': path.name,
        'duration': round(duration, 2),
        'fps': round(fps, 2),
        'sample_interval': sample_every_seconds,
        'events': events,
        'backend': 'YOLO + OpenCV' if model else 'OpenCV fallback'
    }
