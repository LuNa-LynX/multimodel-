"""
video_service.py

Multimodal video intelligence:
- OpenCV frame sampling + YOLO11 object detection per sampled frame.
- BLIP scene captioning on representative keyframes.
- FFmpeg audio-track extraction + Whisper speech transcription when audio is present.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
from PIL import Image

from .image_service import _load_yolo, _generate_caption
from .audio_service import transcribe_audio


def _extract_audio_from_video(video_path: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    tmp_wav = Path(tempfile.gettempdir()) / f"{video_path.stem}_audio.wav"
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 1024:
            return tmp_wav
    except Exception:
        pass
    try:
        tmp_wav.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def analyze_video(video_path: str, sample_every_seconds: float = 2.0, max_frames: int = 30) -> dict:
    try:
        import cv2
    except Exception as e:
        return {
            "filename": Path(video_path).name,
            "error": f"OpenCV unavailable: {e}",
            "duration": 0,
            "fps": 0,
            "events": [],
            "keyframe_captions": [],
            "transcript": "",
            "audio_segments": [],
            "backend": "fallback",
        }
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "filename": path.name,
            "error": "Could not open video.",
            "duration": 0,
            "fps": 0,
            "events": [],
            "keyframe_captions": [],
            "transcript": "",
            "audio_segments": [],
            "backend": "error",
        }

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = count / fps if fps else 0.0

    model = _load_yolo()
    sampled_frames: list[tuple[float, any]] = []
    events: list[dict] = []
    all_objects: set[str] = set()
    t = 0.0
    processed = 0

    while t <= duration and processed < max_frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        sampled_frames.append((round(t, 2), frame))
        labels = []
        if model is not None:
            try:
                r = model.predict(source=frame, conf=0.28, verbose=False)[0]
                names = r.names
                labels = sorted(set(
                    names.get(int(b.cls[0]), str(int(b.cls[0]))) if isinstance(names, dict)
                    else names[int(b.cls[0])]
                    for b in r.boxes
                ))
            except Exception:
                labels = []

        all_objects.update(labels)
        if labels:
            desc = f"Detected: {', '.join(labels)}"
        elif model is not None:
            desc = "Frame sampled (no objects above threshold)"
        else:
            desc = "Frame sampled (YOLO unavailable)"

        events.append({
            "time": round(t, 2),
            "objects": labels,
            "description": desc,
        })
        processed += 1
        t += sample_every_seconds

    cap.release()

    # BLIP captions for up to 3 representative keyframes (start, middle, end)
    keyframe_captions = []
    if sampled_frames:
        indices = sorted({0, len(sampled_frames) // 2, len(sampled_frames) - 1})
        for idx in indices:
            ts, bgr_frame = sampled_frames[idx]
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            cap_text = _generate_caption(pil_img)
            if cap_text:
                keyframe_captions.append({"time": ts, "caption": cap_text})
                for ev in events:
                    if ev["time"] == ts:
                        ev["caption"] = cap_text

    # Optional audio track transcription
    transcript = ""
    audio_segments = []
    audio_language = None
    wav_path = _extract_audio_from_video(path)
    if wav_path is not None:
        try:
            ar = transcribe_audio(str(wav_path))
            if ar.get("backend") == "Whisper":
                transcript = ar.get("transcript", "")
                audio_segments = ar.get("segments", [])
                audio_language = ar.get("language")
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass

    engines = ["OpenCV"]
    if model is not None:
        engines.append("YOLO11")
    if keyframe_captions:
        engines.append("BLIP")
    if transcript:
        engines.append("Whisper")

    return {
        "filename": path.name,
        "duration": round(duration, 2),
        "fps": round(fps, 2),
        "sample_interval": sample_every_seconds,
        "unique_objects": sorted(all_objects),
        "keyframe_captions": keyframe_captions,
        "transcript": transcript,
        "audio_language": audio_language,
        "audio_segments": audio_segments,
        "events": events,
        "backend": " + ".join(engines),
    }
