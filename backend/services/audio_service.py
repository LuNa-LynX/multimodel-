"""
audio_service.py

Speech-to-text and audio intelligence using OpenAI Whisper + FFmpeg + text_service.
"""

from pathlib import Path
import os
import shutil
import threading

from .text_service import analyze_text

_AUDIO_LOCK = threading.Lock()
WHISPER_MODEL = None


def _detect_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidate_dirs = [
        r"C:\Users\krish\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.1-full_build\bin",
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"),
        r"C:\Program Files\ffmpeg\bin",
        r"C:\ffmpeg\bin",
    ]
    for c in candidate_dirs:
        if os.path.isdir(c):
            if os.path.exists(os.path.join(c, "ffmpeg.exe")):
                os.environ["PATH"] = c + os.pathsep + os.environ.get("PATH", "")
                return shutil.which("ffmpeg")
            for root, _, files in os.walk(c):
                if "ffmpeg.exe" in files:
                    os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                    return shutil.which("ffmpeg")
    return None


FFMPEG_PATH = _detect_ffmpeg()
print("FFmpeg detected:", FFMPEG_PATH)


def _load_whisper():
    global WHISPER_MODEL
    if WHISPER_MODEL is not None:
        return WHISPER_MODEL
    with _AUDIO_LOCK:
        if WHISPER_MODEL is not None:
            return WHISPER_MODEL
        try:
            import whisper
            print("[audio_service] Loading Whisper base model...")
            WHISPER_MODEL = whisper.load_model("base")
            print("[audio_service] Whisper model loaded successfully.")
            return WHISPER_MODEL
        except Exception as e:
            print("[audio_service] Whisper load failed:", repr(e))
            return None


def warmup_audio():
    _load_whisper()


def get_audio_status() -> dict:
    return {
        "ffmpeg_detected": shutil.which("ffmpeg") is not None,
        "whisper_loaded": WHISPER_MODEL is not None,
    }


def transcribe_audio(audio_path: str) -> dict:
    path = Path(audio_path)
    if not path.exists():
        return {
            "filename": path.name,
            "transcript": f"Audio file not found: {path}",
            "language": None,
            "segments": [],
            "duration": 0.0,
            "nlp": None,
            "backend": "error",
        }

    ffmpeg_path = shutil.which("ffmpeg") or _detect_ffmpeg()
    if ffmpeg_path is None:
        return {
            "filename": path.name,
            "transcript": "FFmpeg was not found by Python. Please check the FFmpeg installation.",
            "language": None,
            "segments": [],
            "duration": 0.0,
            "nlp": None,
            "backend": "error",
        }

    model = _load_whisper()
    if model is None:
        return {
            "filename": path.name,
            "transcript": "Whisper is not installed or its model is unavailable.",
            "language": None,
            "segments": [],
            "duration": 0.0,
            "nlp": None,
            "backend": "fallback",
        }

    try:
        result = model.transcribe(str(path), fp16=False)
        segments = [
            {
                "start": round(float(seg.get("start", 0)), 2),
                "end": round(float(seg.get("end", 0)), 2),
                "text": seg.get("text", "").strip(),
            }
            for seg in result.get("segments", [])
        ]
        transcript = result.get("text", "").strip()
        language = result.get("language")
        duration = round(max((s["end"] for s in segments), default=0.0), 2)
        nlp_info = analyze_text(transcript, use_ai_summary=True) if transcript else None

        return {
            "filename": path.name,
            "transcript": transcript,
            "language": language,
            "segments": segments,
            "duration": duration,
            "nlp": nlp_info,
            "backend": "Whisper",
        }
    except Exception as e:
        print("[audio_service] Transcription error:", repr(e))
        return {
            "filename": path.name,
            "transcript": f"Transcription failed: {e}",
            "language": None,
            "segments": [],
            "duration": 0.0,
            "nlp": None,
            "backend": "error",
        }
