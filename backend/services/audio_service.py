from pathlib import Path
import os
import shutil

# ============================================================
# FFmpeg Configuration
# ============================================================

# Ensure FFmpeg is found in PATH or check local WinGet packages
if not shutil.which("ffmpeg"):
    candidate_dirs = [
        r"C:\Users\krish\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.1-full_build\bin",
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"),
        r"C:\Program Files\ffmpeg\bin",
        r"C:\ffmpeg\bin"
    ]
    for c in candidate_dirs:
        if os.path.isdir(c):
            if os.path.exists(os.path.join(c, "ffmpeg.exe")):
                os.environ["PATH"] = c + os.pathsep + os.environ.get("PATH", "")
                break
            # Search subdirectories if it's the WinGet root
            for root, dirs, files in os.walk(c):
                if "ffmpeg.exe" in files:
                    os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                    break

print("FFmpeg detected:", shutil.which("ffmpeg"))


# ============================================================
# Whisper Model
# ============================================================

WHISPER_MODEL = None


def _load_whisper():
    global WHISPER_MODEL

    if WHISPER_MODEL is not None:
        return WHISPER_MODEL

    try:
        import whisper

        print("Loading Whisper model...")

        WHISPER_MODEL = whisper.load_model("base")

        print("Whisper model loaded successfully.")

        return WHISPER_MODEL

    except Exception as e:
        print("Whisper model loading failed:", e)
        return None


# ============================================================
# Audio Transcription
# ============================================================

def transcribe_audio(audio_path):

    path = Path(audio_path)

    # --------------------------------------------------------
    # Check input audio file
    # --------------------------------------------------------

    if not path.exists():
        return {
            "filename": path.name,
            "transcript": f"Audio file not found: {path}",
            "language": None,
            "segments": [],
            "backend": "error"
        }

    # --------------------------------------------------------
    # Check FFmpeg
    # --------------------------------------------------------

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        return {
            "filename": path.name,
            "transcript": (
                "FFmpeg was not found by Python. "
                "Please check the FFmpeg installation."
            ),
            "language": None,
            "segments": [],
            "backend": "error"
        }

    print("Using FFmpeg:", ffmpeg_path)
    print("Audio file:", path)

    # --------------------------------------------------------
    # Load Whisper
    # --------------------------------------------------------

    model = _load_whisper()

    if model is None:
        return {
            "filename": path.name,
            "transcript": (
                "Whisper is not installed or its model "
                "is unavailable."
            ),
            "language": None,
            "segments": [],
            "backend": "fallback"
        }

    # --------------------------------------------------------
    # Transcribe
    # --------------------------------------------------------

    try:

        result = model.transcribe(
            str(path),
            fp16=False
        )

        segments = [
            {
                "start": round(float(segment.get("start", 0)), 2),
                "end": round(float(segment.get("end", 0)), 2),
                "text": segment.get("text", "").strip()
            }
            for segment in result.get("segments", [])
        ]

        transcript = result.get("text", "").strip()
        language = result.get("language")

        print("Transcription completed.")
        print("Detected language:", language)

        return {
            "filename": path.name,
            "transcript": transcript,
            "language": language,
            "segments": segments,
            "backend": "Whisper"
        }

    except Exception as e:

        print("Transcription error:", repr(e))

        return {
            "filename": path.name,
            "transcript": f"Transcription failed: {e}",
            "language": None,
            "segments": [],
            "backend": "error"
        }