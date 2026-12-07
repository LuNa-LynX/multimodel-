# MULTI MODEL AI

Unified local Multimodal AI suite built with FastAPI, HTML/CSS/JavaScript, SQLite, and Python AI models.

## Features & Models
- **Live Vision & Image Studio:** YOLO11n + YOLO-World open-vocabulary object detection (with custom classes and pure-PyTorch NMS fallback), BLIP (`Salesforce/blip-image-captioning-base`) scene captioning, and grounded Visual Question Answering (YOLO + BLIP + CLIP).
- **Voice & Audio:** OpenAI Whisper (`base`) + FFmpeg speech-to-text with language detection, timestamped segments, and automatic NLP sentiment/summary.
- **Video Intelligence:** OpenCV frame sampling + YOLO11 object timeline + BLIP keyframe captions + FFmpeg/Whisper audio-track transcription.
- **Text & NLP:** NLTK tokenization/POS/lemmatization/entities (with optional spaCy) + `facebook/bart-large-cnn` abstractive AI summarization + sentiment scoring.
- **CLIP Search & Zero-Shot:** OpenAI CLIP (`openai/clip-vit-base-patch32`) semantic text-to-image retrieval across `data/images/` and `uploads/images/`, plus zero-shot classification.
- **Multimodal Fusion & History:** Cross-modal concept overlap, combined sentiment, temporal alignment, BART unified synthesis, and SQLite activity history.

## Run (Windows)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/
