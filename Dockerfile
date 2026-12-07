FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    XDG_CACHE_HOME=/app/.cache

WORKDIR /app

# System libraries required by OpenCV, Whisper (FFmpeg), and git-based pip packages (CLIP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ai.txt setup_nltk.py ./

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -r requirements-ai.txt torchvision && \
    pip install --no-cache-dir git+https://github.com/openai/CLIP.git && \
    python setup_nltk.py

COPY . .

RUN mkdir -p uploads/images uploads/audio uploads/video uploads/results data/images database .cache && \
    chmod -R 777 /app/uploads /app/database /app/.cache

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
