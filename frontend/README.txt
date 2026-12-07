MULTI MODEL AI FRONTEND — REPLACES FRONTEND FILES ONLY

Purpose
- A more accessible interface for the existing FastAPI multimodal backend.
- Keeps the backend routes and analysis functions unchanged.
- Provides camera capture with compressed JPEG frames, image upload, audio recording/upload, video review, history, and access to existing developer modules.
- Uses no external CSS, JavaScript, font CDN, analytics, or cloud API.

Install
1. Back up your current frontend folder.
2. Copy index.html, style.css, and script.js into your project's existing frontend folder, replacing those three files.
3. Do not replace main.py or any services.
4. Start the backend the same way you currently do.
5. Open http://127.0.0.1:8000/ in your browser (or your existing local URL).
6. Allow camera/microphone access when prompted.

Network/data
- When browser and FastAPI are on the same computer, API uploads go to localhost and do not require internet data.
- Camera frames are scaled to a maximum width of 800px and JPEG-compressed before upload.
- The page itself loads only local assets. Model downloads, if not already cached, are separate backend setup activity and may require internet.
- Browser speech playback uses the device/browser speech synthesis engine; installed voices and offline behavior vary by operating system.
- Audio recording is offered only when the browser supports OGG, which the current backend accepts. Browsers that only record WebM are asked to upload WAV, MP3, M4A, OGG or FLAC instead. Audio is sent to /api/analyze/audio only when you select Transcribe audio.

IMPORTANT CURRENT BACKEND LIMITATIONS
- /api/vqa currently returns a placeholder saying a VQA-capable model must be connected. The frontend reports this honestly; it cannot answer image questions with the current implementation.
- The image service uses YOLO object detection and BLIP captioning only if the relevant models load. If they are missing, the result can be a fallback message.
- The existing audio endpoint requires Whisper and FFmpeg. The frontend cannot make a missing dependency work.
- The existing video endpoint samples frames; it is not a real-time hazard detector.
- The existing multimodal fusion service aggregates results and sentiment; it is not safety-aware scene reasoning.
- The current backend does not perform OCR for signs, reliable obstacle distance estimation, traffic/road-crossing analysis, or continuous low-latency navigation.
- No AI system can be guaranteed to work in every environment. This is a prototype and must not be the user's only mobility aid.

Accessibility notes
- High contrast, large controls, keyboard focus styles, skip link, reduced-motion support, live status announcements, and spoken result actions are included.
- Camera/microphone access generally requires localhost or HTTPS.
