(() => {
"use strict";

const $ = id => document.getElementById(id);

const state = {
  stream: null,
  recorder: null,
  chunks: [],
  recordedBlob: null,
  lastText: "",
  lastImageFile: null,
  photoFile: null,
};

const pageInfo = {
  assist: ["Live Vision", "Capture from camera for YOLO11 + YOLO-World detection, BLIP captioning, and Visual Q&A."],
  photo: ["Image & Zero-Shot", "Detect objects, inspect bounding boxes, ask visual questions, and score CLIP zero-shot labels."],
  voice: ["Voice & Audio", "Record or upload speech for Whisper transcription, language detection, and NLP insights."],
  video: ["Video Intelligence", "Analyze sampled video frames with YOLO11 + BLIP and extract Whisper speech timelines."],
  text: ["Text & NLP", "Extract tokens, entities, keywords, sentiment, and BART-Large-CNN AI summaries."],
  search: ["CLIP Image Search", "Find images by natural language meaning across dataset and uploaded images."],
  fusion: ["Multimodal Fusion", "Combine text, image, audio, and video into one unified cross-modal report."],
  history: ["Activity History", "Inspect and manage saved analyses from the local SQLite database."],
};

const esc = value =>
  String(value ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));

function notice(message, type = "") {
  const el = $("globalNotice");
  el.textContent = message;
  el.className = "notice" + (type ? " " + type : "");
  el.hidden = !message;
}

function busy(on, text = "Processing…") {
  $("busyText").textContent = text;
  $("busyOverlay").hidden = !on;
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({ detail: "Server returned an unreadable response." }));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

function setHtml(id, html) { $(id).innerHTML = html; }
function setStatus(id, text) { if ($(id)) $(id).textContent = text; }

function escapeUrl(path) {
  try {
    const u = new URL(path, location.origin);
    return u.origin === location.origin ? u.href : "";
  } catch {
    return "";
  }
}

function showPage(name) {
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === `page-${name}`));
  document.querySelectorAll(".nav[data-page]").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  $("pageTitle").textContent = pageInfo[name][0];
  $("pageSubtitle").textContent = pageInfo[name][1];
  document.title = `${pageInfo[name][0]} | MULTI MODEL AI`;
  notice("");
  if (name === "history") loadHistory();
  if (name === "search" && !$("retrieveResult").innerHTML.trim()) loadGallery();
  window.scrollTo({ top: 0, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

document.querySelectorAll(".nav[data-page]").forEach(btn => {
  btn.addEventListener("click", () => showPage(btn.dataset.page));
});

function speak(text) {
  if (!text || !("speechSynthesis" in window)) {
    notice("Speech playback is not available in this browser.", "error");
    return;
  }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.94;
  const voices = window.speechSynthesis.getVoices();
  const preferred = voices.find(v => /^en(-IN|-US|-GB)?$/i.test(v.lang));
  if (preferred) utterance.voice = preferred;
  window.speechSynthesis.speak(utterance);
}

$("stopSpeechBtn").addEventListener("click", () => {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
});
$("readLastBtn").addEventListener("click", () => speak(state.lastText));

function rememberText(text) {
  state.lastText = String(text || "").trim();
  $("readLastBtn").disabled = !state.lastText;
}

// -------------------------------------------------------------------
// Health & Model Readiness
// -------------------------------------------------------------------
async function checkHealth() {
  try {
    const d = await api("/api/health");
    $("apiDot").className = "status-dot online";
    setStatus("apiStatus", d.status === "ok" ? "Backend connected" : "Backend active");
    const m = d.models || {};
    const chips = [
      ["YOLO11", m.yolo11_loaded],
      ["YOLO-World", m.yolo_world_loaded],
      ["BLIP", m.blip_loaded],
      ["CLIP", m.clip_loaded],
      ["Whisper", m.whisper_loaded],
      ["BART", m.bart_loaded],
      ["NLTK", m.nltk_ready],
    ];
    setHtml(
      "modelStatusList",
      chips
        .map(([label, ok]) => `<span class="model-chip ${ok ? "ready" : "warn"}">${esc(label)}: ${ok ? "Ready" : "Warming"}</span>`)
        .join("")
    );
    const allReady = chips.every(([, ok]) => Boolean(ok));
    if (!allReady) {
      setTimeout(checkHealth, 4000);
    }
  } catch {
    $("apiDot").className = "status-dot offline";
    setStatus("apiStatus", "Backend unavailable");
    setHtml("modelStatusList", `<span class="model-chip warn">Offline</span>`);
  }
}

// -------------------------------------------------------------------
// Image Result Renderer
// -------------------------------------------------------------------
function renderImageResult(d, targetId, statusId, enableLiveActions = false) {
  const objects = Array.isArray(d.objects) ? d.objects : [];
  const caption = d.caption || "Image analyzed.";
  const objSpeech = objects
    .map(o => `${o.label} (${Math.round(Number(o.confidence) * 100)} percent, ${o.zone || "center"})`)
    .join(", ");
  const speech = [caption, objects.length ? `Detected: ${objSpeech}.` : "No objects detected."].join(" ");

  const annotated = d.annotated_url
    ? `<img class="result-image" alt="Annotated detections" src="${esc(escapeUrl(d.annotated_url))}">`
    : "";

  setHtml(targetId, `
    ${annotated}
    <p class="result-lead">${esc(caption)}</p>
    <div class="result-block">
      <h3>OBJECTS DETECTED (${objects.length})</h3>
      ${objects.length
        ? `<div class="tag-list">${objects.map(o =>
            `<span class="tag">${esc(o.label)} · ${Math.round(Number(o.confidence) * 100)}% · ${esc(o.zone || "center")}</span>`
          ).join("")}</div>`
        : `<p class="muted">No objects exceeded the confidence threshold.</p>`}
    </div>
    <div class="data-row"><strong>Vision engines</strong><span>${esc(d.detection_backend || "Unknown")}</span></div>
    <div class="data-row"><strong>Resolution</strong><span>${esc(d.width || "—")} × ${esc(d.height || "—")}</span></div>
  `);

  if (statusId) setStatus(statusId, `${objects.length} detected`);
  rememberText(speech);
  if (enableLiveActions) {
    $("speakResultBtn").disabled = false;
    $("copyResultBtn").disabled = false;
  }
}

// -------------------------------------------------------------------
// 1. Live Vision
// -------------------------------------------------------------------
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    notice("Camera API requires localhost or HTTPS.", "error");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    $("cameraVideo").srcObject = state.stream;
    $("cameraVideo").hidden = false;
    $("cameraSnapshot").hidden = true;
    $("cameraPlaceholder").hidden = true;
    $("cameraState").textContent = "Camera on";
    $("startCameraBtn").disabled = true;
    $("captureBtn").disabled = false;
    $("stopCameraBtn").disabled = false;
    notice("Camera started. Click “Analyze frame” to run detection.", "success");
  } catch (e) {
    notice(`Camera could not start: ${e.message || "permission denied"}.`, "error");
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }
  $("cameraVideo").srcObject = null;
  $("cameraVideo").hidden = true;
  $("cameraState").textContent = "Camera off";
  $("startCameraBtn").disabled = false;
  $("captureBtn").disabled = true;
  $("stopCameraBtn").disabled = true;
  $("cameraPlaceholder").hidden = !$("cameraSnapshot").hidden;
}

function canvasBlob(canvas, quality = 0.72) {
  return new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", quality));
}

async function captureAndAnalyze() {
  const video = $("cameraVideo");
  if (!state.stream || !video.videoWidth) {
    notice("Start the camera and wait for the preview first.", "error");
    return;
  }
  busy(true, "Running YOLO11 / YOLO-World + BLIP…");
  try {
    const maxW = 960;
    const scale = Math.min(1, maxW / video.videoWidth);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.getContext("2d", { alpha: false }).drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await canvasBlob(canvas, 0.78);
    if (!blob) throw new Error("Failed to capture frame.");

    const previewUrl = URL.createObjectURL(blob);
    $("cameraSnapshot").src = previewUrl;
    $("cameraSnapshot").hidden = false;
    $("cameraVideo").hidden = true;
    $("cameraPlaceholder").hidden = true;

    const file = new File([blob], `multi-model-ai-${Date.now()}.jpg`, { type: "image/jpeg" });
    state.lastImageFile = file;

    const fd = new FormData();
    fd.append("file", file, "capture.jpg");
    fd.append("detector", $("liveDetector").value);
    fd.append("classes", $("liveClasses").value.trim());

    const d = await api("/api/analyze/image", { method: "POST", body: fd });
    renderImageResult(d, "assistResult", "resultMode", true);
    notice("Frame analysis complete.", "success");
  } catch (e) {
    notice(e.message, "error");
  } finally {
    busy(false);
  }
}

$("startCameraBtn").addEventListener("click", startCamera);
$("captureBtn").addEventListener("click", captureAndAnalyze);
$("stopCameraBtn").addEventListener("click", stopCamera);
window.addEventListener("pagehide", stopCamera);
$("speakResultBtn").addEventListener("click", () => speak(state.lastText));
$("copyResultBtn").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(state.lastText);
    notice("Description copied to clipboard.", "success");
  } catch {
    notice("Clipboard unavailable.", "error");
  }
});

document.querySelectorAll(".chip-btn[data-q]").forEach(btn => {
  btn.addEventListener("click", () => {
    $("questionInput").value = btn.dataset.q;
    $("questionForm").requestSubmit();
  });
});

$("questionForm").addEventListener("submit", async e => {
  e.preventDefault();
  const question = $("questionInput").value.trim();
  if (!question) { notice("Type a question first.", "error"); return; }
  if (!state.lastImageFile) {
    setHtml("questionResult", `<span class="error-text">Capture a camera frame or upload an image first.</span>`);
    return;
  }
  const fd = new FormData();
  fd.append("file", state.lastImageFile, "question-image.jpg");
  fd.append("question", question);
  setHtml("questionResult", "Analyzing visual question…");
  try {
    const d = await api("/api/vqa", { method: "POST", body: fd });
    setHtml("questionResult", `<strong>${esc(d.answer)}</strong><p class="muted">Engines: ${esc(d.backend)}</p>`);
    if (d.answer) {
      rememberText(d.answer);
      speak(d.answer);
    }
  } catch (err) {
    setHtml("questionResult", `<span class="error-text">${esc(err.message)}</span>`);
  }
});

// -------------------------------------------------------------------
// 2. Image & Zero-Shot Studio
// -------------------------------------------------------------------
$("photoFile").addEventListener("change", () => {
  const f = $("photoFile").files[0];
  if (!f) return;
  state.photoFile = f;
  state.lastImageFile = f;
  $("photoPreview").src = URL.createObjectURL(f);
  $("photoPreview").hidden = false;
  setStatus("photoStatus", f.name);
});

$("analyzePhotoBtn").addEventListener("click", async () => {
  const f = $("photoFile").files[0] || state.photoFile;
  if (!f) { notice("Choose an image first.", "error"); return; }
  const fd = new FormData();
  fd.append("file", f);
  fd.append("detector", $("photoDetector").value);
  fd.append("classes", $("photoClasses").value.trim());
  busy(true, "Detecting objects & generating caption…");
  setStatus("photoStatus", "Processing");
  try {
    const d = await api("/api/analyze/image", { method: "POST", body: fd });
    renderImageResult(d, "photoResult", "photoStatus", false);
  } catch (e) {
    setHtml("photoResult", `<p class="error-text">${esc(e.message)}</p>`);
    setStatus("photoStatus", "Failed");
  } finally {
    busy(false);
  }
});

$("zeroBtn").addEventListener("click", async () => {
  const f = $("photoFile").files[0] || state.photoFile;
  const labels = $("zeroLabels").value.split(",").map(x => x.trim()).filter(Boolean);
  if (!f) { notice("Choose an image first.", "error"); return; }
  if (labels.length < 2) { notice("Enter at least two comma-separated labels.", "error"); return; }
  const fd = new FormData();
  fd.append("file", f);
  fd.append("labels", JSON.stringify(labels));
  busy(true, "Scoring labels with CLIP…");
  try {
    const d = await api("/api/zero-shot", { method: "POST", body: fd });
    const rows = (d.results || []).map(r => {
      const pct = r.score == null ? 0 : Math.round(r.score * 1000) / 10;
      return `
        <div class="bar-row">
          <div class="bar-head"><strong>${esc(r.label)}</strong><span>${r.score == null ? "N/A" : `${pct}%`}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        </div>
      `;
    }).join("");
    setHtml("zeroResult", `<p class="muted">Backend: ${esc(d.backend)}</p>${rows}`);
  } catch (e) {
    setHtml("zeroResult", `<p class="error-text">${esc(e.message)}</p>`);
  } finally {
    busy(false);
  }
});

$("photoVqaForm").addEventListener("submit", async e => {
  e.preventDefault();
  const f = $("photoFile").files[0] || state.photoFile;
  const q = $("photoQuestionInput").value.trim();
  if (!f) { notice("Choose an image first.", "error"); return; }
  if (!q) { notice("Type a question first.", "error"); return; }
  const fd = new FormData();
  fd.append("file", f);
  fd.append("question", q);
  setHtml("photoVqaResult", "Thinking…");
  try {
    const d = await api("/api/vqa", { method: "POST", body: fd });
    setHtml("photoVqaResult", `<strong>${esc(d.answer)}</strong><p class="muted">Engines: ${esc(d.backend)}</p>`);
  } catch (err) {
    setHtml("photoVqaResult", `<span class="error-text">${esc(err.message)}</span>`);
  }
});

// -------------------------------------------------------------------
// 3. Voice & Audio
// -------------------------------------------------------------------
let recordedFile = null;

$("recordBtn").addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    notice("Browser recording unsupported; please upload an audio file.", "error");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/ogg", "audio/mp4", "audio/wav"];
    const supported = mimeCandidates.find(t => MediaRecorder.isTypeSupported(t));
    state.chunks = [];
    state.recorder = new MediaRecorder(stream, supported ? { mimeType: supported } : {});
    state.recorder.ondataavailable = e => { if (e.data && e.data.size) state.chunks.push(e.data); };
    state.recorder.onstop = () => {
      const type = state.recorder.mimeType || supported || "audio/webm";
      state.recordedBlob = new Blob(state.chunks, { type });
      const ext = type.includes("ogg") ? ".ogg" : type.includes("mp4") ? ".m4a" : type.includes("wav") ? ".wav" : ".webm";
      recordedFile = new File([state.recordedBlob], `multi-model-ai-recording${ext}`, { type });
      $("audioPreview").src = URL.createObjectURL(state.recordedBlob);
      $("audioPreview").hidden = false;
      setStatus("recordState", `Recording ready (${(recordedFile.size / 1024).toFixed(0)} KB). Click “Transcribe audio”.`);
      stream.getTracks().forEach(t => t.stop());
    };
    state.recorder.start();
    $("recordBtn").disabled = true;
    $("stopRecordBtn").disabled = false;
    setStatus("recordState", "Recording… Speak clearly, then press Stop.");
  } catch (e) {
    notice(`Microphone error: ${e.message || "permission denied"}.`, "error");
  }
});

$("stopRecordBtn").addEventListener("click", () => {
  if (state.recorder && state.recorder.state !== "inactive") {
    state.recorder.stop();
    $("recordBtn").disabled = false;
    $("stopRecordBtn").disabled = true;
  }
});

$("transcribeBtn").addEventListener("click", async () => {
  const f = $("audioFile").files[0] || recordedFile;
  if (!f) { notice("Record audio or select a file first.", "error"); return; }
  const fd = new FormData();
  fd.append("file", f, f.name);
  busy(true, "Transcribing with Whisper…");
  setStatus("audioStatus", "Processing");
  try {
    const d = await api("/api/analyze/audio", { method: "POST", body: fd });
    const transcript = d.transcript || "No speech detected in audio.";
    const segs = (d.segments || []).map(s => `<div class="timeline-row"><time>${esc(s.start)}s</time><span>${esc(s.text)}</span></div>`).join("");
    const nlpHtml = d.nlp
      ? `<div class="data-row"><strong>Sentiment</strong><span>${esc(d.nlp.sentiment)}</span></div>
         <div class="data-row"><strong>Keywords</strong><span>${esc((d.nlp.keywords || []).join(", ") || "None")}</span></div>`
      : "";
    setHtml("audioResult", `
      <p class="result-lead">${esc(transcript)}</p>
      <div class="data-row"><strong>Language</strong><span>${esc(d.language || "Unknown")}</span></div>
      <div class="data-row"><strong>Duration</strong><span>${esc(d.duration || 0)} s</span></div>
      <div class="data-row"><strong>Backend</strong><span>${esc(d.backend || "Unknown")}</span></div>
      ${nlpHtml}
      ${segs ? `<div class="result-block"><h3>TIMESTAMPED SEGMENTS</h3><div class="timeline">${segs}</div></div>` : ""}
    `);
    rememberText(transcript);
    $("speakTranscriptBtn").disabled = !d.transcript;
    setStatus("audioStatus", "Complete");
  } catch (e) {
    setHtml("audioResult", `<p class="error-text">${esc(e.message)}</p>`);
    setStatus("audioStatus", "Failed");
  } finally {
    busy(false);
  }
});

$("speakTranscriptBtn").addEventListener("click", () => speak(state.lastText));

// -------------------------------------------------------------------
// 4. Video Intelligence
// -------------------------------------------------------------------
$("videoFile").addEventListener("change", () => {
  const f = $("videoFile").files[0];
  if (!f) return;
  $("videoPreview").src = URL.createObjectURL(f);
  $("videoPreview").hidden = false;
});

$("analyzeVideoBtn").addEventListener("click", async () => {
  const f = $("videoFile").files[0];
  if (!f) { notice("Choose a video file first.", "error"); return; }
  const fd = new FormData();
  fd.append("file", f);
  busy(true, "Analyzing video frames, captions & audio…");
  setStatus("videoStatus", "Processing");
  try {
    const d = await api("/api/analyze/video", { method: "POST", body: fd });
    const events = Array.isArray(d.events) ? d.events : [];
    const caps = (d.keyframe_captions || []).map(c => `<div class="timeline-row"><time>${esc(c.time)}s</time><span>${esc(c.caption)}</span></div>`).join("");
    setHtml("videoResult", `
      <p class="result-lead">${esc(d.duration || 0)}s video · ${(d.unique_objects || []).length} unique object classes</p>
      <div class="data-row"><strong>Engines</strong><span>${esc(d.backend || "Unknown")}</span></div>
      <div class="data-row"><strong>Objects seen</strong><span>${esc((d.unique_objects || []).join(", ") || "None")}</span></div>
      ${d.transcript ? `<div class="result-block"><h3>AUDIO TRANSCRIPT (${esc(d.audio_language || "auto")})</h3><p>${esc(d.transcript)}</p></div>` : ""}
      ${caps ? `<div class="result-block"><h3>KEYFRAME SCENE CAPTIONS</h3><div class="timeline">${caps}</div></div>` : ""}
      <div class="result-block">
        <h3>FRAME TIMELINE</h3>
        <div class="timeline">${events.map(e => `<div class="timeline-row"><time>${esc(e.time)}s</time><span>${esc(e.description)}</span></div>`).join("") || "<p class='muted'>No events.</p>"}</div>
      </div>
    `);
    rememberText((d.keyframe_captions?.[0]?.caption || "") + " " + (d.transcript || ""));
    setStatus("videoStatus", "Complete");
  } catch (e) {
    setHtml("videoResult", `<p class="error-text">${esc(e.message)}</p>`);
    setStatus("videoStatus", "Failed");
  } finally {
    busy(false);
  }
});

// -------------------------------------------------------------------
// 5. Text & NLP
// -------------------------------------------------------------------
$("textAnalyzeBtn").addEventListener("click", async () => {
  const text = $("textInput").value.trim();
  if (!text) { notice("Enter some text first.", "error"); return; }
  busy(true, "Running NLP & BART summarization…");
  setStatus("textStatus", "Processing");
  try {
    const d = await api("/api/analyze/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, use_ai_summary: $("textAiSummary").checked }),
    });
    const sentClass = d.sentiment === "Positive" ? "pill-pos" : d.sentiment === "Negative" ? "pill-neg" : "";
    const entitiesHtml = (d.entities || []).length
      ? `<div class="tag-list">${d.entities.map(x => `<span class="tag">${esc(x.text)} · ${esc(x.label)}</span>`).join("")}</div>`
      : `<span class="muted">None detected</span>`;
    const keywordsHtml = (d.keywords || []).length
      ? `<div class="tag-list">${d.keywords.map(k => `<span class="tag">${esc(k)}</span>`).join("")}</div>`
      : `<span class="muted">None</span>`;
    setHtml("textResult", `
      <p class="result-lead">${esc(d.summary || "No summary generated.")}</p>
      <div class="data-row"><strong>Sentiment</strong><span><span class="pill ${sentClass}">${esc(d.sentiment)}</span></span></div>
      <div class="data-row"><strong>Stats</strong><span>${esc(d.word_count)} words · ${esc(d.sentence_count)} sentences · ${esc(d.token_count)} tokens</span></div>
      <div class="data-row"><strong>Engines</strong><span>${esc(d.backend)}</span></div>
      <div class="result-block"><h3>KEYWORDS</h3>${keywordsHtml}</div>
      <div class="result-block"><h3>ENTITIES</h3>${entitiesHtml}</div>
    `);
    rememberText(d.summary || text);
    setStatus("textStatus", "Complete");
  } catch (e) {
    setHtml("textResult", `<p class="error-text">${esc(e.message)}</p>`);
    setStatus("textStatus", "Failed");
  } finally {
    busy(false);
  }
});

// -------------------------------------------------------------------
// 6. CLIP Image Search & Gallery
// -------------------------------------------------------------------
async function loadGallery() {
  setHtml("retrieveResult", `<p class="muted">Loading indexed images…</p>`);
  try {
    const d = await api("/api/dataset");
    const imgs = d.images || [];
    if (!imgs.length) {
      setHtml("retrieveResult", `<p class="muted">No images found yet. Analyze a photo or add images to <code>data/images</code>.</p>`);
      return;
    }
    setHtml("retrieveResult", imgs.slice(0, 24).map(r => `
      <article class="gallery-card">
        <img src="${esc(escapeUrl(r.url))}" alt="${esc(r.caption || r.image)}" loading="lazy">
        <strong>${esc(r.image)}</strong>
        <span class="pill">${esc(r.source)}</span>
      </article>
    `).join(""));
  } catch (e) {
    setHtml("retrieveResult", `<p class="error-text">${esc(e.message)}</p>`);
  }
}

$("loadGalleryBtn").addEventListener("click", loadGallery);

$("retrieveForm").addEventListener("submit", async e => {
  e.preventDefault();
  const query = $("retrieveInput").value.trim();
  if (!query) { notice("Enter a search query.", "error"); return; }
  busy(true, "Searching images with CLIP…");
  try {
    const d = await api("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 9 }),
    });
    const results = d.results || [];
    setHtml("retrieveResult", results.length
      ? results.map(r => `
          <article class="gallery-card">
            <img src="${esc(escapeUrl(r.url))}" alt="${esc(r.caption || r.image)}" loading="lazy">
            <strong>${esc(r.image)}</strong>
            ${r.caption ? `<p class="muted">${esc(r.caption)}</p>` : ""}
            <div class="button-row">
              <span class="pill pill-soft">Score: ${esc(r.score)}</span>
              <span class="pill">${esc(r.backend)}</span>
            </div>
          </article>
        `).join("")
      : `<p class="muted">No matching images found.</p>`);
  } catch (err) {
    setHtml("retrieveResult", `<p class="error-text">${esc(err.message)}</p>`);
  } finally {
    busy(false);
  }
});

// -------------------------------------------------------------------
// 7. Multimodal Fusion
// -------------------------------------------------------------------
$("fusionBtn").addEventListener("click", async () => {
  const fd = new FormData();
  const text = $("fusionText").value.trim();
  if (text) fd.append("text", text);
  for (const [id, key] of [["fusionImage", "image"], ["fusionAudio", "audio"], ["fusionVideo", "video"]]) {
    const f = $(id).files[0];
    if (f) fd.append(key, f);
  }
  if (!text && !["fusionImage", "fusionAudio", "fusionVideo"].some(id => $(id).files[0])) {
    notice("Provide at least one modality input.", "error");
    return;
  }
  busy(true, "Running cross-modal fusion…");
  setStatus("fusionStatus", "Processing");
  try {
    const d = await api("/api/multimodal", { method: "POST", body: fd });
    const f = d.fusion || {};
    const shared = (f.shared_concepts || []).map(c => `<span class="tag">${esc(c)}</span>`).join("");
    const align = (f.temporal_alignment || []).map(a =>
      `<div class="timeline-row"><time>${esc(a.time)}s</time><span>${esc(a.visual_event)}${a.speech ? ` — Speech: "${esc(a.speech)}"` : ""}</span></div>`
    ).join("");
    setHtml("fusionResult", `
      <p class="result-lead">${esc(f.unified_summary || "Fusion complete.")}</p>
      <div class="data-row"><strong>Modalities</strong><span>${esc((d.modalities_used || []).join(", "))}</span></div>
      <div class="data-row"><strong>Combined sentiment</strong><span>${esc(f.combined_sentiment || "Neutral")}</span></div>
      <div class="data-row"><strong>Summary engine</strong><span>${esc(f.summary_backend || "synthesis")}</span></div>
      <div class="result-block"><h3>SHARED CROSS-MODAL CONCEPTS</h3>${shared ? `<div class="tag-list">${shared}</div>` : `<p class="muted">No overlapping terms detected across modalities.</p>`}</div>
      ${align ? `<div class="result-block"><h3>TEMPORAL ALIGNMENT</h3><div class="timeline">${align}</div></div>` : ""}
      <details><summary>Inspect full JSON payload</summary><pre>${esc(JSON.stringify(d, null, 2))}</pre></details>
    `);
    rememberText(f.unified_summary || "");
    setStatus("fusionStatus", "Complete");
  } catch (e) {
    setHtml("fusionResult", `<p class="error-text">${esc(e.message)}</p>`);
    setStatus("fusionStatus", "Failed");
  } finally {
    busy(false);
  }
});

// -------------------------------------------------------------------
// 8. Activity History
// -------------------------------------------------------------------
async function loadHistory() {
  const mod = $("historyFilter").value;
  setHtml("historyResult", `<p class="muted">Loading saved records…</p>`);
  try {
    const d = await api(`/api/history?modality=${encodeURIComponent(mod)}&limit=30`);
    const items = d.items || [];
    if (!items.length) {
      setHtml("historyResult", `<p class="muted">No saved analyses for this filter.</p>`);
      return;
    }
    setHtml("historyResult", `<div class="result-list">${items.map(item => {
      const payload = item.result || {};
      const summary = payload.caption || payload.summary || payload.transcript || payload.fusion?.unified_summary || `${payload.duration ?? ""}s video`;
      return `
        <article class="result-item">
          <div class="result-item-head">
            <div>
              <span class="pill pill-soft">${esc(item.modality || "analysis")}</span>
              <strong>${esc(item.filename || "Direct input")}</strong>
            </div>
            <button class="btn btn-quiet delete-history-btn" type="button" data-id="${esc(item.id)}">Delete</button>
          </div>
          ${summary ? `<p>${esc(summary)}</p>` : ""}
          <p class="muted">${esc(item.created_at || "")}</p>
          <details><summary>View raw JSON</summary><pre>${esc(JSON.stringify(payload, null, 2))}</pre></details>
        </article>
      `;
    }).join("")}</div>`);

    document.querySelectorAll(".delete-history-btn").forEach(btn => {
      btn.addEventListener("click", async () => {
        try {
          await api(`/api/history/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
          loadHistory();
        } catch (err) {
          notice(err.message, "error");
        }
      });
    });
  } catch (e) {
    setHtml("historyResult", `<p class="error-text">${esc(e.message)}</p>`);
  }
}

$("refreshHistoryBtn").addEventListener("click", loadHistory);
$("historyFilter").addEventListener("change", loadHistory);
$("clearHistoryBtn").addEventListener("click", async () => {
  try {
    await api("/api/history", { method: "DELETE" });
    loadHistory();
    notice("Activity history cleared.", "success");
  } catch (e) {
    notice(e.message, "error");
  }
});

checkHealth();
})();
