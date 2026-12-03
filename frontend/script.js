(() => {
"use strict";
const $ = id => document.getElementById(id);
const state = { stream:null, recorder:null, chunks:[], recordedBlob:null, lastText:"", lastImageFile:null, busy:false };
const pageInfo = {
  assist:["Live assistant","Capture what is around you and hear a description."],
  photo:["Describe a photo","Get a caption and the objects detected by your existing image model."],
  voice:["Voice & audio","Transcribe an audio clip with the existing local audio service."],
  video:["Video review","Review sampled frames from a short video."],
  history:["Recent activity","Review analyses saved by your backend."],
  advanced:["Existing AI modules","Access the additional backend features without replacing them."]
};
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function notice(message, type="") {
  const el=$("globalNotice"); el.textContent=message; el.className="notice "+type; el.hidden=!message;
}
function busy(on, text="Working…") { state.busy=on; $("busyText").textContent=text; $("busyOverlay").hidden=!on; }
async function api(url, options={}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(()=>({detail:"The server returned an unreadable response."}));
  if(!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}
function setHtml(id, html) { $(id).innerHTML=html; }
function setStatus(id, text) { if($(id)) $(id).textContent=text; }
function showPage(name) {
  document.querySelectorAll(".page").forEach(p=>p.classList.toggle("active",p.id===`page-${name}`));
  document.querySelectorAll(".nav[data-page]").forEach(b=>b.classList.toggle("active",b.dataset.page===name));
  $("pageTitle").textContent=pageInfo[name][0]; $("pageSubtitle").textContent=pageInfo[name][1];
  notice(""); if(name==="history") loadHistory();
  window.scrollTo({top:0,behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth"});
}
document.querySelectorAll(".nav[data-page]").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.page)));

function speak(text) {
  if(!text || !("speechSynthesis" in window)){notice("Speech playback is not available in this browser. The text is still shown on screen.","error");return;}
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate=0.92; utterance.pitch=1; utterance.volume=1;
  const voices=window.speechSynthesis.getVoices();
  const preferred=voices.find(v=>/^en(-IN)?$/i.test(v.lang)) || voices.find(v=>/^ta/i.test(v.lang));
  if(preferred) utterance.voice=preferred;
  window.speechSynthesis.speak(utterance);
}
$("stopSpeechBtn").addEventListener("click",()=>{if("speechSynthesis" in window)window.speechSynthesis.cancel();});
$("readLastBtn").addEventListener("click",()=>speak(state.lastText));
function rememberText(text) {
  state.lastText=String(text||"").trim();
  $("readLastBtn").disabled=!state.lastText;
}
function escapeUrl(path) {
  // Backend returns local relative paths. Resolve them against this same origin.
  try { const u=new URL(path, location.origin); return u.origin===location.origin ? u.href : ""; } catch { return ""; }
}
function renderImageResult(d, targetId, statusId) {
  const objects = Array.isArray(d.objects) ? d.objects : [];
  const caption = d.caption || "No caption was returned by the image model.";
  const objText = objects.map(o =>
    `${o.label}${Number.isFinite(Number(o.confidence))
      ? ` (${Math.round(Number(o.confidence)*100)}%)` : ""}`
  ).join(", ");

  const ocr = (d.ocr_text || "").trim();
  const ocrSentence = ocr ? `Text read from the image: ${ocr}.` : "";

  const speech = [
    caption,
    objects.length ? `Objects detected: ${objText}.` : "No supported objects were detected.",
    ocrSentence,
  ].filter(Boolean).join(" ");

  const annotated = d.annotated_url
    ? `<img class="result-image" alt="Image annotated with detected objects" src="${esc(escapeUrl(d.annotated_url))}">`
    : "";

  const ocrBlock = ocr
    ? `<div class="result-block"><h3>TEXT READ (OCR)</h3><p>${esc(ocr)}</p></div>`
    : "";

  setHtml(targetId, `
    ${annotated}
    <p class="result-lead">${esc(caption)}</p>
    <div class="result-block"><h3>OBJECTS DETECTED</h3>${
      objects.length
        ? `<div class="tag-list">${objects.map(o =>
            `<span class="tag">${esc(o.label)}${
              Number.isFinite(Number(o.confidence))
                ? ` · ${Math.round(Number(o.confidence)*100)}%`
                : ""
            }</span>`).join("")}</div>`
        : "<p class='muted'>No objects were returned.</p>"
    }</div>
    ${ocrBlock}
    <div class="data-row"><strong>Vision backend</strong><span>${esc(d.detection_backend||"Not reported")}</span></div>
    <div class="data-row"><strong>Image size</strong><span>${esc(d.width||"—")} × ${esc(d.height||"—")}</span></div>
  `);
  if (statusId) setStatus(statusId, "Analysis complete");
  rememberText(speech);
  $("speakResultBtn").disabled = false;
  $("copyResultBtn").disabled = false;
}
async function checkHealth() {
  try { const d=await api("/api/health"); $("apiDot").className="status-dot online";setStatus("apiStatus",d.status==="ok"?"Backend connected":"Backend responded"); }
  catch { $("apiDot").className="status-dot offline";setStatus("apiStatus","Backend unavailable");notice("Cannot reach the local API. Start your existing FastAPI server, then reload this page.","error"); }
}
async function startCamera() {
  if(!navigator.mediaDevices?.getUserMedia){notice("Camera access requires a supported browser and a secure context (localhost is usually supported). Use photo upload instead.","error");return;}
  try {
    state.stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:960},height:{ideal:540}},audio:false});
    $("cameraVideo").srcObject=state.stream; $("cameraVideo").hidden=false; $("cameraSnapshot").hidden=true; $("cameraPlaceholder").hidden=true;
    $("cameraState").textContent="Camera on"; $("startCameraBtn").disabled=true; $("captureBtn").disabled=false; $("stopCameraBtn").disabled=false;
    notice("Camera ready. Pause in a safe place, then choose Describe this view.","success");
  } catch(e) { notice(`Camera could not start: ${e.message||"permission denied"}. Check browser permission or upload a photo instead.`,"error"); }
}
function stopCamera() {
  if(state.stream){state.stream.getTracks().forEach(t=>t.stop());state.stream=null;}
  $("cameraVideo").srcObject=null; $("cameraVideo").hidden=true; $("cameraState").textContent="Camera off";
  $("startCameraBtn").disabled=false; $("captureBtn").disabled=true; $("stopCameraBtn").disabled=true;
  if(!$("cameraSnapshot").hidden) $("cameraPlaceholder").hidden=true; else $("cameraPlaceholder").hidden=false;
}
function canvasBlob(canvas, quality=.58) { return new Promise(resolve=>canvas.toBlob(resolve,"image/jpeg",quality)); }
async function captureAndAnalyze() {
  const video=$("cameraVideo");
  if(!state.stream || !video.videoWidth){notice("Start the camera and wait until its preview appears.","error");return;}
  busy(true,"Compressing image and analyzing locally…");
  try {
    const maxW=800, scale=Math.min(1,maxW/video.videoWidth), canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(video.videoWidth*scale));canvas.height=Math.max(1,Math.round(video.videoHeight*scale));
    canvas.getContext("2d",{alpha:false}).drawImage(video,0,0,canvas.width,canvas.height);
    const blob=await canvasBlob(canvas,.58); if(!blob)throw new Error("Could not capture an image from the camera.");
    const previewUrl=URL.createObjectURL(blob); $("cameraSnapshot").src=previewUrl;$("cameraSnapshot").hidden=false;$("cameraVideo").hidden=true;$("cameraPlaceholder").hidden=true;
    const file=new File([blob],`drishti-${Date.now()}.jpg`,{type:"image/jpeg"});
    state.lastImageFile=file;
    const fd=new FormData();fd.append("file",file,"capture.jpg");
    const d=await api("/api/analyze/image",{method:"POST",body:fd});
    renderImageResult(d,"assistResult","resultMode");$("resultMode").textContent="Image analyzed";
    notice("Analysis finished. Captions and object labels can be wrong or incomplete; do not use them as the only navigation aid.","success");
  } catch(e) { notice(e.message,"error"); }
  finally { busy(false); }
}
$("startCameraBtn").addEventListener("click",startCamera);
$("captureBtn").addEventListener("click",captureAndAnalyze);
$("stopCameraBtn").addEventListener("click",stopCamera);
window.addEventListener("pagehide",stopCamera);
$("speakResultBtn").addEventListener("click",()=>speak(state.lastText));
$("copyResultBtn").addEventListener("click",async()=>{try{await navigator.clipboard.writeText(state.lastText);notice("Description copied.","success");}catch{notice("Clipboard access is unavailable in this browser.","error");}});

$("questionForm").addEventListener("submit",async e=>{
  e.preventDefault();const question=$("questionInput").value.trim();
  if(!question){notice("Type a question first.");return;}
  if(!state.lastImageFile){setHtml("questionResult","Capture a camera view or analyze a photo first.");return;}
  const fd=new FormData();fd.append("file",state.lastImageFile,"question-image.jpg");fd.append("question",question);
  setHtml("questionResult","Sending question to the existing visual-question endpoint…");
  try { const d=await api("/api/vqa",{method:"POST",body:fd});
    setHtml("questionResult",`<strong>${esc(d.answer||"No answer returned")}</strong><p class="muted">Backend: ${esc(d.backend||"unknown")}</p>${d.backend==="fallback"?`<p class="muted">This backend currently returns a placeholder for visual questions. A VQA-capable model must be connected before this can answer image questions.</p>`:""}`);
    if(d.answer)speak(d.answer);
  } catch(err){setHtml("questionResult",esc(err.message));}
});

$("photoFile").addEventListener("change",()=>{
  const f=$("photoFile").files[0]; if(!f)return;
  state.lastImageFile=f; const url=URL.createObjectURL(f);$("photoPreview").src=url;$("photoPreview").hidden=false;setStatus("photoStatus",f.name);
});
$("analyzePhotoBtn").addEventListener("click",async()=>{
  const f=$("photoFile").files[0];if(!f){notice("Choose an image first.");return;}
  const fd=new FormData();fd.append("file",f);busy(true,"Analyzing image…");setStatus("photoStatus","Processing");
  try{const d=await api("/api/analyze/image",{method:"POST",body:fd});renderImageResult(d,"photoResult","photoStatus");}
  catch(e){setHtml("photoResult",`<p class="error-text">${esc(e.message)}</p>`);setStatus("photoStatus","Failed");}
  finally{busy(false);}
});

let recordedFile=null;
$("recordBtn").addEventListener("click",async()=>{
  if(!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder){notice("Audio recording is not supported here. Upload an audio file instead.","error");return;}
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    const mimeCandidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/ogg",
      "audio/mp4",
      "audio/wav"
    ];
    const supported = mimeCandidates.find(t=>MediaRecorder.isTypeSupported(t));
    const options = supported ? {mimeType:supported} : {};
    state.chunks=[];state.recorder=new MediaRecorder(stream,options);
    state.recorder.ondataavailable=e=>{if(e.data&&e.data.size)state.chunks.push(e.data);};
    state.recorder.onstop=()=>{
      const type=state.recorder.mimeType||supported||"audio/webm";
      state.recordedBlob=new Blob(state.chunks,{type});
      const ext=type.includes("ogg")?".ogg":type.includes("mp4")?".m4a":type.includes("wav")?".wav":".webm";
      recordedFile=new File([state.recordedBlob],`drishti-recording${ext}`,{type});
      $("audioPreview").src=URL.createObjectURL(state.recordedBlob);$("audioPreview").hidden=false;
      setStatus("recordState",`Recording ready · ${(recordedFile.size/1024).toFixed(0)} KB (${ext}). Choose Transcribe audio to submit it.`);
      stream.getTracks().forEach(t=>t.stop());
    };
    state.recorder.start();$("recordBtn").disabled=true;$("stopRecordBtn").disabled=false;setStatus("recordState","Recording… Speak clearly, then stop.");
  }catch(e){notice(`Microphone could not start: ${e.message||"permission denied"}.`,"error");}
});
$("stopRecordBtn").addEventListener("click",()=>{if(state.recorder&&state.recorder.state!=="inactive"){state.recorder.stop();$("recordBtn").disabled=false;$("stopRecordBtn").disabled=true;}});
$("transcribeBtn").addEventListener("click",async()=>{
  const f=$("audioFile").files[0]||recordedFile;if(!f){notice("Record audio or choose an audio file first.");return;}
  const fd=new FormData();fd.append("file",f,f.name);busy(true,"Transcribing audio on the backend…");setStatus("audioStatus","Processing");
  try{
    const d=await api("/api/analyze/audio",{method:"POST",body:fd});
    const transcript=d.transcript||"No transcript returned.";
    setHtml("audioResult",`<p class="result-lead">${esc(transcript)}</p><div class="data-row"><strong>Detected language</strong><span>${esc(d.language||"Unknown")}</span></div><div class="data-row"><strong>Transcription backend</strong><span>${esc(d.backend||"Unknown")}</span></div>${d.backend==="error"||d.backend==="fallback"?`<p class="muted">The transcription backend reported a fallback or error. Check Whisper, FFmpeg and supported formats in the backend logs.</p>`:""}`);
    rememberText(transcript);$("speakTranscriptBtn").disabled=!transcript;setStatus("audioStatus","Complete");
  }catch(e){setHtml("audioResult",esc(e.message));setStatus("audioStatus","Failed");}
  finally{busy(false);}
});
$("speakTranscriptBtn").addEventListener("click",()=>speak(state.lastText));

$("analyzeVideoBtn").addEventListener("click",async()=>{
  const f=$("videoFile").files[0];if(!f){notice("Choose a video first.");return;}
  const fd=new FormData();fd.append("file",f);busy(true,"Sampling video frames…");setStatus("videoStatus","Processing");
  try{
    const d=await api("/api/analyze/video",{method:"POST",body:fd});
    const events=Array.isArray(d.events)?d.events:[];
    setHtml("videoResult",`<p class="result-lead">${esc(d.duration||0)} second video</p><div class="data-row"><strong>Backend</strong><span>${esc(d.backend||"Unknown")}</span></div><div class="timeline">${events.map(e=>`<div class="timeline-row"><time>${esc(e.time)}s</time><span>${esc(e.description||"Frame sampled")}</span></div>`).join("")||"<p class='muted'>No frame events returned.</p>"}</div>`);
    rememberText(events.map(e=>`${e.time} seconds: ${e.description}`).join(". "));setStatus("videoStatus","Complete");
  }catch(e){setHtml("videoResult",esc(e.message));setStatus("videoStatus","Failed");}
  finally{busy(false);}
});

async function loadHistory(){
  setHtml("historyResult","Loading recent activity…");
  try{
    const d=await api("/api/history");const items=d.items||[];
    if(!items.length){setHtml("historyResult","<p class='muted'>No saved analyses were returned yet.</p>");return;}
    setHtml("historyResult",`<div class="result-list">${items.map(item=>{
      const payload=item.result||(typeof item.result_json==="string"?JSON.parse(item.result_json||"{}"):item.result_json)||{};
      const formatted=JSON.stringify(payload,null,2);
      return `<article class="result-item"><strong>${esc(item.type||item.modality||"Analysis")}</strong><p class="muted">${esc(item.filename||item.created_at||item.timestamp||"Saved record")}</p><pre>${esc(formatted)}</pre></article>`;
    }).join("")}</div>`);
  }catch(e){setHtml("historyResult",`<p>${esc(e.message)}</p>`);}
}
$("refreshHistoryBtn").addEventListener("click",loadHistory);

$("textAnalyzeBtn").addEventListener("click",async()=>{
  const text=$("textInput").value.trim();if(!text){notice("Enter some text first.");return;}
  try{const d=await api("/api/analyze/text",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text})});
    setHtml("textResult",`<p class="result-lead">${esc(d.summary||"No summary")}</p><div class="data-row"><strong>Sentiment (basic)</strong><span>${esc(d.sentiment||"Unknown")}</span></div><div class="data-row"><strong>Keywords</strong><span>${esc((d.keywords||[]).join(", ")||"None")}</span></div><div class="data-row"><strong>Entities</strong><span>${esc((d.entities||[]).map(x=>`${x.text} (${x.label})`).join(", ")||"None")}</span></div><div class="data-row"><strong>Backend</strong><span>${esc(d.backend||"Unknown")}</span></div>`);
  }catch(e){setHtml("textResult",esc(e.message));}
});
$("retrieveBtn").addEventListener("click",async()=>{
  const query=$("retrieveInput").value.trim();if(!query){notice("Enter a search query.");return;}
  setHtml("retrieveResult","Searching local dataset…");
  try{const d=await api("/api/retrieve",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query,top_k:6})});
    setHtml("retrieveResult",(d.results||[]).map(r=>`<div class="result-item"><strong>${esc(r.image||"Image")}</strong><p>${esc(r.caption||r.label||"Dataset image")}</p><span class="tag">Score: ${esc(r.score)}</span><span class="tag">${esc(r.backend)}</span></div>`).join("")||"<p class='muted'>No matches found.</p>");
  }catch(e){setHtml("retrieveResult",esc(e.message));}
});
$("zeroBtn").addEventListener("click",async()=>{
  const f=$("zeroFile").files[0],labels=$("zeroLabels").value.split(",").map(x=>x.trim()).filter(Boolean);
  if(!f){notice("Choose an image first.");return;}if(labels.length<2){notice("Provide at least two labels.");return;}
  const fd=new FormData();fd.append("file",f);fd.append("labels",JSON.stringify(labels));
  try{const d=await api("/api/zero-shot",{method:"POST",body:fd});setHtml("zeroResult",`${d.message?`<p class="muted">${esc(d.message)}</p>`:""}<div class="result-list">${(d.results||[]).map(r=>`<div class="data-row"><strong>${esc(r.label)}</strong><span>${r.score==null?"Score unavailable":`${(r.score*100).toFixed(1)}%`}</span></div>`).join("")}</div><p class="muted">Scores are model-relative, not guaranteed probabilities that a label is true.</p>`);}
  catch(e){setHtml("zeroResult",esc(e.message));}
});
$("fusionBtn").addEventListener("click",async()=>{
  const fd=new FormData();const text=$("fusionText").value.trim();
  if(text)fd.append("text",text);
  for(const [id,key] of [["fusionImage","image"],["fusionAudio","audio"],["fusionVideo","video"]]){const f=$(id).files[0];if(f)fd.append(key,f);}
  if(!text&&!["fusionImage","fusionAudio","fusionVideo"].some(id=>$(id).files[0])){notice("Provide at least one input.");return;}
  busy(true,"Combining modality results…");
  try{const d=await api("/api/multimodal",{method:"POST",body:fd});setHtml("fusionResult",`<p class="result-lead">Modalities: ${esc((d.modalities_used||[]).join(", "))}</p><p>${esc(d.fusion?.note||"")}</p><pre>${esc(JSON.stringify(d,null,2))}</pre>`);}
  catch(e){setHtml("fusionResult",esc(e.message));}
  finally{busy(false);}
});
checkHealth();
})();