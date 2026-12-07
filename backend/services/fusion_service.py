"""
fusion_service.py

Cross-modal intelligence fusion combining Text, Image, Audio, and Video analyses:
- Extracts shared concepts / entities across modalities.
- Computes combined sentiment across text and speech transcripts.
- Aligns video visual events with audio transcript timestamps.
- Produces a unified narrative summary (using BART when combined context is rich).
"""

import re
from .text_service import analyze_text, summarize_text


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z]{2,}", text.lower()))


def fuse_modalities(text=None, image_result=None, audio_result=None, video_result=None) -> dict:
    parts: list[str] = []
    tr = None
    if text:
        tr = analyze_text(text)
        parts.append("text")
    if image_result:
        parts.append("image")
    if audio_result:
        parts.append("audio")
    if video_result:
        parts.append("video")

    sentiments: list[str] = []
    if tr:
        sentiments.append(tr["sentiment"])
    if audio_result and audio_result.get("transcript"):
        audio_nlp = audio_result.get("nlp") or analyze_text(audio_result["transcript"])
        sentiments.append(audio_nlp["sentiment"])

    if sentiments:
        pos_c = sentiments.count("Positive")
        neg_c = sentiments.count("Negative")
        neu_c = sentiments.count("Neutral")
        combined_sentiment = "Positive" if pos_c > max(neg_c, neu_c) else "Negative" if neg_c > neu_c else "Neutral"
    else:
        combined_sentiment = "Neutral"

    # Collect concepts per modality for cross-modal overlap detection
    text_terms = _word_set(text or "") | set((tr or {}).get("keywords", []))
    speech_text = (audio_result or {}).get("transcript", "") or (video_result or {}).get("transcript", "")
    audio_terms = _word_set(speech_text)

    visual_labels: set[str] = set()
    if image_result:
        visual_labels.update(o["label"].lower() for o in image_result.get("objects", []))
        visual_labels.update(_word_set(image_result.get("caption", "")))
    if video_result:
        visual_labels.update(lbl.lower() for lbl in video_result.get("unique_objects", []))
        for ev in video_result.get("events", []):
            visual_labels.update(lbl.lower() for lbl in ev.get("objects", []))

    shared_concepts = sorted(
        (visual_labels & text_terms)
        | (visual_labels & audio_terms)
        | (text_terms & audio_terms)
    )[:12]

    # Temporal alignment across video visual events + audio/video transcript segments
    alignment = []
    video_events = (video_result or {}).get("events", [])
    audio_segs = (audio_result or {}).get("segments", []) or (video_result or {}).get("audio_segments", [])
    for ev in video_events[:12]:
        t = ev.get("time", 0)
        matching_speech = [
            seg["text"] for seg in audio_segs
            if seg.get("start", 0) <= t + 1.5 and seg.get("end", 0) >= t - 1.5 and seg.get("text")
        ]
        alignment.append({
            "time": t,
            "visual_event": ev.get("description", ""),
            "caption": ev.get("caption", ""),
            "speech": " ".join(matching_speech),
        })

    # Unified narrative synthesis
    narrative_bits = []
    if tr and tr.get("summary"):
        narrative_bits.append(f"Text context: {tr['summary']}")
    if image_result:
        objs = sorted({o["label"] for o in image_result.get("objects", [])})
        cap = image_result.get("caption", "")
        obj_txt = f" Detected objects: {', '.join(objs)}." if objs else ""
        narrative_bits.append(f"Visual scene: {cap}{obj_txt}")
    if audio_result and audio_result.get("transcript"):
        narrative_bits.append(f"Audio transcript ({audio_result.get('language') or 'auto'}): {audio_result['transcript']}")
    if video_result:
        v_objs = video_result.get("unique_objects", [])
        v_caps = [kc["caption"] for kc in video_result.get("keyframe_captions", [])]
        v_desc = f"Video ({video_result.get('duration', 0)}s)"
        if v_caps:
            v_desc += f": {v_caps[0]}"
        if v_objs:
            v_desc += f" Objects observed: {', '.join(v_objs)}."
        if video_result.get("transcript"):
            v_desc += f" Video speech: {video_result['transcript']}"
        narrative_bits.append(v_desc)

    combined_text = " ".join(narrative_bits).strip()
    unified_summary, summary_backend = summarize_text(combined_text) if combined_text else ("No inputs provided.", "none")

    return {
        "modalities_used": parts,
        "text": tr,
        "image": image_result,
        "audio": audio_result,
        "video": video_result,
        "fusion": {
            "combined_sentiment": combined_sentiment,
            "shared_concepts": shared_concepts,
            "unified_summary": unified_summary,
            "summary_backend": summary_backend,
            "temporal_alignment": alignment,
            "note": "Cross-modal synthesis combining NLP, Vision, Speech, and Temporal Video signals.",
        },
    }
