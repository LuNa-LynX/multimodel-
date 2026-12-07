"""
text_service.py

Multi-engine NLP analysis for MULTI MODEL AI:
- Tokenization, lemmatization, POS tagging, and entity extraction via spaCy or NLTK.
- Abstractive AI summarization via BART-Large-CNN (facebook/bart-large-cnn) for longer texts.
- Keyword extraction, lexicon sentiment scoring, and readability statistics.
"""

import re
import threading
from collections import Counter

_NLP_LOCK = threading.Lock()
_SPACY_NLP = None
_SPACY_FAILED = False
_BART_TOKENIZER = None
_BART_MODEL = None
_BART_FAILED = False

FALLBACK_STOPWORDS = set(
    "the a an is are was were to of and or in on for with at by from this that it as "
    "be been being i we you he she they them our your their my me but if then than so "
    "very can could should would will about into up out over after before more most some any".split()
)

POSITIVE = set(
    "good great excellent happy love like amazing best success successful excited wonderful "
    "positive enjoy enjoyed useful helpful awesome fantastic beautiful improve improved "
    "clear accurate fast clean smart strong reliable".split()
)

NEGATIVE = set(
    "bad poor sad hate angry terrible worst negative problem failure failed difficult "
    "boring error wrong delay risk broken slow crash bug issue missing".split()
)


def _get_spacy():
    global _SPACY_NLP, _SPACY_FAILED
    if _SPACY_NLP is not None:
        return _SPACY_NLP
    if _SPACY_FAILED:
        return None
    with _NLP_LOCK:
        if _SPACY_NLP is not None:
            return _SPACY_NLP
        if _SPACY_FAILED:
            return None
        try:
            import spacy
            _SPACY_NLP = spacy.load("en_core_web_sm")
            return _SPACY_NLP
        except Exception as e:
            print("[text_service] spaCy unavailable, using NLTK + Transformers:", repr(e))
            _SPACY_FAILED = True
            return None


def _get_bart():
    global _BART_TOKENIZER, _BART_MODEL, _BART_FAILED
    if _BART_MODEL is not None and _BART_TOKENIZER is not None:
        return _BART_TOKENIZER, _BART_MODEL
    if _BART_FAILED:
        return None, None
    with _NLP_LOCK:
        if _BART_MODEL is not None and _BART_TOKENIZER is not None:
            return _BART_TOKENIZER, _BART_MODEL
        if _BART_FAILED:
            return None, None
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            model_id = "facebook/bart-large-cnn"
            try:
                _BART_TOKENIZER = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                _BART_MODEL = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=True)
            except Exception:
                _BART_TOKENIZER = AutoTokenizer.from_pretrained(model_id)
                _BART_MODEL = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            _BART_MODEL.eval()
            print("[text_service] BART-Large-CNN loaded successfully.")
            return _BART_TOKENIZER, _BART_MODEL
        except Exception as e:
            print("[text_service] BART load failed:", repr(e))
            _BART_FAILED = True
            return None, None


def warmup_text():
    """Preload NLP tools and BART summarizer."""
    _get_spacy()
    _get_bart()


def get_text_status() -> dict:
    nltk_ok = False
    try:
        import nltk
        nltk.data.find("tokenizers/punkt_tab")
        nltk_ok = True
    except Exception:
        pass
    return {
        "spacy_loaded": _SPACY_NLP is not None,
        "nltk_ready": nltk_ok,
        "bart_loaded": _BART_MODEL is not None,
    }


def _fallback_tokens(text: str) -> list[str]:
    return re.findall(r"\b[\w']+\b|[^\w\s]", text, flags=re.UNICODE)


def _nltk_analyze(text: str) -> tuple[list[str], list[str], list[dict], list[dict], set[str]] | None:
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        lemmatizer = WordNetLemmatizer()

        pos = [{"text": tok, "pos": tag} for tok, tag in tagged if tok.strip()]

        def _wn_pos(tag: str) -> str:
            if tag.startswith("V"):
                return "v"
            if tag.startswith("J"):
                return "a"
            if tag.startswith("R"):
                return "r"
            return "n"

        lemmas = [lemmatizer.lemmatize(tok.lower(), _wn_pos(tag)) for tok, tag in tagged]

        # Extract named entities from consecutive proper nouns (NNP / NNPS)
        entities = []
        buf = []
        for tok, tag in tagged:
            if tag in ("NNP", "NNPS") and re.match(r"^[A-Za-z0-9.\-']+$", tok):
                buf.append(tok)
            else:
                if buf:
                    entities.append({"text": " ".join(buf), "label": "PROPER_NOUN"})
                    buf = []
        if buf:
            entities.append({"text": " ".join(buf), "label": "PROPER_NOUN"})

        try:
            sw = set(stopwords.words("english"))
        except Exception:
            sw = FALLBACK_STOPWORDS

        return tokens, lemmas, pos, entities, sw
    except Exception as e:
        print("[text_service] NLTK fallback error:", repr(e))
        return None


def summarize_text(text: str, max_length: int = 130, min_length: int = 24) -> tuple[str, str]:
    """Summarize text using BART-Large-CNN when long enough, else extractive sentences."""
    clean = text.strip()
    words = clean.split()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if len(words) < 35:
        return (" ".join(sentences[:2]) if sentences else clean[:300]), "extractive"

    tok, model = _get_bart()
    if tok is None or model is None:
        return (" ".join(sentences[:2]) if sentences else clean[:300]), "extractive"

    try:
        import torch
        inputs = tok(clean, max_length=1024, truncation=True, return_tensors="pt")
        adj_max = min(max_length, max(56, int(len(words) * 0.85)))
        adj_min = min(min_length, max(16, adj_max - 20))
        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                num_beams=3,
                max_length=adj_max,
                min_length=adj_min,
                early_stopping=True,
            )
        summary = tok.decode(summary_ids[0], skip_special_tokens=True).strip()
        if summary and summary[-1] not in ".!?":
            last_end = max(summary.rfind("."), summary.rfind("!"), summary.rfind("?"))
            if last_end > 20:
                summary = summary[: last_end + 1]
        return summary or (" ".join(sentences[:2]) if sentences else clean[:300]), "BART-Large-CNN"
    except Exception as e:
        print("[text_service] BART summarization failed:", repr(e))
        return (" ".join(sentences[:2]) if sentences else clean[:300]), "extractive"


def analyze_text(text: str, use_ai_summary: bool = True) -> dict:
    """Run full NLP pipeline: tokens, lemmas, POS, entities, keywords, sentiment, summary."""
    tokens: list[str] = []
    lemmas: list[str] = []
    entities: list[dict] = []
    pos: list[dict] = []
    sw = FALLBACK_STOPWORDS
    engines: list[str] = []

    nlp = _get_spacy()
    if nlp is not None:
        try:
            doc = nlp(text)
            tokens = [t.text for t in doc]
            lemmas = [t.lemma_.lower() for t in doc]
            pos = [{"text": t.text, "pos": t.pos_} for t in doc if not t.is_space]
            entities = [{"text": e.text, "label": e.label_} for e in doc.ents]
            engines.append("spaCy")
        except Exception:
            tokens = []

    if not tokens:
        nltk_res = _nltk_analyze(text)
        if nltk_res is not None:
            tokens, lemmas, pos, entities, sw = nltk_res
            engines.append("NLTK")
        else:
            tokens = _fallback_tokens(text)
            lemmas = [t.lower() for t in tokens]
            engines.append("regex")

    words = [t.lower() for t in tokens if re.match(r"^\w+$", t, re.UNICODE)]
    content_lemmas = [
        lem for tok, lem in zip(tokens, lemmas)
        if re.match(r"^\w{2,}$", tok, re.UNICODE) and lem.lower() not in sw and tok.lower() not in sw
    ]
    keywords = [w for w, _ in Counter(content_lemmas).most_common(10)]

    pc = sum(w in POSITIVE or l in POSITIVE for w, l in zip(words, lemmas))
    nc = sum(w in NEGATIVE or l in NEGATIVE for w, l in zip(words, lemmas))
    sentiment = "Positive" if pc > nc else "Negative" if nc > pc else "Neutral"

    if use_ai_summary:
        summary, sum_engine = summarize_text(text)
        if sum_engine != "extractive":
            engines.append(sum_engine)
    else:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        summary = " ".join(sentences[:2]) if sentences else text[:300]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

    return {
        "text": text,
        "backend": " + ".join(engines),
        "token_count": len(tokens),
        "word_count": len(words),
        "sentence_count": len(sentences) or (1 if text.strip() else 0),
        "tokens": tokens,
        "lemmas": lemmas,
        "pos": pos,
        "entities": entities,
        "keywords": keywords,
        "sentiment": sentiment,
        "sentiment_counts": {"positive": pc, "negative": nc},
        "summary": summary,
    }
