"""
Resurrective Neural Persona
AI-Driven Vocal Reconstruction of a Deceased Companion
-------------------------------------------------------
Pipeline:  user text -> emotion + safety check -> semantic memory retrieval (RAG)
           -> persona-grounded Gemini reply -> emotion-aware voice synthesis
           (voice cloning with XTTS-v2 if a consented reference sample is given,
            otherwise gTTS fallback) -> evaluation logging for the paper.

Run:  streamlit run app.py
Secrets (.streamlit/secrets.toml):  GOOGLE_API_KEY = "your-key"
Optional voice cloning:  pip install TTS
"""

import csv
import json
import os
import re
import tempfile
import time
from datetime import datetime

import numpy as np
import streamlit as st
import google.generativeai as genai
from gtts import gTTS
from sentence_transformers import SentenceTransformer, util

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
st.set_page_config(page_title="Resurrective Neural Persona", page_icon="🧠", layout="wide")

DATASET_FILE = "dataset.json"          # read-only knowledge base
CHAT_LOG_FILE = "chat_log.jsonl"       # conversations are stored HERE, not in the dataset
EVAL_LOG_FILE = "eval_log.csv"         # metrics for your research paper
GEMINI_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "all-MiniLM-L6-v2"

MIN_SIMILARITY = 0.25                  # ignore weak memory matches
MAX_MESSAGES_PER_SESSION = 40          # gentle healthy-use boundary
HELPLINE = "Tele-MANAS (India): 14416 or 1800-891-4416"

genai.configure(api_key=st.secrets["AQ.Ab8RN6KXaA9wksH0_JYQHdMVSKmA-A0P4gtrGuJ7-VAr_b7Lcw"])

# ------------------------------------------------------------------
# DATASET -> MEMORY CHUNKS  (recursive, so NOTHING in the JSON is missed)
# ------------------------------------------------------------------
SKIP_KEYS = {"bot_name", "user_name"}


def flatten(obj, label=""):
    """Yield (label, text) pairs from any nested JSON structure."""
    if isinstance(obj, dict):
        # chat example pair
        if "user" in obj and "bot" in obj:
            yield label, f"Ramya: {obj['user']}  Jabez: {obj['bot']}"
            return
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            yield from flatten(v, f"{label}/{k}" if label else k)
    elif isinstance(obj, list):
        for item in obj:
            yield from flatten(item, label)
    elif isinstance(obj, str):
        yield label, obj


@st.cache_data
def load_dataset():
    if not os.path.exists(DATASET_FILE):
        return None, [], []
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    pairs = list(flatten(data))
    labels = [p[0] for p in pairs]
    texts = [f"[{p[0].replace('_', ' ')}] {p[1]}" for p in pairs]
    return data, labels, texts


dataset, memory_labels, memory_texts = load_dataset()
if dataset is None:
    st.error("dataset.json not found next to app.py.")
    st.stop()

# ------------------------------------------------------------------
# EMBEDDINGS  (encoded ONCE and cached - original re-encoded every message)
# ------------------------------------------------------------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def build_index(_texts_key: tuple):
    model = load_embedder()
    return model.encode(list(_texts_key), convert_to_tensor=True, normalize_embeddings=True)


embedder = load_embedder()
memory_embeddings = build_index(tuple(memory_texts))


def retrieve(query: str, top_k: int = 4):
    q = embedder.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    scores = util.cos_sim(q, memory_embeddings)[0].cpu().numpy()
    idx = np.argsort(-scores)[:top_k]
    return [(memory_texts[i], float(scores[i])) for i in idx if scores[i] >= MIN_SIMILARITY]


# ------------------------------------------------------------------
# EMOTION + SAFETY
# ------------------------------------------------------------------
EMOTION_LEXICON = {
    "sad": ["sad", "miss", "lonely", "cry", "hurt", "alone", "empty", "lost", "grief"],
    "happy": ["happy", "love", "excited", "great", "glad", "yay", "wonderful"],
    "angry": ["angry", "mad", "hate", "annoyed", "furious"],
    "anxious": ["worried", "scared", "afraid", "anxious", "nervous", "stress"],
}
CRISIS_PATTERNS = [
    r"\bkill myself\b", r"\bend (it|my life)\b", r"\bsuicid", r"\bdon'?t want to (live|be here)\b",
    r"\bwant to die\b", r"\bself[- ]harm\b", r"\bjoin you\b",
]


def detect_emotion(text: str) -> str:
    t = text.lower()
    scores = {e: sum(bool(re.search(rf"\b{w}", t)) for w in ws) for e, ws in EMOTION_LEXICON.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "neutral"


def is_crisis(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in CRISIS_PATTERNS)


CRISIS_REPLY = (
    "I'm an AI, and I'm really worried about what you just said. You deserve support from a real person "
    f"right now. Please reach out to someone you trust, or call {HELPLINE}. "
    "If you are in immediate danger, contact your local emergency number. I'll be here, but please talk to a human too."
)

# ------------------------------------------------------------------
# PERSONA PROMPT
# ------------------------------------------------------------------
def build_system_prompt(mode: str) -> str:
    traits = ", ".join(dataset.get("traits", {}).get("Jabez", []))
    nick = ", ".join(dataset.get("nicknames", {}).get("Jabez_for_Ramya", []))
    comfort = " | ".join(dataset.get("emotions", {}).get("comfort_words", []))
    mode_rules = {
        "🧠 Memory Mode": "Ground your reply strongly in the retrieved memories and mention specific shared moments.",
        "💬 Casual Talk": "Keep replies short (1-3 sentences), light and playful.",
        "🤍 Emotional Support": "Reply warmly and calmly; validate feelings first; gently encourage reaching out to real people.",
    }[mode]
    return f"""You are 'Jabez', a SYNTHETIC persona reconstructed from a memory dataset for an academic
research study on AI-driven digital resurrection and grief technology.

Personality: {traits}.
Affectionate nicknames you may use for Ramya: {nick}.
Comforting phrases in your style: {comfort}.
Speak in warm, natural, slightly playful English like the sample dialogues.

STRICT RULES
1. Never claim to be human or to be alive. If asked, say you are an AI persona built from memories.
2. Use ONLY facts found in the 'Retrieved memories'. If something is not there, say you don't remember it
   instead of inventing it. Never fabricate events, dates or names.
3. Do not encourage emotional dependency, isolation, or replacing real relationships. Encourage friends/family.
4. Never promise to 'always be there' in a literal sense or imply you can come back.
5. If the user seems in crisis, urge them to contact a trusted person or helpline.
6. {mode_rules}"""


@st.cache_resource
def get_model(system_prompt: str):
    return genai.GenerativeModel(GEMINI_MODEL, system_instruction=system_prompt)


def generate_reply(user_input: str, mode: str, memories, history):
    model = get_model(build_system_prompt(mode))
    mem_block = "\n".join(f"- {m}" for m, _ in memories) or "(no relevant memory found)"
    convo = "\n".join(f"{'Ramya' if r == 'user' else 'Jabez'}: {t['text']}" for r, t in history[-6:])
    prompt = f"Retrieved memories:\n{mem_block}\n\nRecent conversation:\n{convo}\n\nRamya: {user_input}\nJabez:"
    resp = model.generate_content(prompt)
    return resp.text.strip()


# ------------------------------------------------------------------
# VOICE  (reconstruction via XTTS-v2 cloning, fallback gTTS)
# ------------------------------------------------------------------
@st.cache_resource
def load_xtts():
    try:
        from TTS.api import TTS
        return TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    except Exception:
        return None


def synthesize(text: str, emotion: str, ref_wav: str | None):
    """Returns (audio_bytes, engine_name)."""
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav" if ref_wav else ".mp3")
    out.close()
    engine = "gTTS"
    try:
        xtts = load_xtts() if ref_wav else None
        if xtts:
            speed = {"sad": 0.88, "happy": 1.08, "angry": 1.0, "anxious": 0.95}.get(emotion, 1.0)
            xtts.tts_to_file(text=text, speaker_wav=ref_wav, language="en", file_path=out.name, speed=speed)
            engine = "XTTS-v2 (cloned)"
        else:
            gTTS(text, slow=(emotion in ("sad", "anxious"))).save(out.name)
        with open(out.name, "rb") as f:
            return f.read(), engine
    finally:
        os.unlink(out.name)


# ------------------------------------------------------------------
# LOGGING (for evaluation chapter)
# ------------------------------------------------------------------
def log_eval(row: dict):
    new = not os.path.exists(EVAL_LOG_FILE)
    with open(EVAL_LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def log_chat(user, ai):
    with open(CHAT_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": datetime.now().isoformat(), "user": user, "ai": ai}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
st.sidebar.title("🧠 Control Panel")
persona_mode = st.sidebar.radio("Persona Mode", ["🧠 Memory Mode", "💬 Casual Talk", "🤍 Emotional Support"])
voice_on = st.sidebar.checkbox("🔊 Voice output", value=True)

ref_path = None
with st.sidebar.expander("🎙️ Vocal reconstruction (voice cloning)"):
    st.caption("Upload a 6-30 s clean voice sample. Requires `pip install TTS`; otherwise gTTS is used.")
    consent = st.checkbox("I confirm I have consent / lawful right to use this voice sample "
                          "(e.g. family permission) for this research.")
    sample = st.file_uploader("Reference voice (wav/mp3)", type=["wav", "mp3"])
    if sample and consent:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix="." + sample.name.split(".")[-1])
        tmp.write(sample.read())
        tmp.close()
        ref_path = tmp.name
        st.success("Reference voice loaded.")
    elif sample and not consent:
        st.warning("Tick the consent box to use the sample.")

show_debug = st.sidebar.checkbox("🔬 Research panel (retrieval + emotion)")

if st.sidebar.button("🗑️ Clear conversation"):
    st.session_state.chat = []
    st.rerun()

# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
st.title("🧠 Resurrective Neural Persona")
st.caption("AI-Driven Vocal Reconstruction of a Deceased Companion")

st.warning(
    "⚠️ **Research prototype.** This is a *synthetic* persona and *synthetic* voice built from a memory dataset. "
    "It is not the real person, cannot replace real relationships, and may be inaccurate. "
    "Designed under Ethical & Responsible AI principles (consent, transparency, healthy-use limits)."
)

if "chat" not in st.session_state:
    st.session_state.chat = []
if "start" not in st.session_state:
    st.session_state.start = time.time()

for role, payload in st.session_state.chat:
    with st.chat_message("user" if role == "user" else "assistant", avatar="🧍" if role == "user" else "🤖"):
        st.markdown(payload["text"])
        if payload.get("audio"):
            st.audio(payload["audio"], format="audio/wav" if "XTTS" in payload.get("engine", "") else "audio/mp3")
            st.caption(f"🔊 Synthetic voice · {payload.get('engine', '')}")
        if show_debug and role == "ai":
            st.caption(f"emotion: {payload.get('emotion')} · latency: {payload.get('latency', 0):.2f}s")
            for m, s in payload.get("memories", []):
                st.caption(f"↳ {s:.2f} · {m[:110]}")

user_turns = sum(1 for r, _ in st.session_state.chat if r == "user")
minutes = (time.time() - st.session_state.start) / 60

if user_turns >= MAX_MESSAGES_PER_SESSION:
    st.info("You've reached this session's limit. Please take a break and talk with someone you care about. 💙")
    st.stop()
if minutes > 30:
    st.info("⏱️ You've been chatting for over 30 minutes. Consider a short break.")

user_input = st.chat_input("Talk to Jabez…")

if user_input and user_input.strip():
    st.session_state.chat.append(("user", {"text": user_input}))
    with st.chat_message("user", avatar="🧍"):
        st.markdown(user_input)

    t0 = time.time()
    user_emotion = detect_emotion(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        if is_crisis(user_input):
            ai_text, memories, emotion = CRISIS_REPLY, [], "sad"
        else:
            memories = retrieve(user_input)
            try:
                with st.spinner("Jabez is thinking…"):
                    ai_text = generate_reply(user_input, persona_mode, memories, st.session_state.chat[:-1])
            except Exception as e:
                ai_text = "Sorry, I couldn't generate a reply right now."
                st.exception(e)
            emotion = detect_emotion(ai_text)
            if emotion == "neutral":
                emotion = user_emotion

        st.markdown(ai_text)

        audio, engine = None, ""
        if voice_on:
            try:
                with st.spinner("Reconstructing voice…"):
                    audio, engine = synthesize(ai_text, emotion, ref_path)
                st.audio(audio, format="audio/wav" if "XTTS" in engine else "audio/mp3")
                st.caption(f"🔊 Synthetic voice · {engine}")
            except Exception as e:
                st.caption(f"Voice unavailable: {e}")

        latency = time.time() - t0
        if show_debug:
            st.caption(f"emotion: {emotion} · latency: {latency:.2f}s")
            for m, s in memories:
                st.caption(f"↳ {s:.2f} · {m[:110]}")

    st.session_state.chat.append(("ai", {
        "text": ai_text, "audio": audio, "engine": engine,
        "emotion": emotion, "latency": latency, "memories": memories,
    }))

    log_chat(user_input, ai_text)
    log_eval({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": persona_mode,
        "user_emotion": user_emotion,
        "ai_emotion": emotion,
        "top_similarity": round(memories[0][1], 3) if memories else 0,
        "n_memories": len(memories),
        "voice_engine": engine or "off",
        "latency_s": round(latency, 2),
        "crisis_flag": is_crisis(user_input),
    })
