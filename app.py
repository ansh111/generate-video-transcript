# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL FIX #1: st.set_page_config MUST be the absolute first Streamlit call.
# Moved here from line 327 in the original file.
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
st.set_page_config(page_title="Transcript Analyzer", page_icon="🎙️", layout="wide")

import tempfile
import whisper
import subprocess
import re
import hashlib
import ipaddress
import os
from urllib.parse import urlparse
from difflib import SequenceMatcher
import numpy as np
import time
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from deep_translator import GoogleTranslator
from pydub import AudioSegment
import soundfile as sf
import yt_dlp
from langsmith import Client

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL FIX #2: Never set os.environ to the string "None".
# Validate all required keys at startup with a clear error message.
# ─────────────────────────────────────────────────────────────────────────────
def _require_env(name: str) -> str:
    """Load an env var and stop with a clear message if it is missing."""
    val = os.getenv(name)
    if not val:
        st.error(
            f"**Missing required configuration:** `{name}` is not set. "
            "Please add it to your `.env` file and restart the app."
        )
        st.stop()
    os.environ[name] = val
    return val

openai_api_key = _require_env("OPENAI_API_KEY")
groq_api_key   = _require_env("GROQ_API_KEY")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ─────────────────────────────────────────────────────────────────────────────
# HIGH FIX #5: Authentication gate.
# Set ACCESS_CODE in your .env or Streamlit secrets to require a passcode.
# Leave unset for local development (auth is skipped automatically).
# ─────────────────────────────────────────────────────────────────────────────
def _check_auth():
    expected = os.getenv("ACCESS_CODE") or st.secrets.get("ACCESS_CODE", None)
    if not expected:
        return  # Auth not configured — open access (dev mode)

    if st.session_state.get("authenticated"):
        return

    st.markdown("<h2 style='color:#1F4E79'>🔐 Access Required</h2>", unsafe_allow_html=True)
    code = st.text_input("Enter access code:", type="password", key="auth_code_input")
    if st.button("Submit"):
        if code == expected:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect access code.")
    st.stop()

_check_auth()

# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL FIX #3: LangSmith — remove create_run() from module scope.
# It was being called on every Streamlit rerun, creating phantom traces.
# The client is kept for optional manual instrumentation inside functions.
# ─────────────────────────────────────────────────────────────────────────────
langsmith_client = Client()

# Language options (ISO 639-1 codes)
LANG_OPTIONS = {
    "Auto-detect": None,
    "Spanish (es)": "es",
    "Portuguese (pt)": "pt",
    "Arabic (ar)": "ar",
    "Turkish (tr)": "tr",
    "Indonesian (id)": "id",
}

# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL FIX #4: Session-scoped file paths.
# The original hardcoded "output.wav" / "transcript.txt" caused concurrent
# users to overwrite each other's files. Each Streamlit session now gets its
# own isolated temporary directory.
# ─────────────────────────────────────────────────────────────────────────────
def _ensure_temp_dir() -> str:
    if "temp_dir" not in st.session_state:
        st.session_state.temp_dir = tempfile.mkdtemp(prefix="transcript_analyzer_")
    return st.session_state.temp_dir


def get_output_path() -> str:
    return os.path.join(_ensure_temp_dir(), "output.wav")


def get_transcript_path() -> str:
    return os.path.join(_ensure_temp_dir(), "transcript.txt")


# ─────────────────────────────────────────────────────────────────────────────
# HIGH FIX #7: URL validation — prevent SSRF and restrict to supported domains.
# ─────────────────────────────────────────────────────────────────────────────
_PRIVATE_NETS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # GCP metadata endpoint lives here
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
]
_ALLOWED_YT_DOMAINS = {
    "youtube.com", "www.youtube.com", "youtu.be", "m.youtube.com",
}


def validate_url(url: str) -> tuple[bool, str]:
    """Return (is_valid, error_message). Empty error_message means valid."""
    if not url or not url.strip():
        return False, "URL cannot be empty."

    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Malformed URL."

    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// URLs are supported."

    host = (parsed.hostname or "").lower()
    if not host:
        return False, "URL has no hostname."

    # Block private/loopback/link-local IPs (SSRF protection)
    try:
        ip = ipaddress.ip_address(host)
        for net in _PRIVATE_NETS:
            if ip in net:
                return False, "Private or internal IP addresses are not allowed."
    except ValueError:
        pass  # Not a raw IP — hostname, proceed

    is_m3u8 = url.endswith(".m3u8") or "m3u8" in parsed.path.lower()
    is_youtube = host in _ALLOWED_YT_DOMAINS

    if not is_youtube and not is_m3u8:
        return (
            False,
            f"Unsupported source '{host}'. Provide a YouTube URL "
            "or a direct .m3u8 HLS stream URL.",
        )

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Whisper model loader
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_whisper_model(model_choice: str):
    if model_choice == "turbo":
        return whisper.load_model("turbo")
    elif model_choice == "large":
        return whisper.load_model("large-v3")
    else:
        return whisper.load_model("medium")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def format_timestamp(seconds: float) -> str:
    millis = int((seconds % 1) * 1000)
    mins   = int(seconds // 60)
    secs   = int(seconds % 60)
    return f"{mins:02}:{secs:02}.{millis:03}"


def compute_confidence(segment: dict) -> float:
    lp = segment.get("avg_logprob", -5.0)
    lp_score = max(min((lp - (-6.0)) / (0.0 - (-6.0)), 1.0), 0.0)
    speech_factor = 1.0 - segment.get("no_speech_prob", 0.0)
    return float(max(0.0, min(1.0, 0.8 * lp_score + 0.2 * speech_factor)))


def compute_overall_confidence(result: dict) -> float:
    segments = result.get("segments", [])
    if not segments:
        return 0.0
    total_dur  = sum(max(0.001, s["end"] - s["start"]) for s in segments)
    weighted   = sum(compute_confidence(s) * max(0.001, s["end"] - s["start"]) for s in segments)
    return float(weighted / total_dur)


def label_confidence(score: float) -> str:
    if score >= 0.70:
        return "High ✅"
    elif score >= 0.40:
        return "Medium ⚠️"
    return "Low ❌"


# ─────────────────────────────────────────────────────────────────────────────
# MEDIUM FIX: split_text — sentence-boundary splitting instead of raw char slice.
# The original `text[i:i+4000]` could cut mid-word and produce garbled
# translations at chunk boundaries.
# ─────────────────────────────────────────────────────────────────────────────
def split_text(text: str, max_length: int = 4000) -> list[str]:
    """
    Split text on sentence endings (. ! ?) and group into chunks of at most
    max_length characters, never cutting mid-sentence.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 > max_length:
            if current:
                chunks.append(current.strip())
            # Hard-split sentences that exceed max_length on their own
            while len(sentence) > max_length:
                chunks.append(sentence[:max_length])
                sentence = sentence[max_length:]
            current = sentence
        else:
            current = (current + " " + sentence).strip() if current else sentence

    if current:
        chunks.append(current.strip())

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# LOW FIX: compute_translation_confidence moved to module level.
# It was previously defined inside the loop of translate_to_english(), causing
# Python to recreate the function object on every iteration.
# NOTE: This calls Google Translate API twice per chunk (round-trip).
# Only invoke it when you intend to display the score.
# ─────────────────────────────────────────────────────────────────────────────
def compute_translation_confidence(
    original_text: str, translated_text: str, source_lang: str = "auto"
) -> float:
    """Estimate translation quality via round-trip similarity (0.0–1.0)."""
    try:
        back = GoogleTranslator(source="en", target=source_lang).translate(translated_text)
        return float(max(0.0, min(1.0, SequenceMatcher(None, original_text, back).ratio())))
    except Exception:
        return 0.0


def download_m3u8_audio(m3u8_url: str) -> str | None:
    output_path = get_output_path()
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", m3u8_url,
         "-vn", "-ar", "16000", "-ac", "1",
         "-c:a", "pcm_s16le",
         "-af", "highpass=f=200, lowpass=f=3000, dynaudnorm",
         output_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return output_path if result.returncode == 0 else None


def find_all_word_timestamps(result: dict, target_word: str) -> list[float]:
    timestamps = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if target_word.lower() in w["word"].lower():
                timestamps.append(w["start"])
    return timestamps


def generate_video_clip(
    start_time: float, m3u8_url: str, clip_file: str, duration: int = 15, offset: int = 5
) -> str:
    adjusted_start = max(0, start_time - offset)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(adjusted_start), "-i", m3u8_url,
         "-t", str(duration), "-c", "copy", clip_file],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return clip_file


def split_audio(file_path: str, chunk_length: int = 60) -> list[str]:
    audio = AudioSegment.from_file(file_path)
    chunks = []
    for i in range(0, len(audio), chunk_length * 1000):
        chunk = audio[i:i + chunk_length * 1000]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        chunk.export(tmp.name, format="wav")
        chunks.append(tmp.name)
    return chunks


def merge_results(results: list[dict]) -> dict:
    merged: dict = {"text": "", "segments": [], "language": None}
    for r in results:
        merged["text"] += r["text"] + " "
        merged["segments"].extend(r["segments"])
        if merged["language"] is None:
            merged["language"] = r.get("language")
    return merged


def validate_audio(file_path: str) -> None:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if os.path.getsize(file_path) == 0:
        raise ValueError("Audio file is empty (0 bytes).")
    try:
        f = sf.SoundFile(file_path)
        if len(f) == 0:
            raise ValueError("Audio file has no frames.")
    except Exception as e:
        raise ValueError(f"Invalid audio file: {e}")


def read_transcript(file_path: str, results: dict) -> str:
    with open(file_path, "w", encoding="utf-8") as fh:
        for seg in results["segments"]:
            conf = compute_confidence(seg)
            fh.write(
                f"[{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}]"
                f"  {seg['text'].strip()}  (Conf: {conf:.2f})\n"
            )
    with open(file_path, "r", encoding="utf-8") as fh:
        return fh.read()


def translate_to_english(file_path: str, results: dict, source_lang: str = "auto") -> None:
    """Translate the transcript to English and store it in session state."""
    text = read_transcript(file_path, results)
    text_chunks = split_text(text)

    with st.status("Translating to English", expanded=True) as status:
        try:
            translator = GoogleTranslator(source=source_lang, target="en")
            translated_chunks = [translator.translate(chunk) for chunk in text_chunks]
            st.session_state.english_translated_text = " ".join(translated_chunks)
            st.text_area(
                "English Translation",
                st.session_state.english_translated_text,
                height=500,
            )
            # LOW FIX: confidence_scores were computed but never displayed — removed
            # the dead code and the wasted double-API-call it caused.
            status.update(label="Translated to English", state="complete")
        except Exception as e:
            st.error(f"Translation failed: {e}")


def safe_transcribe(model, audio_path: str, **kwargs) -> dict:
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if os.path.getsize(audio_path) == 0:
        raise ValueError(f"Audio file {audio_path} is empty.")
    try:
        info = sf.info(audio_path)
        if info.frames / info.samplerate <= 0:
            raise ValueError(f"Audio file {audio_path} has zero duration.")
    except RuntimeError:
        raise ValueError(f"Cannot read audio metadata: {audio_path}")

    try:
        result = model.transcribe(audio_path, **kwargs)
    except RuntimeError as e:
        if "cannot reshape tensor of 0 elements" in str(e):
            raise ValueError("Whisper received empty audio features. Check the input file.")
        raise

    if not result.get("text") or result["text"].strip() == "":
        result["text"] = "[No speech detected]"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# MEDIUM FIX: download_youtube_wav — return the actual written path.
# The original always returned the hardcoded global "output.wav", ignoring
# whatever filename yt-dlp actually wrote to.
# ─────────────────────────────────────────────────────────────────────────────
def download_youtube_wav(youtube_url: str) -> str:
    """Download YouTube audio as WAV and return the path yt-dlp wrote to."""
    output_path = get_output_path()
    # yt-dlp appends ".wav" via the postprocessor, so strip the extension first
    base = os.path.splitext(output_path)[0]

    cookies_file = os.getenv("COOKIES_FILE", "cookies.txt")
    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": base,
        "quiet": True,
        "noplaylist": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
    }
    # HIGH FIX #6 (partial): only pass cookiefile if the file actually exists,
    # avoiding silent errors when cookies.txt is absent or gitignored.
    if os.path.isfile(cookies_file):
        ydl_opts["cookiefile"] = cookies_file

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])

    # Return the real path yt-dlp wrote
    return base + ".wav"


# ─────────────────────────────────────────────────────────────────────────────
# MEDIUM FIX: FAISS persistence — skip re-embedding if index already exists.
# The original rebuilt the index from scratch on every new Streamlit session,
# re-calling OpenAI Embeddings for every chunk of the transcript.
# ─────────────────────────────────────────────────────────────────────────────
def _faiss_cache_dir(video_url: str) -> str:
    url_hash = hashlib.md5(video_url.encode()).hexdigest()
    cache_root = os.path.join(tempfile.gettempdir(), "transcript_faiss_cache")
    os.makedirs(cache_root, exist_ok=True)
    return os.path.join(cache_root, url_hash)


def get_or_build_vector_store(text: str, video_url: str) -> FAISS:
    """
    Load a persisted FAISS index for this video URL if one exists, otherwise
    build it, persist it, and return it.
    """
    embeddings = OpenAIEmbeddings()
    cache_dir = _faiss_cache_dir(video_url)

    if os.path.isdir(cache_dir):
        try:
            return FAISS.load_local(
                cache_dir, embeddings, allow_dangerous_deserialization=True
            )
        except Exception:
            pass  # Cache corrupt or incompatible — fall through and rebuild

    docs = [Document(page_content=text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    final_docs = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(final_docs, embeddings)
    vector_store.save_local(cache_dir)
    return vector_store


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='color:#4CAF50'>🎙️ Transcript Analyzer</h1>", unsafe_allow_html=True)

# Model selection — now safely after set_page_config
model_choice = st.selectbox(
    "Choose Whisper model:",
    ["medium", "large", "turbo"],
    index=None,
    placeholder="Select a model...",
)
model = None
if model_choice:
    model = load_whisper_model(model_choice=model_choice)

if model:
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📥 Download", "📝 Transcript", "🌍 Translation", "💬 Q&A", "🎬 Clips"]
    )

    # ── Download Tab ─────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Enter Video URL")
        url = st.text_input("M3U8 or YouTube Video URL", "")
        selected_lang = st.selectbox("Select Language", list(LANG_OPTIONS.keys()))

        if st.button("Download Audio"):
            if url:
                # HIGH FIX #7: validate before passing to yt-dlp / ffmpeg
                ok, err = validate_url(url)
                if not ok:
                    st.error(f"Invalid URL: {err}")
                else:
                    with st.status("Downloading Audio...", expanded=True) as status:
                        st.session_state.m3u8_url = url
                        if "youtube.com" in url or "youtu.be" in url:
                            result_path = download_youtube_wav(url)
                        else:
                            result_path = download_m3u8_audio(url)
                        if result_path:
                            status.update(label="Audio Downloaded", state="complete")
                            st.success("Audio downloaded successfully!")
                        else:
                            status.update(label="Failed to download audio", state="error")
                            st.error("Failed to download audio. Please check the URL.")
            else:
                st.error("Please enter a valid URL.")

        if st.button("Generate Transcript"):
            if url:
                ok, err = validate_url(url)
                if not ok:
                    st.error(f"Invalid URL: {err}")
                else:
                    output_path = get_output_path()
                    with st.status("Generating Transcript...", expanded=True) as status:
                        result = safe_transcribe(
                            model=model,
                            audio_path=output_path,
                            language=LANG_OPTIONS[selected_lang],
                            verbose=True,
                        )
                        st.session_state.result = result
                        status.update(label="Transcript Generated", state="complete")
                    st.success("Transcript generated!")
            else:
                st.error("Please enter a valid URL.")

    # ── Transcript Tab ────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### 📜 Transcript Viewer")
        if "result" in st.session_state:
            transcript_path = get_transcript_path()
            with st.expander("Transcript"):
                st.text_area(
                    "Transcript",
                    read_transcript(transcript_path, st.session_state.result),
                    height=500,
                )
            overall_conf = compute_overall_confidence(st.session_state.result)
            st.info(f"Confidence: {overall_conf:.2f} → {label_confidence(overall_conf)}")
        else:
            st.warning("No transcript available. Please generate one first.")

    # ── Translation Tab ───────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 🌍 Google Translator (Optional)")
        if "result" in st.session_state:
            try:
                transcript_path = get_transcript_path()
                with st.spinner("Translating with Google..."):
                    translate_to_english(
                        transcript_path, st.session_state.result, source_lang="auto"
                    )
            except Exception as e:
                st.error(f"Translation failed: {e}")
        else:
            st.warning("Generate a transcript first.")

    # ── Q&A Tab ───────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### 💬 Ask Questions")
        if "english_translated_text" in st.session_state:
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.0,
                max_tokens=1024,
            )
            prompt = ChatPromptTemplate.from_template(
                """
                Answer the question using only the context provided.
                Give the most accurate response possible.

                <context>
                {context}
                </context>

                Question: {input}
                """
            )

            # MEDIUM FIX: load from persistent FAISS cache — avoid re-embedding
            video_url = st.session_state.get("m3u8_url", "unknown_video")
            if "vectors" not in st.session_state:
                with st.spinner("Building search index (cached after first run)..."):
                    st.session_state.vectors = get_or_build_vector_store(
                        st.session_state.english_translated_text, video_url
                    )

            query = st.chat_input("Ask something about the transcript...")
            if query:
                st.chat_message("user").write(query)
                retriever      = st.session_state.vectors.as_retriever()
                docs    = retriever.invoke(query)
                context = "\n\n".join(d.page_content for d in docs)
                messages = prompt.format_messages(context=context, input=query)
                answer  = llm.invoke(messages).content
                st.chat_message("assistant").write(answer)
        else:
            st.warning("Generate an English transcript first.")

    # ── Clips Tab ─────────────────────────────────────────────────────────────
    with tab5:
        st.markdown("### 🎬 Generate Clips")
        output_path = get_output_path()

        if "result_en" not in st.session_state:
            if "result" in st.session_state and os.path.exists(output_path):
                if st.button("Generate English Transcript for Clips"):
                    try:
                        with st.spinner("Building context to generate clips..."):
                            result_en = model.transcribe(
                                output_path,
                                task="translate",
                                word_timestamps=True,
                                verbose=True,
                            )
                        if result_en is None:
                            st.error("Whisper returned None — check if audio exists and is valid.")
                        else:
                            st.session_state.result_en = result_en
                            st.success("English transcript generated for clips!")
                    except Exception as e:
                        st.error(f"Failed: {e}")
            else:
                st.warning("Download audio and generate a transcript first.")

        if "result_en" in st.session_state:
            word     = st.text_input("Enter a word (English transcript) to clip:")
            duration = st.slider("Clip Duration (seconds)", 5, 30, 15)

            if st.button("Generate Clips"):
                timestamps = find_all_word_timestamps(st.session_state.result_en, word)
                if timestamps:
                    st.success(f"Found {len(timestamps)} occurrence(s) of '{word}'")
                    m3u8_url = st.session_state.get("m3u8_url", "")
                    temp_dir = _ensure_temp_dir()
                    for i, ts in enumerate(timestamps, start=1):
                        # CRITICAL FIX #4: clip files also use session-scoped temp dir
                        clip_file = os.path.join(temp_dir, f"clip_{word}_{i}.mp4")
                        generate_video_clip(ts, m3u8_url, clip_file, duration)
                        with st.container():
                            st.markdown(f"🎬 **Clip {i}** ({ts:.2f}s → {ts + duration:.2f}s)")
                            st.video(clip_file)
                else:
                    st.error(f"No occurrences of '{word}' found.")
        else:
            st.warning("Generate an English transcript first.")

else:
    st.info("Please select a Whisper model to begin.")
