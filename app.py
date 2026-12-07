import os
import re
import sys
import json
import time
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Ensure current directory is in path so 'agent' is always resolved
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from agent import WordAnalysisOutput  # type: ignore

# Load environment variables (.env)
load_dotenv()

# 1. Page Configuration
st.set_page_config(
    page_title="LexiAI | English-Sinhala Vocabulary Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom Professional CSS Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #2563EB, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .word-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        color: white;
        padding: 1.4rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
    }
    .word-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.5px;
    }
    .phonetic-text {
        font-size: 1.15rem;
        color: #BFDBFE;
        font-family: monospace;
        margin-top: 0.2rem;
    }
    .meaning-card {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 1rem 1.3rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
    }
    .sinhala-text {
        font-size: 1.2rem;
        font-weight: 600;
        color: #0F172A;
    }
    .pos-badge {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1E40AF;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-left: 0.5rem;
        text-transform: uppercase;
    }
    .example-text {
        font-size: 1rem;
        color: #334155;
        margin-top: 0.4rem;
        font-style: italic;
    }
    .pill-synonym {
        display: inline-block;
        background-color: #F1F5F9;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        margin: 0.25rem;
        font-weight: 500;
        font-size: 0.92rem;
    }
    .pill-formal {
        display: inline-block;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        margin: 0.25rem;
        font-weight: 600;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)

# 3. Instant Browser Speech Button Component
def speak_button(text: str, label: str = "🔊 Pronounce", btn_id: str = "btn1"):
    safe_text = json.dumps(text)
    html_code = f"""
    <button id="{btn_id}" onclick='
        window.speechSynthesis.cancel();
        const msg = new SpeechSynthesisUtterance({safe_text});
        msg.lang = "en-US";
        msg.rate = 0.95;
        window.speechSynthesis.speak(msg);
    ' style="
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 8px 16px;
        border-radius: 8px;
        font-family: sans-serif;
        font-size: 14px;
        font-weight: 600;
        cursor: pointer;
        transition: 0.2s;
    " onmouseover="this.style.backgroundColor='#DBEAFE'" onmouseout="this.style.backgroundColor='#EFF6FF'">
        {label}
    </button>
    """
    components.html(html_code, height=45)

# 4. Cached GenAI Client (Initializes once for fast performance)
@st.cache_resource
def get_genai_client():
    return genai.Client()

# 5. Fast Word Analysis with Caching, Script Filtering, and Retry Fallback
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_word_analysis(word: str, max_retries: int = 3) -> dict:
    client = get_genai_client()
    prompt = (
        f"Analyze the English word '{word}'. Return concise JSON with:\n"
        f"1. IPA phonetic transcription.\n"
        f"2. Top 2 to 3 most common Sinhala meanings. CRITICAL: For 'sinhala_meaning', output ONLY pure Sinhala Unicode characters (U+0D80 to U+0DFF). Never include Hebrew, Arabic, Tamil, or English words.\n"
        f"3. One simple, natural English example sentence per meaning (no Sinhala translation for sentences).\n"
        f"4. 3 to 5 suitable English synonyms.\n"
        f"5. Formal or professional alternatives if applicable."
    )

    use_zero_thinking = True

    for attempt in range(max_retries):
        try:
            config_kwargs = {
                "response_mime_type": "application/json",
                "response_schema": WordAnalysisOutput,
                "temperature": 0.2,
            }
            if use_zero_thinking:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )

            data = json.loads(response.text)

            # Filter out any non-Sinhala script characters (e.g., accidental Hebrew/Arabic tokens)
            for m in data.get("meanings", []):
                raw_meaning = m.get("sinhala_meaning", "")
                cleaned = re.sub(r"[^\u0D80-\u0DFF\s,()/-]", "", raw_meaning)
                m["sinhala_meaning"] = re.sub(r"\s+", " ", cleaned).strip()

            return data

        except Exception as e:
            err_msg = str(e)
            # If thinking_budget=0 is unsupported on this model variant, retry without it
            if use_zero_thinking and ("thinking" in err_msg.lower() or "400" in err_msg):
                use_zero_thinking = False
                continue
            # Retry on temporary 503 overload
            if "503" in err_msg and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise e

    raise RuntimeError("Failed to get a response after multiple attempts.")

# 6. Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = {}
if "selected_word" not in st.session_state:
    st.session_state.selected_word = None

# 7. Sidebar: Search History & Quick Examples
with st.sidebar:
    st.markdown("### 📚 Vocabulary History")
    st.caption("Click any previously searched word for instant review.")

    if st.session_state.history:
        for saved_word in reversed(list(st.session_state.history.keys())):
            if st.button(f"🔹 {saved_word.capitalize()}", key=f"hist_{saved_word}", use_container_width=True):
                st.session_state.selected_word = saved_word
        st.divider()
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = {}
            st.session_state.selected_word = None
            st.rerun()
    else:
        st.info("Searched words will appear here.")

    st.divider()
    st.markdown("### 💡 Quick Try")
    sample_words = ["Enhance", "Resilient", "Inevitable", "Ambiguous"]
    cols_sample = st.columns(2)
    for idx, sample in enumerate(sample_words):
        with cols_sample[idx % 2]:
            if st.button(sample, key=f"sample_{sample}", use_container_width=True):
                st.session_state.quick_query = sample

# 8. Main Header & Search Bar
st.markdown('<div class="main-header">🎓 LexiAI Vocabulary Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Fast English-to-Sinhala definitions, instant pronunciation, contextual sentences, and synonyms.</div>',
    unsafe_allow_html=True,
)

default_input = st.session_state.pop("quick_query", "")

with st.form(key="search_form", clear_on_submit=False):
    col_input, col_btn = st.columns([4, 1])
    with col_input:
        word_input = st.text_input(
            "Enter an English word",
            value=default_input,
            placeholder="Type an English word (e.g., Mitigate, Paradigm, Scrutinize)...",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Analyze Word", type="primary", use_container_width=True)

# 9. Process Input
target_word = word_input.strip() if submitted else (default_input if default_input else None)

if target_word:
    clean_key = target_word.lower()
    if clean_key in st.session_state.history:
        st.session_state.selected_word = clean_key
    else:
        with st.spinner(f"Analyzing '{target_word}'..."):
            try:
                result_data = fetch_word_analysis(target_word)
                st.session_state.history[clean_key] = result_data
                st.session_state.selected_word = clean_key
            except Exception as err:
                st.error(f"Unable to process '{target_word}'. Details: {err}")

# 10. Render Dashboard
if st.session_state.selected_word and st.session_state.selected_word in st.session_state.history:
    data = st.session_state.history[st.session_state.selected_word]
    word_str = data.get("word", "").capitalize()
    phonetic_str = data.get("phonetic", "")

    col_banner, col_audio = st.columns([3, 1])
    with col_banner:
        st.markdown(
            f"""
            <div class="word-banner">
                <p class="word-title">{word_str}</p>
                <p class="phonetic-text">{phonetic_str}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_audio:
        st.markdown("**Word Pronunciation**")
        speak_button(word_str, label="🔊 Listen to Word", btn_id="word_audio")

    left_col, right_col = st.columns([1.6, 1], gap="large")

    with left_col:
        st.subheader("📖 Common Sinhala Meanings & Usage")
        meanings = data.get("meanings", [])
        if meanings:
            for i, m in enumerate(meanings, start=1):
                sentence = m.get("english_sentence", "")
                st.markdown(
                    f"""
                    <div class="meaning-card">
                        <div>
                            <span class="sinhala-text">{i}. {m.get('sinhala_meaning', '')}</span>
                            <span class="pos-badge">{m.get('part_of_speech', '')}</span>
                        </div>
                        <div class="example-text">“{sentence}”</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if sentence:
                    speak_button(sentence, label=f"🔊 Listen to Example {i}", btn_id=f"ex_audio_{i}")
        else:
            st.warning("No meanings returned for this word.")

    with right_col:
        st.subheader("🔄 Suitable Synonyms")
        synonyms = data.get("synonyms", [])
        if synonyms:
            pills_html = "".join([f'<span class="pill-synonym">{s}</span>' for s in synonyms])
            st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.caption("No synonyms available.")

        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("💼 Professional / Formal Alternatives")
        prof_words = data.get("professional_alternatives", [])
        if prof_words:
            prof_html = "".join([f'<span class="pill-formal">{p}</span>' for p in prof_words])
            st.markdown(prof_html, unsafe_allow_html=True)
        else:
            st.caption("No distinct formal equivalent.")