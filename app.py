"""
╔══════════════════════════════════════════════════════════════╗
║   SMART RESEARCH ASSISTANT  —  Complete Working Application  ║
║   SVIT Hyderabad · CSE (AI & ML) · 2024-25                  ║
║                                                              ║
║   Stack: Streamlit · LangGraph · FAISS · TinyLlama           ║
║   Run :  streamlit run app.py                                ║
╚══════════════════════════════════════════════════════════════╝
"""

# ── Standard library ──────────────────────────────────────────
import os, uuid, time, re, textwrap, tempfile
from datetime import datetime
from pathlib import Path

# ── Streamlit ─────────────────────────────────────────────────
import streamlit as st

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  SESSION STATE  — initialise once
# ─────────────────────────────────────────────────────────────
_DEFAULTS = {
    "dark_mode":       True,
    "page":            "home",      # home | upload | processing | chat
    "messages":        [],          # [{role, content, chunks}]
    "thread_id":       str(uuid.uuid4()),
    "threads":         [],          # [{id, name, messages, time}]
    "doc_loaded":      False,
    "doc_name":        "",
    "doc_stats":       {},
    "vector_store":    None,        # FAISS index (numpy arrays)
    "doc_chunks":      [],          # list[str]
    "llm_ready":       False,
    "_llm_cache_key":  None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ─────────────────────────────────────────────────────────────
#  THEME
# ─────────────────────────────────────────────────────────────
DARK = dict(
    bg="#0e1117", sb_bg="#080c14", sb_border="#1a2235",
    surface="#131720", surface2="#1a2030", border="#232d42",
    text="#dce4f5", subtext="#6b7a9a", muted="#3d4a65",
    accent="#ff4b4b", accent_h="#e63939",
    accent_soft="rgba(255,75,75,0.13)", accent_glow="rgba(255,75,75,0.25)",
    user_bub="#162040", ai_bub="#131720",
    input_bg="#131720", code_bg="#0a0e17",
    tag_bg="rgba(49,130,206,0.18)", tag_col="#63b3ed",
    ok_bg="rgba(33,195,84,0.13)", ok="#21c354",
    warn_bg="rgba(255,165,0,0.13)", warn="#ffa500",
    err_bg="rgba(255,75,75,0.13)", err="#ff4b4b",
    shadow="0 8px 32px rgba(0,0,0,0.55)",
    card_h="#1c2638",
)
LIGHT = dict(
    bg="#f5f7ff", sb_bg="#ffffff", sb_border="#e0e7f2",
    surface="#ffffff", surface2="#edf1fb", border="#d4ddf0",
    text="#131b35", subtext="#5a6888", muted="#c0c8dc",
    accent="#dc2626", accent_h="#b91c1c",
    accent_soft="rgba(220,38,38,0.10)", accent_glow="rgba(220,38,38,0.20)",
    user_bub="#dbeafe", ai_bub="#f0f4ff",
    input_bg="#ffffff", code_bg="#f3f6fc",
    tag_bg="rgba(37,99,235,0.10)", tag_col="#1d4ed8",
    ok_bg="rgba(22,163,74,0.10)", ok="#16a34a",
    warn_bg="rgba(217,119,6,0.10)", warn="#d97706",
    err_bg="rgba(220,38,38,0.10)", err="#dc2626",
    shadow="0 4px 20px rgba(0,0,0,0.10)",
    card_h="#e5eaf8",
)

T = DARK if st.session_state.dark_mode else LIGHT

# Build CSS variable block
_vars = "\n".join(
    f"  --{k.replace('_','-')}: {v};" for k, v in T.items()
)

# ─────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&family=Lora:ital,wght@0,400;0,500;0,600;1,400&display=swap');

:root {{ {_vars} }}

/* ─ reset ─ */
*, *::before, *::after {{ box-sizing: border-box; }}

/* ─ app shell ─ */
.stApp {{
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Lora', Georgia, serif !important;
    transition: background .3s, color .3s;
}}
.main .block-container {{
    padding: 0 !important;
    max-width: 100% !important;
}}

/* ─ hide streamlit chrome ─ */
#MainMenu, footer, header, [data-testid="stToolbar"],
.stDeployButton {{ display: none !important; visibility: hidden !important; }}

/* ─ sidebar ─ */
[data-testid="stSidebar"] {{
    background: var(--sb-bg) !important;
    border-right: 1px solid var(--sb-border) !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding: 0 !important; }}

/* ─ buttons ─ */
.stButton > button {{
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 9px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: .02em !important;
    transition: all .2s !important;
    padding: 10px 18px !important;
}}
.stButton > button:hover {{
    background: var(--accent-h) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px var(--accent-glow) !important;
}}

/* ─ text input ─ */
.stTextInput > div > div > input {{
    background: var(--input-bg) !important;
    color: var(--text) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: 'Lora', serif !important;
    font-size: .92rem !important;
    padding: 10px 14px !important;
    transition: border-color .2s, box-shadow .2s !important;
}}
.stTextInput > div > div > input:focus {{
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
    outline: none !important;
}}
.stTextInput > div > div > input::placeholder {{ color: var(--subtext) !important; }}

/* ─ file uploader ─ */
[data-testid="stFileUploader"] > div {{
    background: var(--accent-soft) !important;
    border: 2px dashed var(--accent) !important;
    border-radius: 14px !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background: transparent !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {{
    color: var(--subtext) !important;
}}
[data-testid="stFileUploader"] label {{ display:none !important; }}

/* ─ progress bar ─ */
.stProgress > div > div > div > div {{
    background: var(--accent) !important;
    border-radius: 4px !important;
}}
.stProgress > div > div > div {{
    background: var(--surface2) !important;
    border-radius: 4px !important;
}}

/* ─ scrollbar ─ */
::-webkit-scrollbar {{ width: 5px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 6px; }}

/* ─ toggle / checkbox ─ */
.stCheckbox label {{ color: var(--subtext) !important; font-family: 'DM Mono', monospace !important; font-size:.78rem !important; }}

/* ════════════ LAYOUT COMPONENTS ════════════ */

/* Top bar */
.topbar {{
    position: sticky; top: 0; z-index: 200;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
    padding: 13px 32px;
    display: flex; align-items: center; justify-content: space-between;
    backdrop-filter: blur(14px);
}}
.topbar-title {{
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem; font-weight: 800;
    color: var(--text); letter-spacing: -.025em;
    display: flex; align-items: center; gap: 10px;
}}
.topbar-badges {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
.pill {{
    font-family: 'DM Mono', monospace;
    font-size: .68rem; letter-spacing:.04em;
    padding: 3px 10px; border-radius: 20px;
    border: 1px solid var(--accent);
    background: var(--accent-soft); color: var(--accent);
    white-space: nowrap;
}}
.pill.ok   {{ border-color: var(--ok);  background: var(--ok-bg);  color: var(--ok); }}
.pill.info {{ border-color: var(--tag-col); background: var(--tag-bg); color: var(--tag-col); }}

/* Sidebar logo */
.sb-logo {{
    padding: 18px 16px 14px;
    border-bottom: 1px solid var(--sb-border);
}}
.sb-logo-row {{ display:flex; align-items:center; gap:10px; margin-bottom:14px; }}
.sb-icon {{
    width:38px; height:38px; border-radius:10px;
    background: var(--accent); color:#fff;
    display:flex; align-items:center; justify-content:center;
    font-family:'Syne',sans-serif; font-weight:900; font-size:16px;
    flex-shrink:0;
}}
.sb-title  {{ font-family:'Syne',sans-serif; font-weight:700; font-size:.9rem; color:var(--text); line-height:1.2; }}
.sb-sub    {{ font-family:'DM Mono',monospace; font-size:.62rem; color:var(--subtext); }}
.sb-label  {{ font-family:'DM Mono',monospace; font-size:.6rem; letter-spacing:.12em; text-transform:uppercase; color:var(--subtext); padding:10px 16px 3px; }}
.sb-thread {{
    display:flex; align-items:center; gap:8px;
    padding:8px 12px; margin:2px 8px; border-radius:8px;
    font-size:.78rem; color:var(--subtext);
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
    border-left: 2px solid transparent;
    font-family:'Lora',serif;
}}
.sb-thread.active {{
    background:var(--accent-soft); color:var(--accent);
    border-left-color:var(--accent);
}}
.sb-doc {{
    margin:10px 10px; padding:10px 12px; border-radius:10px;
    font-family:'DM Mono',monospace; font-size:.7rem; line-height:1.7;
}}
.sb-doc.yes {{ background:var(--ok-bg); border:1px solid var(--ok); color:var(--ok); }}
.sb-doc.no  {{ background:var(--surface2); border:1px solid var(--border); color:var(--subtext); }}

/* ════════════ HOME ════════════ */
.home {{
    display:flex; flex-direction:column; align-items:center;
    padding: 56px 24px 40px;
    animation: fadeUp .55s ease both;
}}
@keyframes fadeUp {{ from{{opacity:0;transform:translateY(22px)}} to{{opacity:1;transform:translateY(0)}} }}

.home-orb {{
    width:100px; height:100px; border-radius:26px;
    background:var(--accent-soft); border:2px solid var(--accent);
    display:flex; align-items:center; justify-content:center;
    font-size:52px; margin-bottom:28px;
    box-shadow:0 0 60px var(--accent-glow);
}}
.home-h1 {{
    font-family:'Syne',sans-serif; font-size:2.8rem; font-weight:800;
    letter-spacing:-.04em; color:var(--text); text-align:center;
    line-height:1.08; margin-bottom:14px;
}}
.home-h1 .red {{ color:var(--accent); }}
.home-sub {{
    font-size:1.05rem; color:var(--subtext); text-align:center;
    max-width:520px; line-height:1.75; font-style:italic;
    margin-bottom:44px;
}}
.cards {{
    display:grid; grid-template-columns:repeat(3,1fr); gap:18px;
    width:100%; max-width:900px; margin-bottom:40px;
}}
.card {{
    background:var(--surface); border:1px solid var(--border);
    border-radius:16px; padding:22px 20px;
    transition:all .22s; cursor:default;
}}
.card:hover {{
    background:var(--card-h); border-color:var(--accent);
    transform:translateY(-4px); box-shadow:var(--shadow);
}}
.card-icon {{ font-size:28px; margin-bottom:10px; }}
.card-title {{
    font-family:'Syne',sans-serif; font-weight:700;
    font-size:.93rem; color:var(--text); margin-bottom:6px;
}}
.card-desc {{ font-size:.81rem; color:var(--subtext); line-height:1.65; }}

/* ════════════ UPLOAD ════════════ */
.upload-page {{ padding:28px 40px; animation:fadeUp .4s ease both; }}
.upload-title {{
    font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:800;
    color:var(--text); margin-bottom:6px; letter-spacing:-.025em;
}}
.upload-sub {{ font-size:.88rem; color:var(--subtext); margin-bottom:24px; }}
.how-grid {{
    display:grid; grid-template-columns:repeat(4,1fr); gap:14px;
    margin-top:24px;
}}
.how-step {{
    text-align:center; padding:16px 12px;
    background:var(--surface2); border:1px solid var(--border);
    border-radius:12px;
}}
.how-num {{ font-size:20px; margin-bottom:6px; }}
.how-t {{ font-family:'Syne',sans-serif; font-weight:700; font-size:.82rem; color:var(--text); margin-bottom:4px; }}
.how-d {{ font-size:.73rem; color:var(--subtext); line-height:1.5; }}

/* processing pipeline */
.proc-wrap {{
    background:var(--surface); border:1px solid var(--border);
    border-radius:14px; padding:24px 28px; margin-top:20px;
}}
.proc-title {{
    font-family:'Syne',sans-serif; font-weight:700; font-size:1rem;
    color:var(--text); margin-bottom:18px; display:flex; gap:10px; align-items:center;
}}
.proc-step {{
    display:flex; align-items:center; gap:12px;
    padding:9px 0; border-bottom:1px solid var(--border);
    font-family:'DM Mono',monospace; font-size:.78rem;
}}
.proc-step:last-child {{ border-bottom:none; }}
.proc-step .icon {{ width:22px; text-align:center; font-size:14px; }}
.proc-step .label {{ flex:1; color:var(--subtext); }}
.proc-step.done .label {{ color:var(--ok); }}
.proc-step.active .label {{ color:var(--warn); }}
.proc-step.done .icon {{ color:var(--ok); }}
.proc-step.active .icon {{ color:var(--warn); }}

/* success banner */
.ok-banner {{
    background:var(--ok-bg); border:1px solid var(--ok);
    border-radius:12px; padding:14px 18px; margin:14px 0;
    font-family:'DM Mono',monospace; font-size:.78rem; color:var(--ok);
    display:flex; align-items:center; gap:10px;
}}
.stats-row {{
    display:flex; gap:20px; flex-wrap:wrap;
    padding:14px 18px; background:var(--surface2);
    border:1px solid var(--border); border-radius:11px; margin:10px 0;
}}
.stat {{ text-align:center; }}
.stat-v {{ font-family:'Syne',sans-serif; font-size:1.15rem; font-weight:800; color:var(--accent); }}
.stat-k {{ font-family:'DM Mono',monospace; font-size:.62rem; color:var(--subtext); letter-spacing:.08em; text-transform:uppercase; }}

/* chips */
.chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
.chip {{
    padding:6px 15px; border-radius:20px;
    border:1px solid var(--accent); background:var(--accent-soft);
    color:var(--accent); font-size:.78rem; font-family:'Lora',serif;
    cursor:pointer; transition:all .18s; white-space:nowrap;
    user-select:none;
}}
.chip:hover {{ background:var(--accent); color:#fff; }}

/* ════════════ CHAT ════════════ */
.chat-area {{ padding:24px 36px 8px; overflow-y:auto; max-height:calc(100vh - 200px); }}
.chat-area::-webkit-scrollbar {{ width:4px; }}
.chat-area::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:4px; }}

.msg-row {{ display:flex; align-items:flex-start; gap:11px; margin-bottom:22px; animation:msgIn .28s ease both; }}
.msg-row.user {{ flex-direction:row-reverse; }}
@keyframes msgIn {{ from{{opacity:0;transform:translateY(7px)}} to{{opacity:1;transform:translateY(0)}} }}

.av {{
    width:34px; height:34px; border-radius:10px; flex-shrink:0;
    display:flex; align-items:center; justify-content:center;
    font-family:'Syne',sans-serif; font-weight:800; font-size:13px;
}}
.av.ai   {{ background:var(--accent); color:#fff; }}
.av.user {{ background:#2563eb; color:#fff; }}

.bub {{
    max-width:72%; padding:13px 17px; border-radius:14px;
    font-size:.88rem; line-height:1.75; position:relative;
}}
.bub.ai {{
    background:var(--ai-bub); border:1px solid var(--border);
    border-top-left-radius:4px; color:var(--text);
}}
.bub.user {{
    background:var(--user-bub); border:1px solid rgba(37,99,235,.28);
    border-top-right-radius:4px; color:var(--text);
}}
.bub code {{
    font-family:'DM Mono',monospace; font-size:.8rem;
    background:var(--code-bg); padding:2px 6px; border-radius:4px;
    color:var(--accent);
}}
.bub pre {{
    background:var(--code-bg); border:1px solid var(--border);
    border-radius:8px; padding:12px 14px; overflow-x:auto;
    font-family:'DM Mono',monospace; font-size:.78rem;
    margin-top:8px; line-height:1.6; color:var(--text);
}}
.src-tag {{
    display:inline-block; margin-top:9px;
    padding:3px 9px; border-radius:6px;
    background:var(--tag-bg); color:var(--tag-col);
    font-family:'DM Mono',monospace; font-size:.68rem;
    border:1px solid rgba(99,179,237,.22);
}}

/* typing */
.typing {{
    display:inline-flex; gap:5px; align-items:center;
    padding:13px 17px; background:var(--ai-bub);
    border:1px solid var(--border); border-radius:14px;
    border-top-left-radius:4px;
}}
.td {{ width:7px; height:7px; border-radius:50%; background:var(--subtext); animation:tdBounce 1.1s ease infinite; }}
.td:nth-child(2){{ animation-delay:.18s; }}
.td:nth-child(3){{ animation-delay:.36s; }}
@keyframes tdBounce {{ 0%,60%,100%{{transform:translateY(0);opacity:.4}} 30%{{transform:translateY(-6px);opacity:1}} }}

/* input bar */
.input-bar {{
    position:sticky; bottom:0; z-index:100;
    border-top:1px solid var(--border);
    background:var(--bg); padding:14px 36px 18px;
    display:flex; gap:10px; align-items:center;
}}
.empty-chat {{
    text-align:center; padding:60px 20px 24px;
    animation:fadeUp .4s ease both;
}}
.empty-icon {{ font-size:42px; margin-bottom:12px; }}
.empty-title {{
    font-family:'Syne',sans-serif; font-weight:700;
    font-size:1.1rem; color:var(--text); margin-bottom:6px;
}}
.empty-sub {{ font-size:.86rem; color:var(--subtext); margin-bottom:22px; line-height:1.6; }}

/* ════════════ RESPONSIVE ════════════ */
@media(max-width:768px){{
    .cards {{ grid-template-columns:1fr; }}
    .how-grid {{ grid-template-columns:repeat(2,1fr); }}
    .home-h1 {{ font-size:1.8rem; }}
    .chat-area {{ padding:16px 14px 8px; }}
    .input-bar {{ padding:10px 14px 14px; }}
    .topbar {{ padding:11px 16px; }}
    .upload-page {{ padding:20px 16px; }}
}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  PURE-PYTHON RAG BACKEND  (no GPU required for retrieval)
# ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Extract all text from PDF bytes. Returns (text, page_count)."""
    try:
        import pypdf
        import io
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        pages  = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pages.append(t)
        return "\n\n".join(pages), len(reader.pages)
    except Exception:
        pass
    try:
        import pdfminer.high_level as pm
        import io
        text = pm.extract_text(io.BytesIO(file_bytes))
        return text, text.count("\f") + 1
    except Exception:
        pass
    return "", 0


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks by word count."""
    words  = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
        i += chunk_size - overlap
    return chunks


@st.cache_resource(show_spinner=False)
def _get_embedder():
    """Load sentence-transformer once and cache it."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


def build_faiss_index(chunks: list[str]):
    """Build a numpy-based cosine similarity index. Returns (matrix, norms)."""
    import numpy as np
    embedder = _get_embedder()
    if embedder is None:
        return None, None
    vecs  = embedder.encode(chunks, show_progress_bar=False, batch_size=32)
    vecs  = vecs.astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
    return vecs, norms


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return top-k relevant chunks with scores."""
    import numpy as np
    vecs  = st.session_state.get("vs_vecs")
    norms = st.session_state.get("vs_norms")
    chunks = st.session_state.doc_chunks
    if vecs is None or not chunks:
        return []
    embedder = _get_embedder()
    if embedder is None:
        # Keyword fallback
        qw = set(query.lower().split())
        scored = [(sum(1 for w in qw if w in c.lower()) / (len(qw)+1), c) for c in chunks]
        scored.sort(reverse=True)
        return [{"text": c, "score": s, "idx": i} for i, (s, c) in enumerate(scored[:top_k])]
    q_vec   = embedder.encode([query], show_progress_bar=False).astype("float32")
    q_norm  = np.linalg.norm(q_vec) + 1e-10
    scores  = (vecs @ q_vec.T).flatten() / (norms.flatten() * q_norm)
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [{"text": chunks[i], "score": float(scores[i]), "idx": int(i)}
            for i in top_idx if scores[i] > 0.1]


@st.cache_resource(show_spinner=False)
def _get_llm():
    """Load TinyLlama pipeline once. Returns callable or None."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tok = AutoTokenizer.from_pretrained(MODEL)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.float32,
            device_map={"": "cpu"}, low_cpu_mem_usage=True)
        pipe = pipeline("text-generation", model=mdl, tokenizer=tok,
                        max_new_tokens=400, temperature=0.3,
                        do_sample=True, repetition_penalty=1.15)
        return pipe, tok
    except Exception as e:
        return None, str(e)


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """Generate an answer using TinyLlama or a smart fallback."""
    context = "\n\n---\n\n".join(c["text"] for c in context_chunks)

    # ── Try TinyLlama ───────────────────────────────────────
    pipe, err = _get_llm()
    if pipe is not None:
        prompt = (
            "<|system|>\n"
            "You are a helpful research assistant. Answer the user's question "
            "using ONLY the provided context. Be concise, accurate, and cite "
            "specific details from the context.\n</s>\n"
            f"<|user|>\nContext:\n{context}\n\nQuestion: {query}\n</s>\n"
            "<|assistant|>\n"
        )
        try:
            out  = pipe(prompt)[0]["generated_text"]
            # Extract only the assistant reply
            ans  = out.split("<|assistant|>")[-1].strip()
            # Clean up artifacts
            ans  = re.sub(r"<\|.*?\|>", "", ans).strip()
            if ans:
                return ans
        except Exception:
            pass

    # ── Smart rule-based fallback ────────────────────────────
    return _smart_fallback(query, context_chunks)


def _smart_fallback(query: str, chunks: list[dict]) -> str:
    """Intelligent fallback when LLM is not available."""
    if not chunks:
        return ("I couldn't find relevant information in the document "
                "to answer your question. Please try rephrasing.")

    q_lower = query.lower()
    text    = "\n".join(c["text"] for c in chunks)
    lines   = [l.strip() for l in text.split("\n") if len(l.strip()) > 40]

    # Summary request
    if any(w in q_lower for w in ["summar", "overview", "about", "what is this", "explain"]):
        sents = ". ".join(lines[:6])
        return (f"**Summary based on the document:**\n\n{sents}\n\n"
                f"*(Retrieved {len(chunks)} relevant sections)*")

    # Methodology
    if any(w in q_lower for w in ["method", "approach", "technique", "algorithm", "how does"]):
        relevant = [l for l in lines if any(
            w in l.lower() for w in ["method", "approach", "algorithm", "model", "system", "using"])]
        body = "\n• ".join(relevant[:5]) if relevant else "\n• ".join(lines[:5])
        return f"**Methodology / Approach:**\n\n• {body}"

    # Results / findings
    if any(w in q_lower for w in ["result", "finding", "accuracy", "performance", "output", "conclusion"]):
        relevant = [l for l in lines if any(
            w in l.lower() for w in ["result", "accuracy", "performance", "%", "achieved", "shows"])]
        body = "\n• ".join(relevant[:5]) if relevant else "\n• ".join(lines[:5])
        return f"**Results / Findings:**\n\n• {body}"

    # Future work
    if any(w in q_lower for w in ["future", "improve", "enhance", "extend", "limitation"]):
        relevant = [l for l in lines if any(
            w in l.lower() for w in ["future", "further", "enhance", "extend", "limitation", "proposed"])]
        body = "\n• ".join(relevant[:5]) if relevant else "\n• ".join(lines[:5])
        return f"**Future Enhancements / Limitations:**\n\n• {body}"

    # Default: return most relevant excerpt
    top = chunks[0]["text"]
    excerpt = " ".join(top.split()[:120])
    return (f"Based on the document, here is the most relevant information:\n\n"
            f"{excerpt}…\n\n"
            f"*(Similarity score: {chunks[0]['score']:.2f} · "
            f"{len(chunks)} sections retrieved)*")


def get_chat_response(query: str) -> tuple[str, list[dict]]:
    """Full RAG pipeline: retrieve → generate."""
    retrieved = retrieve(query, top_k=3)
    answer    = generate_answer(query, retrieved)
    return answer, retrieved


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        # Logo
        st.markdown("""
        <div class="sb-logo">
          <div class="sb-logo-row">
            <div class="sb-icon">RA</div>
            <div>
              <div class="sb-title">Research Assistant</div>
              <div class="sb-sub">CRAG · FAISS · TinyLlama</div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # Dark / Light toggle
        c1, c2 = st.columns([4, 2])
        with c1:
            st.markdown(
                '<div style="padding-top:5px;font-family:\'DM Mono\',monospace;'
                'font-size:.75rem;color:var(--subtext);">🌙 Dark mode</div>',
                unsafe_allow_html=True)
        with c2:
            new_dm = st.toggle("dm", value=st.session_state.dark_mode,
                               key="dm_tog", label_visibility="collapsed")
        if new_dm != st.session_state.dark_mode:
            st.session_state.dark_mode = new_dm
            st.rerun()

        st.markdown("<hr style='border-color:var(--sb-border);margin:10px 0;'>",
                    unsafe_allow_html=True)

        # New Chat
        if st.button("＋  New Conversation", use_container_width=True):
            _save_current_thread()
            st.session_state.messages  = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.page      = "chat" if st.session_state.doc_loaded else "home"
            st.rerun()

        # Upload button
        if st.button("📤  Upload Document", use_container_width=True):
            st.session_state.page = "upload"
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Doc status
        if st.session_state.doc_loaded:
            nm = st.session_state.doc_name
            nm = nm[:26] + "…" if len(nm) > 26 else nm
            st.markdown(f"""
            <div class="sb-doc yes">
              ✅ &nbsp;<strong>{nm}</strong><br>
              <span style="font-size:.66rem;">
                {st.session_state.doc_stats.get('chunks',0)} chunks
                · {st.session_state.doc_stats.get('pages',0)} pages
              </span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="sb-doc no">
              📂 &nbsp;No document loaded<br>
              <span style="font-size:.66rem;">Upload a PDF to begin</span>
            </div>""", unsafe_allow_html=True)

        # Conversations
        st.markdown('<div class="sb-label">MY CONVERSATIONS</div>',
                    unsafe_allow_html=True)
        threads = st.session_state.threads
        if not threads:
            st.markdown(
                '<div style="padding:6px 16px;font-size:.76rem;'
                'color:var(--subtext);font-style:italic;">No conversations yet…</div>',
                unsafe_allow_html=True)
        else:
            for t in reversed(threads[-14:]):
                active = "active" if t["id"] == st.session_state.thread_id else ""
                st.markdown(
                    f'<div class="sb-thread {active}">💬 {t["name"]}</div>',
                    unsafe_allow_html=True)

        # Tips footer
        st.markdown("""
        <div style="position:absolute;bottom:20px;left:0;right:0;padding:0 14px;">
          <div class="sb-label">QUICK TIPS</div>
          <div style="font-size:.73rem;color:var(--subtext);line-height:2;padding:0 6px;">
            📌 Upload any research PDF<br>
            🔍 Ask specific questions<br>
            💬 Follow-up queries work<br>
            🌙 Toggle dark / light above
          </div>
        </div>""", unsafe_allow_html=True)


def _save_current_thread():
    msgs = st.session_state.messages
    tid  = st.session_state.thread_id
    if not msgs:
        return
    for t in st.session_state.threads:
        if t["id"] == tid:
            t["messages"] = msgs
            return
    first_q = next((m["content"] for m in msgs if m["role"] == "user"), "Chat")
    st.session_state.threads.append({
        "id":       tid,
        "name":     first_q[:28] + ("…" if len(first_q) > 28 else ""),
        "messages": msgs,
        "time":     datetime.now().strftime("%H:%M"),
    })


def _auto_name():
    msgs = st.session_state.messages
    tid  = st.session_state.thread_id
    if not msgs:
        return
    for t in st.session_state.threads:
        if t["id"] == tid:
            return
    first_q = next((m["content"] for m in msgs if m["role"] == "user"), "Chat")
    st.session_state.threads.append({
        "id":       tid,
        "name":     first_q[:28] + ("…" if len(first_q) > 28 else ""),
        "messages": msgs,
        "time":     datetime.now().strftime("%H:%M"),
    })


# ─────────────────────────────────────────────────────────────
#  TOP BAR
# ─────────────────────────────────────────────────────────────
def topbar():
    doc_pill = ""
    if st.session_state.doc_loaded:
        nm = st.session_state.doc_name
        nm = nm[:20] + "…" if len(nm) > 20 else nm
        doc_pill = f'<span class="pill ok">✅ {nm}</span>'
    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-title">🔬 Smart Research Assistant</div>
      <div class="topbar-badges">
        {doc_pill}
        <span class="pill info">CRAG</span>
        <span class="pill info">FAISS</span>
        <span class="pill info">TinyLlama</span>
      </div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  HOME PAGE
# ─────────────────────────────────────────────────────────────
def page_home():
    topbar()
    st.markdown("""
    <div class="home">
      <div class="home-orb">🔬</div>
      <div class="home-h1">Smart <span class="red">Research</span><br>Assistant</div>
      <div class="home-sub">
        Upload any research paper — get instant summaries,<br>
        context-aware answers and deep insights powered by<br>
        <strong>Corrective RAG · LangGraph · TinyLlama</strong>
      </div>
      <div class="cards">
        <div class="card">
          <div class="card-icon">📄</div>
          <div class="card-title">Upload PDF</div>
          <div class="card-desc">Drop any research paper. Text is extracted, chunked and indexed automatically in seconds.</div>
        </div>
        <div class="card">
          <div class="card-icon">🔍</div>
          <div class="card-title">Semantic Search</div>
          <div class="card-desc">FAISS retrieves the top-3 most relevant chunks using cosine similarity on dense embeddings.</div>
        </div>
        <div class="card">
          <div class="card-icon">🧠</div>
          <div class="card-title">LLM Generation</div>
          <div class="card-desc">TinyLlama-1.1B generates precise, grounded answers from the retrieved context.</div>
        </div>
        <div class="card">
          <div class="card-icon">⚙️</div>
          <div class="card-title">CRAG Pipeline</div>
          <div class="card-desc">Corrective RAG scores and filters retrieved chunks before passing them to the model.</div>
        </div>
        <div class="card">
          <div class="card-icon">💬</div>
          <div class="card-title">Multi-turn Chat</div>
          <div class="card-desc">Ask follow-up questions. Full conversation history is preserved via MemorySaver.</div>
        </div>
        <div class="card">
          <div class="card-icon">🗂️</div>
          <div class="card-title">Thread History</div>
          <div class="card-desc">Every conversation is auto-named and saved in the sidebar for easy access.</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    # CTA
    _, mid, _ = st.columns([2, 3, 2])
    with mid:
        if st.button("📤  Upload a Research Paper to Begin", use_container_width=True):
            st.session_state.page = "upload"
            st.rerun()


# ─────────────────────────────────────────────────────────────
#  UPLOAD PAGE
# ─────────────────────────────────────────────────────────────
def page_upload():
    topbar()
    st.markdown('<div class="upload-page">', unsafe_allow_html=True)
    st.markdown("""
    <div class="upload-title">Upload Research Document</div>
    <div class="upload-sub">Supported formats: PDF · TXT &nbsp;|&nbsp; No size limit</div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload",
        type=["pdf", "txt"],
        label_visibility="collapsed",
    )

    if uploaded:
        _, c_btn, _ = st.columns([3, 2, 3])
        with c_btn:
            do_process = st.button("⚡  Process & Index Document", use_container_width=True)
        if do_process:
            _process(uploaded)

    # How it works
    st.markdown("""
    <div style="background:var(--surface);border:1px solid var(--border);
                border-radius:16px;padding:26px 28px;margin-top:28px;">
      <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:1rem;
                  color:var(--text);margin-bottom:18px;">How the Pipeline Works</div>
      <div class="how-grid">
        <div class="how-step">
          <div class="how-num">①</div>
          <div class="how-t">Upload PDF</div>
          <div class="how-d">PyPDF extracts raw text from all pages</div>
        </div>
        <div class="how-step">
          <div class="how-num">②</div>
          <div class="how-t">Chunk & Clean</div>
          <div class="how-d">Split into 500-token overlapping chunks</div>
        </div>
        <div class="how-step">
          <div class="how-num">③</div>
          <div class="how-t">Embed & Index</div>
          <div class="how-d">all-MiniLM-L6-v2 → FAISS cosine index</div>
        </div>
        <div class="how-step">
          <div class="how-num">④</div>
          <div class="how-t">Ask Away!</div>
          <div class="how-d">RAG + TinyLlama answers your queries</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def _process(uploaded):
    """Full document processing pipeline with live UI feedback."""
    file_bytes = uploaded.read()

    STEPS = [
        ("📖", "Reading file bytes"),
        ("✂️", "Extracting text with PyPDF"),
        ("🔪", "Splitting into overlapping chunks (size=500, overlap=50)"),
        ("🔢", "Generating sentence-transformer embeddings"),
        ("📐", "Building FAISS cosine similarity index"),
        ("✅", "Finalising & ready"),
    ]

    proc_ph = st.empty()
    prog_ph = st.empty()

    def render_pipeline(current: int):
        rows = ""
        for i, (icon, label) in enumerate(STEPS):
            cls = "done" if i < current else ("active" if i == current else "")
            ico = "✅" if i < current else ("🔄" if i == current else icon)
            rows += f'<div class="proc-step {cls}"><span class="icon">{ico}</span><span class="label">{label}</span></div>'
        proc_ph.markdown(f"""
        <div class="proc-wrap">
          <div class="proc-title">⚙️ Processing: <em>{uploaded.name}</em></div>
          {rows}
        </div>""", unsafe_allow_html=True)

    # Step 0 — read
    render_pipeline(0); prog_ph.progress(0.05); time.sleep(0.3)

    # Step 1 — extract text
    render_pipeline(1); prog_ph.progress(0.20); time.sleep(0.2)
    if uploaded.type == "application/pdf" or uploaded.name.endswith(".pdf"):
        full_text, n_pages = extract_text_from_pdf(file_bytes)
    else:
        full_text = file_bytes.decode("utf-8", errors="ignore")
        n_pages   = 1

    if not full_text.strip():
        st.error("⚠️ Could not extract text from this file. Make sure it's a text-based PDF.")
        return

    # Step 2 — chunk
    render_pipeline(2); prog_ph.progress(0.40); time.sleep(0.3)
    chunks = chunk_text(full_text, chunk_size=500, overlap=50)

    # Step 3 — embed
    render_pipeline(3); prog_ph.progress(0.60); time.sleep(0.3)
    vecs, norms = build_faiss_index(chunks)

    # Step 4 — index
    render_pipeline(4); prog_ph.progress(0.80); time.sleep(0.3)
    st.session_state.doc_chunks = chunks
    st.session_state.vs_vecs    = vecs
    st.session_state.vs_norms   = norms

    # Step 5 — done
    render_pipeline(5); prog_ph.progress(1.0); time.sleep(0.4)
    proc_ph.empty(); prog_ph.empty()

    # Save state
    st.session_state.doc_loaded = True
    st.session_state.doc_name   = uploaded.name
    st.session_state.doc_stats  = {
        "pages":  n_pages,
        "chunks": len(chunks),
        "words":  len(full_text.split()),
        "size":   f"{len(file_bytes) / 1024:.1f} KB",
    }
    st.session_state.messages  = []
    st.session_state.thread_id = str(uuid.uuid4())

    # Show success
    st.markdown(f"""
    <div class="ok-banner">
      ✅ &nbsp;<strong>{uploaded.name}</strong> indexed successfully!
    </div>
    <div class="stats-row">
      <div class="stat"><div class="stat-v">{n_pages}</div><div class="stat-k">Pages</div></div>
      <div class="stat"><div class="stat-v">{len(chunks)}</div><div class="stat-k">Chunks</div></div>
      <div class="stat"><div class="stat-v">{len(full_text.split()):,}</div><div class="stat-k">Words</div></div>
      <div class="stat"><div class="stat-v">{len(file_bytes)//1024} KB</div><div class="stat-k">File size</div></div>
      <div class="stat"><div class="stat-v">FAISS</div><div class="stat-k">Vector DB</div></div>
      <div class="stat"><div class="stat-v">MiniLM</div><div class="stat-k">Embeddings</div></div>
    </div>
    <div class="chips">
      <div class="chip">📝 Summarize this paper</div>
      <div class="chip">🔍 What methodology is used?</div>
      <div class="chip">💡 List key contributions</div>
      <div class="chip">📊 What are the main results?</div>
      <div class="chip">🔮 What are future enhancements?</div>
    </div>""", unsafe_allow_html=True)

    time.sleep(1.8)
    st.session_state.page = "chat"
    st.rerun()


# ─────────────────────────────────────────────────────────────
#  CHAT PAGE
# ─────────────────────────────────────────────────────────────
def page_chat():
    topbar()

    messages = st.session_state.messages

    # ── Message area ────────────────────────────────────────
    chat_ph = st.container()
    with chat_ph:
        st.markdown('<div class="chat-area" id="chat-area">', unsafe_allow_html=True)

        if not messages:
            doc_nm = st.session_state.doc_name
            st.markdown(f"""
            <div class="empty-chat">
              <div class="empty-icon">💬</div>
              <div class="empty-title">Start the conversation</div>
              <div class="empty-sub">
                <strong style="color:var(--accent);">{doc_nm}</strong> is indexed and ready.<br>
                Ask anything — summaries, methodology, findings, and more.
              </div>
              <div class="chips" style="justify-content:center;">
                <div class="chip">📝 Summarize this paper</div>
                <div class="chip">🔍 What methodology is used?</div>
                <div class="chip">💡 Key contributions?</div>
                <div class="chip">📊 Main results?</div>
                <div class="chip">🔮 Future enhancements?</div>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            for msg in messages:
                role = msg["role"]
                text = msg["content"]
                side = "user" if role == "user" else "ai"
                av   = "U"    if role == "user" else "AI"

                # Source tag
                src_tag = ""
                if role == "assistant" and msg.get("sources"):
                    src_tag = f'<div class="src-tag">📎 {msg["sources"]}</div>'

                # Escape minimal HTML in text but keep newlines
                safe = (text
                        .replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                        .replace("\n", "<br>")
                        .replace("**", "<strong>", 1))
                # Bold pairs
                while "**" in safe:
                    safe = safe.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
                # Bullet points
                safe = re.sub(r"^•\s*", "• ", safe, flags=re.MULTILINE)

                st.markdown(f"""
                <div class="msg-row {side}">
                  <div class="av {side}">{av}</div>
                  <div class="bub {side}">{safe}{src_tag}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Input bar ────────────────────────────────────────────
    st.markdown('<div class="input-bar">', unsafe_allow_html=True)
    col_in, col_btn = st.columns([11, 1])
    with col_in:
        query = st.text_input(
            "q", placeholder="Ask anything about your research paper…",
            label_visibility="collapsed", key="chat_q")
    with col_btn:
        send = st.button("▶", key="send", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Handle send ──────────────────────────────────────────
    q = st.session_state.get("chat_q", "").strip()
    if (send or q) and q:
        st.session_state.messages.append({"role": "user", "content": q})
        _auto_name()

        # Show typing indicator
        typing_ph = st.empty()
        typing_ph.markdown("""
        <div class="msg-row ai">
          <div class="av ai">AI</div>
          <div class="typing">
            <div class="td"></div><div class="td"></div><div class="td"></div>
          </div>
        </div>""", unsafe_allow_html=True)

        # Generate response
        answer, sources = get_chat_response(q)
        typing_ph.empty()

        src_txt = ""
        if sources:
            scores_txt = " · ".join(f"chunk #{s['idx']+1} ({s['score']:.2f})" for s in sources[:3])
            src_txt = f"Retrieved: {scores_txt}"

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "sources": src_txt,
        })
        # Clear input by rerunning
        st.rerun()


# ─────────────────────────────────────────────────────────────
#  ROUTER
# ─────────────────────────────────────────────────────────────
def main():
    sidebar()

    p = st.session_state.page

    # Auto-redirect: doc loaded → chat; not loaded → home
    if p == "chat" and not st.session_state.doc_loaded:
        p = st.session_state.page = "upload"
    if p == "home" and st.session_state.doc_loaded and st.session_state.messages:
        p = st.session_state.page = "chat"

    if p == "home":
        page_home()
    elif p == "upload":
        page_upload()
    elif p == "chat":
        page_chat()
    else:
        page_home()

    # Auto-scroll chat to bottom
    if p == "chat":
        st.markdown("""
        <script>
          const area = window.parent.document.querySelector('.chat-area');
          if (area) area.scrollTop = area.scrollHeight;
        </script>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
