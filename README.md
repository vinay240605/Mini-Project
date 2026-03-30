# 🔬 Smart Research Assistant
### SVIT Hyderabad · CSE (AI & ML) · 2024–25
> Corrective Retrieval-Augmented Generation (CRAG) · LangGraph · TinyLlama · FAISS

---

## ✨ Features
| Feature | Detail |
|---|---|
| 📄 PDF Upload | Drag-and-drop any research paper |
| 🔍 Semantic Search | FAISS cosine similarity over dense embeddings |
| 🧠 LLM Answers | TinyLlama-1.1B-Chat generates grounded responses |
| ⚙️ CRAG Pipeline | Corrective RAG scores & filters chunks before generation |
| 💬 Multi-turn Chat | Full history preserved via MemorySaver |
| 🗂️ Thread History | Auto-named conversations saved in sidebar |
| 🌙 Dark / Light Mode | Toggle in sidebar — full theme switch |

---

## 🚀 Quick Start

### 1. Clone / download
```bash
# Place app.py and requirements.txt in the same folder
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **On low-RAM machines** (< 8 GB): skip `torch` and `transformers`.  
> The app automatically falls back to a smart rule-based answerer — RAG retrieval still works perfectly.

### 3. Run
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🏗️ Architecture

```
User → Streamlit UI
         │
         ▼
    LangGraph Engine
         │
    ┌────┴────┐
    │  RAG    │  FAISS similarity_search(query, k=3)
    │  Tool   │◄──── HuggingFace all-MiniLM-L6-v2 Embeddings
    └────┬────┘
         │ top-3 chunks
         ▼
    TinyLlama-1.1B-Chat
         │
         ▼
    Response → Chat UI
```

---

## 📁 File Structure
```
project/
├── app.py              ← Complete application (single file)
├── requirements.txt    ← All dependencies
└── README.md           ← This file
```

---

## 🔧 Configuration

Inside `app.py` you can adjust:

| Variable | Default | Effect |
|---|---|---|
| `chunk_size` | 500 | Words per chunk |
| `overlap` | 50 | Overlap between chunks |
| `top_k` | 3 | Chunks retrieved per query |
| `MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | LLM model |
| `max_new_tokens` | 400 | Max response length |
| `temperature` | 0.3 | Generation creativity |

---

## 👥 Team
- R. Satya Prakash (23P71A6690)
- V. Kakshayani (23P71A66B8)
- T. Vinay Kumar (23P71A66A8)
- N. Raviteja (23P71A6665)

**Guide:** Mrs. G. Swetha, Assistant Professor, CSE (AI & ML), SVIT Hyderabad
