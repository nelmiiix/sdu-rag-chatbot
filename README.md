# 🎓 SDU Knowledge Assistant — RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions about Suleyman Demirel University using real university documents as its knowledge base.

Built with **Python + Flask + Claude API** for the backend and a clean, modern HTML/CSS/JS frontend.

---

## 🧠 What is RAG?

RAG (Retrieval-Augmented Generation) is an AI technique that makes language models more accurate and trustworthy by:

1. **Storing** your documents as vector embeddings (numerical representations)
2. **Retrieving** the most relevant chunks when a question is asked
3. **Generating** an answer using only that retrieved context

This means the AI never "makes things up" — it only answers based on documents you provide.

```
User Question
     │
     ▼
[Embedding Model] ──► similarity search ──► Top-K chunks from docs
                                                    │
                                                    ▼
                                           [Claude API] ──► Answer + Sources
```

---

## ✨ Features

- 📄 Upload documents (PDF, DOCX, TXT, Markdown)
- 🔍 Semantic search across all uploaded content
- 💬 Multi-turn chat with memory
- 📌 Source citations shown for every answer
- 🎨 Clean dark-mode UI
- ⚡ Real-time indexing after upload

---

## 🗂 Project Structure

```
sdu-rag-chatbot/
├── backend/
│   ├── rag_engine.py     # Core RAG logic (chunking, embeddings, retrieval)
│   └── app.py            # Flask REST API
├── frontend/
│   └── index.html        # Single-page chat UI
├── documents/            # Put your SDU documents here
│   ├── sdu_general_info.md
│   └── sdu_academic_rules.md
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/sdu-rag-chatbot.git
cd sdu-rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB). This happens once automatically.

### 4. Set your Groq API key (FREE)

```bash
export GROQ_API_KEY=gsk_...      # Mac/Linux
set GROQ_API_KEY=gsk_...         # Windows
```

Get a **free** API key (no credit card needed) at [console.groq.com](https://console.groq.com)

### 5. Add your documents

Place any `.pdf`, `.docx`, `.txt`, or `.md` files into the `documents/` folder.  
Sample documents about SDU are already included.

### 6. Run the server

```bash
cd backend
python app.py
```

### 7. Open the app

Open your browser and go to: **http://localhost:5000**

---

## 💬 Usage

1. The app automatically indexes all documents in the `documents/` folder on startup.
2. Type any question in the chat box and press **Enter**.
3. The AI will answer using only the content from your documents.
4. Source files are shown below each answer.
5. Upload new documents using the sidebar — they are indexed instantly.

**Example questions:**
- *"What programs does SDU offer?"*
- *"How do I apply for a scholarship?"*
- *"What is the grading scale at SDU?"*
- *"What are the rules for dormitory residents?"*

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector Search | NumPy cosine similarity |
| LLM | **Groq API** — Llama 3 8B (free, no credit card) |
| Backend | Python + Flask |
| Frontend | HTML / CSS / Vanilla JS |
| PDF parsing | PyPDF2 |
| DOCX parsing | python-docx |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat` | Send a question, get an answer |
| `POST` | `/api/upload` | Upload and index a new document |
| `GET`  | `/api/status` | Check index status and document list |

### Example request

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What scholarships are available?", "history": []}'
```

---

## 🔧 Configuration

Edit these constants in `backend/rag_engine.py`:

```python
CHUNK_SIZE    = 400   # characters per chunk
CHUNK_OVERLAP = 80    # overlap between chunks
TOP_K         = 4     # number of chunks to retrieve
```

---

## 📌 Notes

- The vector store is cached in `vector_store.json` after the first indexing run.
- Delete `vector_store.json` to force re-indexing.
- All answers are grounded in the provided documents — the model will say "I don't know" if the answer isn't in the docs.

---

## 👤 Author

Built for the **AI & Prompt Engineering Final Project** — Suleyman Demirel University, 2025.
