"""
SDU RAG Chatbot - Core RAG Engine
Uses sentence-transformers for embeddings + cosine similarity for retrieval
Then passes retrieved context to Groq API (free) for generation.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from groq import Groq

# ── Optional heavy deps (graceful degradation) ──────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

try:
    import PyPDF2
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

# ────────────────────────────────────────────────────────────────────────────

CHUNK_SIZE   = 400   # characters per chunk
CHUNK_OVERLAP = 80   # overlap between chunks
TOP_K        = 4     # how many chunks to retrieve


# ── Text extraction ──────────────────────────────────────────────────────────

def extract_text_from_pdf(path: str) -> str:
    if not HAS_PDF:
        raise ImportError("PyPDF2 not installed. Run: pip install PyPDF2")
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)


def extract_text_from_docx(path: str) -> str:
    if not HAS_DOCX:
        raise ImportError("python-docx not installed. Run: pip install python-docx")
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text_from_txt(path: str) -> str:
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext in (".docx", ".doc"):
        return extract_text_from_docx(path)
    return extract_text_from_txt(path)


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str) -> List[Dict]:
    chunks = []
    start  = 0
    while start < len(text):
        end   = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "source": source})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ── Vector store (in-memory, numpy) ─────────────────────────────────────────

class VectorStore:
    def __init__(self):
        self.chunks     : List[Dict]      = []
        self.embeddings : np.ndarray | None = None
        self.model      : "SentenceTransformer | None" = None

    def _get_model(self):
        if self.model is None:
            if not HAS_ST:
                raise ImportError(
                    "sentence-transformers not installed.\n"
                    "Run: pip install sentence-transformers"
                )
            print("Loading embedding model (first run may take a moment)…")
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        return self.model

    def add_documents(self, folder: str) -> int:
        folder_path = Path(folder)
        if not folder_path.exists():
            raise FileNotFoundError(f"Documents folder not found: {folder}")

        files = list(folder_path.glob("**/*"))
        supported = {".pdf", ".docx", ".doc", ".txt", ".md"}
        loaded = 0

        for file in files:
            if file.suffix.lower() not in supported:
                continue
            try:
                text   = extract_text(str(file))
                chunks = chunk_text(text, file.name)
                self.chunks.extend(chunks)
                loaded += 1
                print(f"  ✓ Loaded: {file.name} ({len(chunks)} chunks)")
            except Exception as e:
                print(f"  ✗ Skipped {file.name}: {e}")

        if self.chunks:
            model = self._get_model()
            texts = [c["text"] for c in self.chunks]
            print(f"Encoding {len(texts)} chunks…")
            self.embeddings = model.encode(texts, show_progress_bar=True)
            print("Index ready.")

        return loaded

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        if not self.chunks or self.embeddings is None:
            return []

        model       = self._get_model()
        q_emb       = model.encode([query])
        # cosine similarity
        norms       = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        q_norm      = np.linalg.norm(q_emb)
        sim         = (self.embeddings @ q_emb.T) / (norms * q_norm + 1e-9)
        sim         = sim.flatten()
        top_indices = np.argsort(sim)[::-1][:top_k]

        results = []
        for i in top_indices:
            results.append({
                "text":   self.chunks[i]["text"],
                "source": self.chunks[i]["source"],
                "score":  float(sim[i]),
            })
        return results

    def save(self, path: str = "vector_store.json"):
        data = {
            "chunks":     self.chunks,
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"Vector store saved to {path}")

    def load(self, path: str = "vector_store.json"):
        with open(path) as f:
            data = json.load(f)
        self.chunks     = data["chunks"]
        self.embeddings = np.array(data["embeddings"]) if data["embeddings"] else None
        print(f"Vector store loaded ({len(self.chunks)} chunks)")


# ── RAG pipeline ─────────────────────────────────────────────────────────────

class RAGChatbot:
    SYSTEM_PROMPT = """You are a helpful assistant for Suleyman Demirel University (SDU).
Answer questions based ONLY on the provided context from university documents.
If the context doesn't contain enough information, say so honestly — do not make things up.
Be concise, friendly, and accurate. Cite which document you're referencing when relevant."""

    def __init__(self, store: VectorStore):
        self.store  = store
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))

    def ask(self, question: str, history: List[Dict] | None = None) -> Tuple[str, List[Dict]]:
        """
        Returns (answer, retrieved_chunks)
        history: list of {"role": "user"|"assistant", "content": str}
        """
        retrieved = self.store.search(question, top_k=TOP_K)

        context_str = "\n\n---\n\n".join(
            f"[{r['source']}]\n{r['text']}" for r in retrieved
        )

        user_message = f"""Context from SDU documents:
{context_str}

---

Question: {question}"""

        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        messages += list(history or [])
        messages.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model      = "llama-3.3-70b-versatile",   # free model on Groq
            max_tokens = 1024,
            messages   = messages,
        )

        answer = response.choices[0].message.content
        return answer, retrieved


# ── CLI demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    store = VectorStore()
    docs_folder = sys.argv[1] if len(sys.argv) > 1 else "documents"

    cache = "vector_store.json"
    if Path(cache).exists():
        store.load(cache)
    else:
        n = store.add_documents(docs_folder)
        if n:
            store.save(cache)

    bot     = RAGChatbot(store)
    history = []

    print("\n🎓 SDU RAG Chatbot — type 'quit' to exit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        answer, chunks = bot.ask(q, history)
        print(f"\nBot: {answer}")
        print(f"  [Retrieved {len(chunks)} chunks from: {set(c['source'] for c in chunks)}]\n")
        history.append({"role": "user",      "content": q})
        history.append({"role": "assistant", "content": answer})
