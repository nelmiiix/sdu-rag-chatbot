"""
SDU RAG Chatbot — Flask API (powered by Groq — free)
Endpoints consumed by the frontend single-page app.
"""

import os
import json
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from rag_engine import VectorStore, RAGChatbot

# ── Bootstrap ────────────────────────────────────────────────────────────────

app   = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

STORE_CACHE   = "vector_store.json"
DOCS_FOLDER   = os.environ.get("DOCS_FOLDER", "documents")

store   = VectorStore()
chatbot = None

def init_store():
    global chatbot
    cache = Path(STORE_CACHE)
    if cache.exists():
        store.load(STORE_CACHE)
    else:
        docs = Path(DOCS_FOLDER)
        if docs.exists():
            store.add_documents(DOCS_FOLDER)
            # Also index scraped website content if present
            web_docs = docs / "sdu_website"
            if web_docs.exists():
                store.add_documents(str(web_docs))
            store.save(STORE_CACHE)
    chatbot = RAGChatbot(store)
    print(f"Chatbot ready — {len(store.chunks)} chunks indexed.")

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    global chatbot
    data     = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    history  = data.get("history", [])

    if not question:
        return jsonify({"error": "Empty question"}), 400

    if chatbot is None:
        return jsonify({"error": "Chatbot not initialised"}), 503

    try:
        answer, chunks = chatbot.ask(question, history)
        sources = list({c["source"] for c in chunks})
        return jsonify({
            "answer":  answer,
            "sources": sources,
            "chunks":  [{"text": c["text"][:200], "source": c["source"], "score": c["score"]}
                        for c in chunks],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload():
    """Upload a document and re-index."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    file = request.files["file"]
    dest = Path(DOCS_FOLDER) / file.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    file.save(dest)

    # Re-index
    store.chunks     = []
    store.embeddings = None
    store.add_documents(DOCS_FOLDER)
    store.save(STORE_CACHE)
    global chatbot
    chatbot = RAGChatbot(store)

    return jsonify({"message": f"Uploaded and indexed: {file.filename}",
                    "total_chunks": len(store.chunks)})


@app.route("/api/status")
def status():
    return jsonify({
        "chunks":    len(store.chunks),
        "documents": list({c["source"] for c in store.chunks}),
        "ready":     chatbot is not None,
    })


# ── Entry ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_store()
    app.run(debug=True, port=5000)
