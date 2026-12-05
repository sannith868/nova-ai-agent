"""Nova's RAG engine (Retrieval-Augmented Generation) in plain Python.

Indexing:  PDF -> text per page -> chunks (with overlap) -> embeddings -> vector store
Searching: question -> embedding -> cosine similarity with every chunk -> top-k passages

It is written by hand (no ChromaDB) so every step is easy to understand and explain.
For big data, replace VectorStore with ChromaDB / FAISS / pgvector: the rest of the app
does not change, because it only calls add_document(), search(), list_documents() and
delete_document().
"""
import io
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

CHUNK_WORDS = 200  # about 250-300 tokens per chunk
OVERLAP_WORDS = 40  # words shared by neighbouring chunks, so an idea is not cut in half
TOP_K = 4  # how many passages are sent to the LLM
MAX_CHUNKS_PER_DOC = 800  # safety limit for very large PDFs


# ---------------------------------------------------------------- small maths helpers
def normalize(vec):
    """Scale a vector to length 1. After this, cosine similarity is just a dot product."""
    length = math.sqrt(sum(x * x for x in vec))
    return [x / length for x in vec] if length else list(vec)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a, b):
    """1.0 = same direction (same meaning), 0 = unrelated."""
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot(a, b) / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- PDF -> text -> chunks
def extract_pages(pdf_bytes):
    """Return ([(page_number, text), ...], total_pages). Pages without text are skipped."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception:
        raise ValueError("This file could not be read as a PDF.")
    if reader.is_encrypted:
        try:
            ok = reader.decrypt("")
        except Exception:
            ok = 0
        if not ok:
            raise ValueError("This PDF is password protected.")

    try:
        total = len(reader.pages)
    except Exception:
        raise ValueError("This PDF could not be read (damaged page list).")

    pages = []
    for number in range(1, total + 1):
        try:  # one broken page must not stop the whole file
            text = reader.pages[number - 1].extract_text() or ""
        except Exception:
            text = ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append((number, text))
    return pages, total


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into pieces of `size` words; neighbours share `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


# ---------------------------------------------------------------- vector store
class VectorStore:
    """Keeps chunks + their vectors in memory and saves them to a JSON file."""

    def __init__(self, path, embed_fn):
        self.path = Path(path)
        self.embed_fn = embed_fn  # function: list[str] -> list[list[float]]
        self.lock = threading.Lock()
        self.docs = {}  # doc_id -> info
        self.chunks = []  # {doc_id, doc_name, page, text, vec}
        self._load()

    # ---- saving / loading
    def _load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.docs = data.get("docs", {})
            self.chunks = data.get("chunks", [])
        except Exception as e:  # a damaged file should not stop the app
            print(f"[rag] could not read {self.path}: {e}. Starting with an empty store.")
            self.docs, self.chunks = {}, []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"docs": self.docs, "chunks": self.chunks}), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---- documents
    def add_document(self, name, pdf_bytes):
        pages, total_pages = extract_pages(pdf_bytes)
        if not pages:
            raise ValueError("No readable text found. Scanned (image-only) PDFs are not supported.")

        pieces = [(number, chunk) for number, text in pages for chunk in chunk_text(text)]
        if len(pieces) > MAX_CHUNKS_PER_DOC:
            raise ValueError(
                f"This PDF is too large for this demo (limit {MAX_CHUNKS_PER_DOC} passages). Try a shorter PDF."
            )

        vectors = self.embed_fn([chunk for _, chunk in pieces])  # slow network step, done outside the lock
        if len(vectors) != len(pieces):
            raise RuntimeError("The embedding service returned the wrong number of vectors.")

        doc_id = uuid.uuid4().hex[:8]
        info = {
            "id": doc_id,
            "name": name,
            "pages": total_pages,
            "chunks": len(pieces),
            "added": int(time.time()),
        }
        with self.lock:
            for old in [d["id"] for d in self.docs.values() if d["name"] == name]:
                self._remove(old)  # uploading the same file again replaces it
            self.docs[doc_id] = info
            for (page, chunk), vec in zip(pieces, vectors):
                self.chunks.append(
                    {
                        "doc_id": doc_id,
                        "doc_name": name,
                        "page": page,
                        "text": chunk,
                        "vec": [round(x, 6) for x in normalize(vec)],
                    }
                )
            self._save()
        return dict(info)

    def _remove(self, doc_id):
        self.docs.pop(doc_id, None)
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]

    def delete_document(self, doc_id):
        with self.lock:
            existed = doc_id in self.docs
            self._remove(doc_id)
            self._save()
        return existed

    def list_documents(self):
        with self.lock:
            return sorted((dict(d) for d in self.docs.values()), key=lambda d: d["added"])

    # ---- searching
    def search(self, query, k=TOP_K):
        with self.lock:
            chunks = list(self.chunks)
        if not chunks:
            return []
        q = normalize(self.embed_fn([query])[0])
        usable = [c for c in chunks if len(c["vec"]) == len(q)]
        if not usable:
            raise ValueError("The embedding model was changed. Please delete and upload the PDFs again.")
        scored = sorted(((dot(q, c["vec"]), c) for c in usable), key=lambda t: t[0], reverse=True)
        return [
            {"doc_name": c["doc_name"], "page": c["page"], "text": c["text"], "score": score}
            for score, c in scored[:k]
        ]