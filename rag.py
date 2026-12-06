
"""
NOVA AI 2.0 - Advanced Hybrid RAG Engine

Features:
- PDF text extraction
- Overlapping text chunks
- Semantic vector search
- BM25 keyword search
- Reciprocal Rank Fusion (RRF)
- Persistent JSON vector storage
- Thread-safe document management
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
from collections import Counter

from pypdf import PdfReader
from rank_bm25 import BM25Okapi


# ==========================================
# CONFIGURATION
# ==========================================

CHUNK_WORDS = 200
CHUNK_OVERLAP = 40

TOP_K = 4
MAX_CHUNKS_PER_DOC = 800

RRF_K = 60

SEMANTIC_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35

CANDIDATE_COUNT = 20


# ==========================================
# VECTOR OPERATIONS
# ==========================================

def normalize(vector):

    magnitude = math.sqrt(
        sum(value * value for value in vector)
    )

    if magnitude == 0:
        return list(vector)

    return [
        value / magnitude
        for value in vector
    ]


def dot(a, b):

    return sum(
        x * y for x, y in zip(a, b)
    )


def cosine_similarity(a, b):

    if len(a) != len(b):
        raise ValueError(
            "Embedding dimensions do not match."
        )

    return dot(
        normalize(a),
        normalize(b)
    )


# ==========================================
# KEYWORD TOKENIZATION
# ==========================================

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# ==========================================
# PDF TEXT EXTRACTION
# ==========================================

def extract_pages(pdf_bytes):

    reader = PdfReader(
        io.BytesIO(pdf_bytes)
    )

    if reader.is_encrypted:

        try:

            result = reader.decrypt("")

            if not result:
                raise ValueError(
                    "Password-protected PDF."
                )

        except Exception as error:

            raise ValueError(
                "Unable to open encrypted PDF."
            ) from error

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            text = page.extract_text() or ""

        except Exception:

            continue

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        if text:

            pages.append(
                (page_number, text)
            )

    return pages


# ==========================================
# OVERLAPPING TEXT CHUNKING
# ==========================================

def chunk_text(
    text,
    size=CHUNK_WORDS,
    overlap=CHUNK_OVERLAP
):

    if size <= 0:

        raise ValueError(
            "Chunk size must be positive."
        )

    if overlap < 0 or overlap >= size:

        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    step = size - overlap

    for start in range(
        0,
        len(words),
        step
    ):

        end = start + size

        chunk = " ".join(
            words[start:end]
        )

        if chunk:

            chunks.append(chunk)

        if end >= len(words):

            break

    return chunks


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    semantic_ranking,
    keyword_ranking
):

    scores = {}

    for rank, index in enumerate(
        semantic_ranking,
        start=1
    ):

        scores[index] = (
            scores.get(index, 0.0)
            +
            SEMANTIC_WEIGHT / (RRF_K + rank)
        )

    for rank, index in enumerate(
        keyword_ranking,
        start=1
    ):

        scores[index] = (
            scores.get(index, 0.0)
            +
            KEYWORD_WEIGHT / (RRF_K + rank)
        )

    return scores


# ==========================================
# HYBRID VECTOR STORE
# ==========================================

class VectorStore:

    def __init__(self, path, embed_fn):

        self.path = Path(path)

        self.embed_fn = embed_fn

        self.lock = threading.RLock()

        self.docs = {}

        self.chunks = []

        self.bm25 = None

        self.tokenized_corpus = []

        self._load()

        self._rebuild_keyword_index()


    # ======================================
    # LOAD PERSISTENT STORAGE
    # ======================================

    def _load(self):

        if not self.path.exists():
            return

        try:

            data = json.loads(
                self.path.read_text(
                    encoding="utf-8"
                )
            )

            self.docs = data.get(
                "docs", {}
            )

            self.chunks = data.get(
                "chunks", []
            )

        except Exception as error:

            raise ValueError(
                "Unable to read vector store: "
                + str(error)
            ) from error


    # ======================================
    # SAVE PERSISTENT STORAGE
    # ======================================

    def _save(self):

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary = self.path.with_suffix(
            ".tmp"
        )

        data = {

            "docs": self.docs,

            "chunks": self.chunks

        }

        temporary.write_text(

            json.dumps(
                data,
                ensure_ascii=False
            ),

            encoding="utf-8"
        )

        os.replace(
            temporary,
            self.path
        )


    # ======================================
    # BUILD BM25 KEYWORD INDEX
    # ======================================

    def _rebuild_keyword_index(self):

        self.tokenized_corpus = [

            tokenize(chunk["text"])

            for chunk in self.chunks

        ]

        if (
            self.tokenized_corpus
            and any(self.tokenized_corpus)
        ):

            self.bm25 = BM25Okapi(
                self.tokenized_corpus
            )

        else:

            self.bm25 = None


    # ======================================
    # ADD PDF DOCUMENT
    # ======================================

    def add_document(self, name, pdf_bytes):

        pages = extract_pages(pdf_bytes)

        if not pages:

            raise ValueError(
                "No readable text found in PDF. "
                "Scanned PDFs may require OCR."
            )

        records = []

        for page_number, text in pages:

            for chunk in chunk_text(text):

                records.append({

                    "page": page_number,

                    "text": chunk

                })

                if len(records) >= MAX_CHUNKS_PER_DOC:

                    break

            if len(records) >= MAX_CHUNKS_PER_DOC:

                break

        if not records:

            raise ValueError(
                "Unable to create document chunks."
            )

        texts = [

            record["text"]

            for record in records

        ]

        # Generate embeddings outside the lock.

        vectors = self.embed_fn(texts)

        if len(vectors) != len(records):

            raise ValueError(
                "Embedding count does not match "
                "document chunk count."
            )

        doc_id = uuid.uuid4().hex[:8]

        info = {

            "id": doc_id,

            "name": name,

            "pages": len(pages),

            "chunks": len(records),

            "added": int(time.time())

        }

        new_chunks = []

        for record, vector in zip(
            records,
            vectors
        ):

            normalized = normalize(vector)

            new_chunks.append({

                "doc_id": doc_id,

                "doc_name": name,

                "page": record["page"],

                "text": record["text"],

                "vec": [

                    round(value, 6)

                    for value in normalized

                ]

            })

        with self.lock:

            old_docs = self.docs.copy()

            old_chunks = self.chunks.copy()

            try:

                existing_ids = [

                    existing_id

                    for existing_id, document
                    in self.docs.items()

                    if document["name"] == name

                ]

                for existing_id in existing_ids:

                    self._remove(existing_id)

                self.docs[doc_id] = info

                self.chunks.extend(new_chunks)

                self._rebuild_keyword_index()

                self._save()

            except Exception:

                self.docs = old_docs

                self.chunks = old_chunks

                self._rebuild_keyword_index()

                raise

        return dict(info)


    # ======================================
    # REMOVE DOCUMENT
    # ======================================

    def _remove(self, doc_id):

        self.docs.pop(
            doc_id,
            None
        )

        self.chunks = [

            chunk

            for chunk in self.chunks

            if chunk["doc_id"] != doc_id

        ]


    def delete_document(self, doc_id):

        with self.lock:

            if doc_id not in self.docs:

                return False

            old_docs = self.docs.copy()

            old_chunks = self.chunks.copy()

            try:

                self._remove(doc_id)

                self._rebuild_keyword_index()

                self._save()

            except Exception:

                self.docs = old_docs

                self.chunks = old_chunks

                self._rebuild_keyword_index()

                raise

            return True


    # ======================================
    # LIST DOCUMENTS
    # ======================================

    def list_documents(self):

        with self.lock:

            return sorted(

                [

                    dict(document)

                    for document
                    in self.docs.values()

                ],

                key=lambda document:
                    document.get("added", 0),

                reverse=True

            )


    # ======================================
    # ADVANCED HYBRID SEARCH
    # ======================================

    def search(self, query, k=TOP_K):

        query = query.strip()

        if not query or k <= 0:

            return []

        with self.lock:

            chunks = list(self.chunks)

            bm25 = self.bm25

            corpus = self.tokenized_corpus

        if not chunks:

            return []

        # ----------------------------------
        # STEP 1: GENERATE QUERY EMBEDDING
        # ----------------------------------

        vectors = self.embed_fn([query])

        if not vectors:

            raise ValueError(
                "Unable to embed query."
            )

        query_vector = normalize(
            vectors[0]
        )

        # ----------------------------------
        # STEP 2: SEMANTIC SEARCH
        # ----------------------------------

        semantic_scores = {}

        for index, chunk in enumerate(chunks):

            vector = chunk["vec"]

            if len(vector) != len(query_vector):

                continue

            semantic_scores[index] = dot(

                query_vector,

                vector

            )

        if not semantic_scores:

            raise ValueError(

                "Embedding dimensions changed. "
                "Please re-upload your PDFs."

            )

        candidate_limit = max(
            CANDIDATE_COUNT,
            k
        )

        semantic_ranking = sorted(

            semantic_scores,

            key=semantic_scores.get,

            reverse=True

        )[:candidate_limit]

        # ----------------------------------
        # STEP 3: BM25 KEYWORD SEARCH
        # ----------------------------------

        keyword_scores = {}

        keyword_ranking = []

        query_tokens = tokenize(query)

        if bm25 is not None and query_tokens:

            raw_scores = bm25.get_scores(
                query_tokens
            )

            query_terms = set(query_tokens)

            for index, score in enumerate(
                raw_scores
            ):

                if index not in semantic_scores:

                    continue

                # Only include chunks that
                # actually contain query terms.

                if not query_terms.intersection(
                    corpus[index]
                ):

                    continue

                keyword_scores[index] = float(
                    score
                )

            keyword_ranking = sorted(

                keyword_scores,

                key=keyword_scores.get,

                reverse=True

            )[:candidate_limit]

        # ----------------------------------
        # STEP 4: RECIPROCAL RANK FUSION
        # ----------------------------------

        hybrid_scores = reciprocal_rank_fusion(

            semantic_ranking,

            keyword_ranking

        )

        # ----------------------------------
        # STEP 5: RANK FINAL RESULTS
        # ----------------------------------

        ranked_indices = sorted(

            hybrid_scores,

            key=lambda index: (

                hybrid_scores[index],

                semantic_scores.get(index, 0)

            ),

            reverse=True

        )

        # ----------------------------------
        # STEP 6: RETURN TOP-K CHUNKS
        # ----------------------------------

        results = []

        for index in ranked_indices[:k]:

            chunk = chunks[index]

            results.append({

                "doc_name": chunk.get(
                    "doc_name",
                    chunk.get("name", "Document")
                ),

                "page": chunk["page"],

                "text": chunk["text"],

                # Preserve the existing backend
                # score field as cosine similarity.

                "score": round(
                    semantic_scores[index],
                    6
                ),

                "semantic_score": round(
                    semantic_scores[index],
                    6
                ),

                "keyword_score": round(
                    keyword_scores.get(index, 0),
                    6
                ),

                "hybrid_score": round(
                    hybrid_scores[index],
                    6
                ),

                "retrieval_method": "hybrid_rrf"

            })

        return results
