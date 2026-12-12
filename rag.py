"""RAG: Document -> Chunking -> Embeddings -> Vector DB -> Retrieval (ChromaDB, in-memory per session)."""
import uuid
from functools import lru_cache
from io import BytesIO


def load_document(name, data):
    """Return [(page_label, text)] from PDF or TXT bytes."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        return [(f"page {i + 1}", p.extract_text() or "") for i, p in enumerate(reader.pages)]
    return [("text", data.decode("utf-8", errors="ignore"))]


def chunk_text(text, size=800, overlap=150):
    """Overlapping chunks that prefer to end on a sentence boundary."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


@lru_cache(maxsize=1)
def _client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


def new_collection():
    """One private collection per user session (default all-MiniLM-L6-v2 embeddings, cosine)."""
    return _client().create_collection(f"s{uuid.uuid4().hex}",
                                       metadata={"hnsw:space": "cosine"})


def add_document(collection, name, data, size=800, overlap=150):
    ids, docs, metas = [], [], []
    for page, text in load_document(name, data):
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{name}-{page}-{i}")
            docs.append(chunk)
            metas.append({"source": name, "page": page})
    if docs:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(docs)


def retrieve(collection, question, k=4):
    n = collection.count()
    if n == 0:
        return []
    res = collection.query(query_texts=[question], n_results=min(k, n))
    return [{"text": t, "source": m["source"], "page": m["page"], "score": round(1 - d, 3)}
            for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
