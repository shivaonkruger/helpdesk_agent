"""RAG over HR/IT policy documents.

Public API:
    download() -> None
        Build time: fetch the embedding model (settings.embed_model) into the HF cache.
    ingest_if_empty() -> int
        Startup: if the Chroma collection "policies" in settings.chroma_dir is empty, chunk every
        *.md in settings.policies_dir by heading (~800 chars, small overlap), embed, store with
        metadata {source: "<file>.md", section: "<heading text>"}. Return number of chunks added
        (0 if it already had data).
    search_policies(query: str, k: int = 4) -> list[dict]
        Return up to k dicts: {"text": str, "source": str, "section": str, "score": float}
        where score is cosine similarity in [0, 1] (higher = more relevant), sorted desc.

Notes:
    * Heavy libraries (sentence_transformers, chromadb) are imported lazily so `from app import rag`
      stays fast.
    * Embeddings are computed here (normalized), never by Chroma's default embedding function.
    * `section` is the heading path, e.g. "Expense Policy > Meals and Client Entertainment > Client Dinners".
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

from app.config import settings

COLLECTION_NAME = "policies"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_lock = threading.RLock()
_model = None
_model_name: str | None = None
_collection = None
_collection_dir: str | None = None

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


# --------------------------------------------------------------------------- lazy singletons
def _get_model():
    global _model, _model_name
    with _lock:
        if _model is None or _model_name != settings.embed_model:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(settings.embed_model, device="cpu")
            _model_name = settings.embed_model
        return _model


def _get_collection():
    """Return the Chroma collection; re-created if settings.chroma_dir changes (tests)."""
    global _collection, _collection_dir
    with _lock:
        if _collection is None or _collection_dir != settings.chroma_dir:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=settings.chroma_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            _collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,  # we always pass embeddings ourselves
            )
            _collection_dir = settings.chroma_dir
        return _collection


def _is_bge() -> bool:
    return "bge" in settings.embed_model.lower()


def _embed_documents(texts: list[str]) -> list[list[float]]:
    vecs = _get_model().encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return vecs.tolist()


def _embed_query(query: str) -> list[float]:
    text = (BGE_QUERY_PREFIX + query) if _is_bge() else query
    vec = _get_model().encode([text], normalize_embeddings=True, show_progress_bar=False)
    return vec[0].tolist()


# --------------------------------------------------------------------------- chunking
def _split_sections(markdown: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown into (heading_path, body) pairs. Returns (doc_title, sections)."""
    title: str | None = None
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buf: list[str] = []

    def path() -> str:
        names = [t for _, t in stack]
        return " > ".join(names) if names else (title or fallback_title)

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((path(), body))
        buf.clear()

    for line in markdown.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if title is None and level == 1:
                title = text
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
        else:
            buf.append(line)
    flush()

    title = title or fallback_title
    # Make sure every path starts with the document title (docs without a top-level "#").
    fixed = []
    for p, body in sections:
        if not p.startswith(title):
            p = f"{title} > {p}"
        fixed.append((p, body))
    return title, fixed


def _split_long(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~size-char pieces with ~overlap chars of overlap, on line/word boundaries."""
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # prefer to break at a paragraph, then a line, then a sentence, then a space
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        # start the overlap on a word boundary
        sp = text.find(" ", nxt, end)
        start = sp + 1 if sp != -1 else nxt
        if start <= (end - size):  # safety: always make progress
            start = end
    return pieces


def chunk_markdown(markdown: str, source: str) -> list[dict]:
    """Return [{id, text, source, section}] for one markdown document."""
    fallback = Path(source).stem.replace("_", " ").title()
    title, sections = _split_sections(markdown, fallback)
    chunks: list[dict] = []
    for section, body in sections:
        for piece in _split_long(body):
            chunks.append(
                {
                    "id": f"{source}::{len(chunks)}",
                    "text": f"{section}\n\n{piece}",
                    "source": source,
                    "section": section,
                }
            )
    return chunks


# --------------------------------------------------------------------------- public API
def download() -> None:
    """Build time: cache the embedding model weights under HF_HOME."""
    _get_model()


def _fingerprint(files: list[Path]) -> str:
    """Hash of policy contents + chunking/embedding settings; a change triggers re-ingest."""
    import hashlib

    h = hashlib.sha256(f"{settings.embed_model}|{CHUNK_SIZE}|{CHUNK_OVERLAP}".encode())
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def ingest_if_empty() -> int:
    """Ingest if the index is empty, or rebuild it if the policy files changed since last ingest."""
    with _lock:
        files = sorted(Path(settings.policies_dir).glob("*.md"))
        fp = _fingerprint(files)
        fp_file = Path(settings.chroma_dir) / "policies.fingerprint"
        col = _get_collection()
        if col.count() > 0:
            if fp_file.exists() and fp_file.read_text().strip() == fp:
                return 0
            ids = col.get(include=[])["ids"]  # stale index: drop everything and rebuild
            if ids:
                col.delete(ids=ids)
        chunks: list[dict] = []
        for md in files:
            chunks.extend(chunk_markdown(md.read_text(encoding="utf-8"), md.name))
        if not chunks:
            return 0
        embeddings = _embed_documents([c["text"] for c in chunks])
        col.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
        )
        fp_file.write_text(fp)
        return len(chunks)


def search_policies(query: str, k: int = 4) -> list[dict]:
    query = (query or "").strip()
    if not query or k <= 0:
        return []
    col = _get_collection()
    count = col.count()
    if count == 0:
        return []
    res = col.query(
        query_embeddings=[_embed_query(query)],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        score = max(0.0, min(1.0, 1.0 - float(dist)))
        hits.append(
            {
                "text": doc,
                "source": (meta or {}).get("source", ""),
                "section": (meta or {}).get("section", ""),
                "score": round(score, 4),
            }
        )
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits
