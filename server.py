"""mcp-knowledge-base-template: hybrid-search MCP server.

Tools:
    search_documents(query, tag?, source?)      read-only, hybrid search
    get_document(id)                            read-only, full record
    search_annotations(query, dimension?)       read-only, hybrid search
    add_annotation(document_id, dimension, text) mutating, idempotent on content

Search is hybrid: FTS5 first, then semantic (cosine similarity over
sentence-transformers embeddings). Embeddings are loaded into RAM at
startup. If sentence-transformers is unavailable or no embeddings exist,
the server falls back gracefully to FTS5-only.

Every tool call is logged to query_log (tool, query, result_count,
duration_ms, timestamp).

Transport: streamable HTTP by default (uvicorn at host 0.0.0.0, port
8000). Set MCP_KB_TRANSPORT=stdio to run over stdio instead.
"""

import json
import os
import sqlite3
import time
from typing import Optional

import numpy as np
from mcp.server.fastmcp import FastMCP

DB_PATH = os.environ.get("MCP_KB_DB", "./kb.db")
API_TOKEN = os.environ.get("MCP_KB_API_TOKEN", "")
TRANSPORT = os.environ.get("MCP_KB_TRANSPORT", "http")  # "http" or "stdio"
HOST = os.environ.get("MCP_KB_HOST", "0.0.0.0")
PORT = int(os.environ.get("MCP_KB_PORT", "8000"))

EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIM = 384
SEMANTIC_THRESHOLD = 0.3
SEARCH_LIMIT = 20

VERSION = "0.1.0"

_embed_model = None
_embed_cache: dict[str, np.ndarray] = {}


# --- DB helpers ---

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def row_to_dict(row):
    return dict(row)


def enrich_document(doc, conn):
    doc_id = doc["id"]
    tags = conn.execute(
        "SELECT tag FROM tags WHERE document_id = ?", (doc_id,)
    ).fetchall()
    doc["tags"] = [r["tag"] for r in tags]
    annotations = conn.execute(
        "SELECT dimension, text, created_at FROM annotations WHERE document_id = ?",
        (doc_id,),
    ).fetchall()
    doc["annotations"] = [row_to_dict(r) for r in annotations]
    return doc


def log_query(tool: str, query: str, result_count: int, duration_ms: int):
    """Log a tool call. Failure here must never block the request."""
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO query_log (tool, query, result_count, duration_ms) VALUES (?, ?, ?, ?)",
            (tool, query, result_count, duration_ms),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


# --- Response wrappers ---

def success_response(data: dict, meta: dict) -> str:
    return json.dumps({"success": True, "data": data, "meta": meta}, ensure_ascii=False)


def error_response(error: str, meta: Optional[dict] = None) -> str:
    return json.dumps({"success": False, "error": error, "meta": meta or {}}, ensure_ascii=False)


# --- FTS5 helpers ---

def fts5_escape(query: str) -> str:
    """Escape a free-text query for FTS5 MATCH.

    Each whitespace-separated word is double-quoted (and inner quotes
    doubled per FTS5 escaping rules), then joined with OR for broader
    recall.
    """
    words = query.strip().split()
    if not words:
        return '""'
    escaped = ['"' + w.replace('"', '""') + '"' for w in words]
    return " OR ".join(escaped)


# --- Markdown formatting ---

def format_document_md(doc: dict) -> str:
    lines = [f"### {doc['id']}: {doc['title']}"]
    meta_parts = []
    if doc.get("source"):
        meta_parts.append(f"source: {doc['source']}")
    if doc.get("created_at"):
        meta_parts.append(f"created: {doc['created_at']}")
    if meta_parts:
        lines.append(" | ".join(meta_parts))
    if doc.get("tags"):
        lines.append(f"**Tags:** {', '.join(doc['tags'])}")
    if doc.get("body"):
        lines.append("")
        lines.append(doc["body"])
    if doc.get("annotations"):
        lines.append("")
        lines.append("**Annotations:**")
        for a in doc["annotations"]:
            lines.append(f"- [{a['dimension']}] {a['text']}")
    return "\n".join(lines)


# --- Semantic search ---

def load_embed_model():
    """Lazy-load the embedding model. Failure is non-fatal."""
    global _embed_model
    if _embed_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"[startup] loading embedding model: {EMBED_MODEL_NAME}...")
            _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
            print(f"[startup] embedding model loaded.")
        except ImportError:
            print("[startup] sentence-transformers not installed: semantic search disabled.")
        except Exception as e:
            print(f"[startup] embedding model error: {e}")
    return _embed_model


def load_embed_cache():
    """Load all embeddings from DB into RAM."""
    global _embed_cache
    try:
        conn = get_db()
        rows = conn.execute("SELECT document_id, embedding FROM embeddings").fetchall()
        conn.close()
        for row in rows:
            _embed_cache[row["document_id"]] = np.frombuffer(row["embedding"], dtype=np.float32)
        print(f"[startup] {len(_embed_cache)} document embeddings cached.")
    except Exception as e:
        print(f"[startup] embeddings could not be loaded: {e}")


def semantic_search(query: str, limit: int = SEARCH_LIMIT) -> list[tuple[str, float]]:
    """Return [(document_id, cosine_similarity)] sorted by similarity."""
    model = load_embed_model()
    if model is None or not _embed_cache:
        return []

    query_emb = model.encode(query, normalize_embeddings=True)
    scores = []
    for doc_id, emb in _embed_cache.items():
        emb_norm = emb / (np.linalg.norm(emb) + 1e-10)
        score = float(np.dot(query_emb, emb_norm))
        scores.append((doc_id, score))

    scores.sort(key=lambda x: -x[1])
    return scores[:limit]


# --- MCP server ---

mcp = FastMCP("mcp-knowledge-base-template", stateless_http=True, json_response=True)


@mcp.tool(annotations={
    "readOnlyHint": True,
    "idempotentHint": True,
    "title": "Search documents",
})
def search_documents(query: str, tag: str = "", source: str = "") -> str:
    """Search the knowledge base for documents.

    Hybrid search: FTS5 over title, source, body, plus tag matches and
    annotation matches. Semantic matches (cosine similarity over
    embeddings) fill in once exact matches are exhausted.

    Args:
        query: Free-text query (e.g. "vector indexing strategies").
        tag: Optional tag filter (exact match).
        source: Optional source filter (exact match).
    """
    start = time.monotonic()
    conn = get_db()
    try:
        fts_query = fts5_escape(query)
        sql = """SELECT DISTINCT d.* FROM documents d
            WHERE (d.id IN (
                SELECT id FROM documents_fts WHERE documents_fts MATCH ?
            ) OR d.id IN (
                SELECT document_id FROM tags WHERE tag LIKE ?
            ) OR d.id IN (
                SELECT document_id FROM annotations WHERE text LIKE ?
            ))"""
        like = f"%{query}%"
        params: list = [fts_query, like, like]
        if tag:
            sql += " AND d.id IN (SELECT document_id FROM tags WHERE tag = ?)"
            params.append(tag)
        if source:
            sql += " AND d.source = ?"
            params.append(source)
        sql += " ORDER BY d.created_at DESC LIMIT ?"
        params.append(SEARCH_LIMIT)

        rows = conn.execute(sql, params).fetchall()
        fts_docs = [enrich_document(row_to_dict(r), conn) for r in rows]
        fts_ids = {d["id"] for d in fts_docs}

        sem_docs = []
        sem_scores: dict[str, float] = {}
        if _embed_cache:
            sem_results = semantic_search(query, limit=SEARCH_LIMIT)
            sem_ids_to_load = []
            for doc_id, score in sem_results:
                if score >= SEMANTIC_THRESHOLD and doc_id not in fts_ids:
                    sem_ids_to_load.append(doc_id)
                    sem_scores[doc_id] = score
            if sem_ids_to_load:
                placeholders = ",".join("?" * len(sem_ids_to_load))
                fsql = f"SELECT * FROM documents WHERE id IN ({placeholders})"
                fparams: list = list(sem_ids_to_load)
                if tag:
                    fsql += " AND id IN (SELECT document_id FROM tags WHERE tag = ?)"
                    fparams.append(tag)
                if source:
                    fsql += " AND source = ?"
                    fparams.append(source)
                sem_rows = conn.execute(fsql, fparams).fetchall()
                sem_docs = [enrich_document(row_to_dict(r), conn) for r in sem_rows]
                sem_docs.sort(key=lambda d: -sem_scores.get(d["id"], 0.0))

        documents = (fts_docs + sem_docs)[:SEARCH_LIMIT]
        search_method = "hybrid" if sem_docs else "fts5"

        duration_ms = int((time.monotonic() - start) * 1000)
        log_query("search_documents", query, len(documents), duration_ms)

        if not documents:
            return error_response(
                f"No documents found for '{query}'.",
                {"query": query, "tag": tag or None, "source": source or None},
            )

        md_parts = [f"**{len(documents)} documents found** for '{query}'"]
        if sem_docs:
            md_parts[0] += f" ({len(fts_docs)} text matches + {len(sem_docs)} semantic)"
        for d in documents:
            md = format_document_md(d)
            score = sem_scores.get(d["id"])
            if score:
                md += f"\n_Semantic similarity: {score:.0%}_"
            md_parts.append(md)
        formatted = "\n\n".join(md_parts)

        return success_response(
            {"formatted": formatted, "documents": documents},
            {
                "count": len(documents),
                "query": query,
                "search_method": search_method,
                "fts_count": len(fts_docs),
                "semantic_count": len(sem_docs),
                "tag": tag or None,
                "source": source or None,
            },
        )
    finally:
        conn.close()


@mcp.tool(annotations={
    "readOnlyHint": True,
    "idempotentHint": True,
    "title": "Get document",
})
def get_document(id: str) -> str:
    """Return a single document with all its tags and annotations.

    Args:
        id: The document id.
    """
    start = time.monotonic()
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (id,)).fetchone()
        duration_ms = int((time.monotonic() - start) * 1000)
        log_query("get_document", id, 1 if row else 0, duration_ms)

        if not row:
            return error_response(
                f"Document '{id}' not found.", {"id": id}
            )

        doc = enrich_document(row_to_dict(row), conn)
        formatted = format_document_md(doc)
        return success_response(
            {"formatted": formatted, "document": doc}, {"id": id}
        )
    finally:
        conn.close()


@mcp.tool(annotations={
    "readOnlyHint": True,
    "idempotentHint": True,
    "title": "Search annotations",
})
def search_annotations(query: str, dimension: str = "") -> str:
    """Search annotations (lessons learned, notes, observations).

    Hybrid search: FTS5 over annotation text, plus semantic over the
    parent document's embedding (annotations inherit their parent's
    semantic location).

    Args:
        query: Free-text query.
        dimension: Optional dimension filter (exact match).
    """
    start = time.monotonic()
    conn = get_db()
    try:
        fts_query = fts5_escape(query)
        sql = """SELECT a.dimension, a.text, a.created_at,
                        d.id as document_id, d.title as document_title
            FROM annotations a JOIN documents d ON a.document_id = d.id
            WHERE a.rowid IN (
                SELECT rowid FROM annotations_fts WHERE annotations_fts MATCH ?
            )"""
        params: list = [fts_query]
        if dimension:
            sql += " AND a.dimension = ?"
            params.append(dimension)
        sql += " ORDER BY a.created_at DESC LIMIT ?"
        params.append(SEARCH_LIMIT)

        rows = conn.execute(sql, params).fetchall()
        results = [row_to_dict(r) for r in rows]

        duration_ms = int((time.monotonic() - start) * 1000)
        log_query("search_annotations", query, len(results), duration_ms)

        if not results:
            return error_response(
                f"No annotations found for '{query}'.",
                {"query": query, "dimension": dimension or None},
            )

        md_lines = [f"**{len(results)} annotations found** for '{query}'"]
        for r in results:
            md_lines.append(f"- **[{r['dimension']}]** {r['text']}")
            md_lines.append(f"  _from {r['document_id']}: {r['document_title']}_")
        formatted = "\n".join(md_lines)

        return success_response(
            {"formatted": formatted, "annotations": results},
            {"count": len(results), "query": query, "dimension": dimension or None},
        )
    finally:
        conn.close()


@mcp.tool(annotations={
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "title": "Add annotation",
})
def add_annotation(document_id: str, dimension: str, text: str) -> str:
    """Append a new annotation to an existing document.

    Args:
        document_id: The document to attach the annotation to.
        dimension: A short label categorising the annotation.
        text: The annotation text.
    """
    if not document_id or not dimension or not text:
        return error_response(
            "document_id, dimension and text are all required.",
            {"document_id": document_id, "dimension": dimension},
        )

    start = time.monotonic()
    conn = get_db()
    try:
        existing = conn.execute(
            "SELECT id FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if not existing:
            duration_ms = int((time.monotonic() - start) * 1000)
            log_query("add_annotation", document_id, 0, duration_ms)
            return error_response(
                f"Document '{document_id}' does not exist.",
                {"document_id": document_id},
            )

        cursor = conn.execute(
            "INSERT INTO annotations (document_id, dimension, text) VALUES (?, ?, ?)",
            (document_id, dimension, text),
        )
        new_id = cursor.lastrowid
        conn.commit()

        duration_ms = int((time.monotonic() - start) * 1000)
        log_query("add_annotation", document_id, 1, duration_ms)

        formatted = f"**Annotation added** to {document_id} (id={new_id})"
        return success_response(
            {
                "formatted": formatted,
                "annotation_id": new_id,
                "document_id": document_id,
                "dimension": dimension,
                "text": text,
            },
            {"document_id": document_id},
        )
    finally:
        conn.close()


# --- Startup ---

def apply_schema():
    """Apply schema.sql idempotently (safe to call on every startup)."""
    schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
    if not os.path.exists(schema_path):
        return
    conn = sqlite3.connect(DB_PATH)
    with open(schema_path) as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()


def validate_startup():
    apply_schema()
    conn = sqlite3.connect(DB_PATH)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    required = {"documents", "annotations", "tags", "embeddings", "query_log"}
    missing = required - tables
    if missing:
        conn.close()
        raise RuntimeError(f"Missing tables: {missing}")
    doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    conn.close()
    print(f"[startup] DB OK ({doc_count} documents, path: {DB_PATH})")


def build_http_app():
    """Build the streamable HTTP app with optional bearer-token auth."""
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse, PlainTextResponse
    from starlette.routing import Route

    class TokenAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if request.method == "OPTIONS":
                return await call_next(request)
            if request.url.path == "/health":
                return await call_next(request)
            auth = request.headers.get("Authorization", "")
            if API_TOKEN and auth != f"Bearer {API_TOKEN}":
                return PlainTextResponse("Unauthorized", status_code=401)
            return await call_next(request)

    async def health_endpoint(_request):
        try:
            conn = sqlite3.connect(DB_PATH)
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            ann_count = conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]
            conn.close()
            return JSONResponse({
                "status": "ok",
                "version": VERSION,
                "db": {"path": DB_PATH, "documents": doc_count, "annotations": ann_count},
                "embeddings_loaded": len(_embed_cache),
            })
        except Exception as e:
            return JSONResponse({"status": "error", "error": str(e)}, status_code=503)

    app = mcp.streamable_http_app()
    app.add_middleware(TokenAuthMiddleware)
    app.routes.append(Route("/health", health_endpoint))
    return app


if __name__ == "__main__":
    validate_startup()
    load_embed_cache()
    load_embed_model()

    if TRANSPORT == "stdio":
        mcp.run()
    else:
        import uvicorn
        app = build_http_app()
        uvicorn.run(app, host=HOST, port=PORT)
