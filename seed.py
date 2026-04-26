"""Populate the knowledge base with synthetic example documents.

Useful for local testing and for understanding the entity model. Apply
schema.sql first (the script does this idempotently).

Usage:
    python seed.py [path/to/db]    # default: ./kb.db
"""

import os
import sqlite3
import sys

DEFAULT_DB = os.environ.get("MCP_KB_DB", "./kb.db")
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")

# Synthetic seed data. All content is original prose written for this
# template. No real client data, no scraped content.
DOCUMENTS = [
    {
        "id": "doc-001",
        "title": "Hybrid search with FTS5 and embeddings",
        "source": "design-note",
        "body": (
            "FTS5 gives fast, precise lexical recall over tokenised text. "
            "Sentence-transformer embeddings give recall over paraphrase "
            "and concept proximity. Combining the two: run FTS5 first for "
            "exact-token matches, then fill in with semantic results above "
            "a similarity threshold. Deduplicate by document id."
        ),
        "tags": ["architecture", "search", "fts5"],
        "annotations": [
            ("methodology", "Cosine similarity threshold 0.3 works for the multilingual MiniLM model."),
            ("caveats", "Semantic-only search misses queries that hinge on exact identifiers."),
        ],
    },
    {
        "id": "doc-002",
        "title": "Why a query log matters",
        "source": "design-note",
        "body": (
            "Recording every tool call (tool, query, result_count, "
            "duration_ms, timestamp) makes the server self-observable. "
            "It surfaces what the model actually asks, which queries "
            "produce empty results, and where latency clusters."
        ),
        "tags": ["architecture", "observability"],
        "annotations": [
            ("methodology", "Logging is best-effort: never block the request on a logging failure."),
            ("outcomes", "Three weeks of logs is usually enough to refine tool descriptions."),
        ],
    },
    {
        "id": "doc-003",
        "title": "Choosing an embedding model",
        "source": "design-note",
        "body": (
            "paraphrase-multilingual-MiniLM-L12-v2 is a 384-dimensional "
            "model that runs locally with no API cost. It handles English "
            "and most European languages out of the box. For corpora "
            "under ~50k documents, recall is competitive with hosted "
            "vector services."
        ),
        "tags": ["architecture", "embeddings"],
        "annotations": [
            ("references", "https://www.sbert.net/docs/pretrained_models.html"),
            ("caveats", "Larger models gain accuracy at the cost of latency. Benchmark on your corpus first."),
        ],
    },
    {
        "id": "doc-004",
        "title": "Token-in-URL auth via Caddy",
        "source": "deployment-note",
        "body": (
            "Putting the auth token in the URL path (instead of a header) "
            "lets MCP clients connect without bespoke header support. "
            "Caddy rewrites '/mcp/<token>' to '/mcp' and proxies to the "
            "upstream. Anything else returns 404, hiding even the "
            "existence of the endpoint."
        ),
        "tags": ["deployment", "security"],
        "annotations": [
            ("methodology", "Generate the token with `openssl rand -hex 32`. Treat it as a password."),
            ("caveats", "Tokens in URLs can leak via referrer headers. Acceptable for MCP clients, not for browser apps."),
        ],
    },
    {
        "id": "doc-005",
        "title": "FTS5 trigger pattern",
        "source": "design-note",
        "body": (
            "Keep the FTS5 index in sync with the source table by adding "
            "AFTER INSERT and AFTER UPDATE triggers. On UPDATE, delete "
            "the old FTS row first to avoid duplicates. On DELETE from "
            "the source table, also delete the FTS row."
        ),
        "tags": ["sqlite", "fts5", "patterns"],
        "annotations": [
            ("methodology", "Use 'content=<source-table>' on the virtual FTS5 table to avoid storing the body twice."),
            ("references", "https://www.sqlite.org/fts5.html"),
        ],
    },
    {
        "id": "doc-006",
        "title": "Lazy embedding model loading",
        "source": "design-note",
        "body": (
            "Loading the sentence-transformers model takes a few seconds "
            "and ~150 MB of RAM. Load it lazily on first use rather than "
            "at server startup, so the server can start even if the "
            "model is unavailable. If the import fails, fall back "
            "silently to FTS5-only search."
        ),
        "tags": ["architecture", "embeddings", "patterns"],
        "annotations": [
            ("methodology", "Cache the loaded model in a module-level variable for subsequent calls."),
            ("outcomes", "Cold start drops from ~5 seconds to under 1 when the model is lazy-loaded."),
        ],
    },
    {
        "id": "doc-007",
        "title": "Tool annotations as model hints",
        "source": "design-note",
        "body": (
            "MCP tools can carry annotations like readOnlyHint and "
            "idempotentHint. Models use these to decide caching and "
            "retry strategy. Be honest: a destructive tool marked "
            "readOnlyHint produces hard-to-debug bugs once cached."
        ),
        "tags": ["mcp", "patterns"],
        "annotations": [
            ("references", "https://modelcontextprotocol.io/docs/concepts/tools"),
        ],
    },
    {
        "id": "doc-008",
        "title": "Generic entity model",
        "source": "design-note",
        "body": (
            "documents (id, title, source, body) plus annotations (FK to "
            "documents, dimension, text) plus tags (FK to documents, "
            "tag). Three tables, one well-known shape, room for any "
            "domain. Specialise the schema in a fork; keep this "
            "template generic."
        ),
        "tags": ["architecture", "schema"],
        "annotations": [
            ("methodology", "Adding new descriptive fields belongs in a fork's schema migration, not in this template."),
        ],
    },
]


def apply_schema(conn):
    with open(SCHEMA_PATH) as f:
        conn.executescript(f.read())
    conn.commit()


def seed(db_path: str):
    is_new = not os.path.exists(db_path)
    conn = sqlite3.connect(db_path)
    apply_schema(conn)
    if not is_new:
        # Clear existing seeded rows so the script is idempotent for testing.
        for table in ("annotations", "tags", "documents", "embeddings", "query_log"):
            conn.execute(f"DELETE FROM {table}")
        # FTS tables get cleared via the trigger on documents/annotations DELETE.
        conn.execute("DELETE FROM documents_fts")
        conn.execute("DELETE FROM annotations_fts")
        conn.commit()

    for doc in DOCUMENTS:
        conn.execute(
            "INSERT INTO documents (id, title, source, body) VALUES (?, ?, ?, ?)",
            (doc["id"], doc["title"], doc["source"], doc["body"]),
        )
        for tag in doc.get("tags", []):
            conn.execute(
                "INSERT INTO tags (document_id, tag) VALUES (?, ?)",
                (doc["id"], tag),
            )
        for dimension, text in doc.get("annotations", []):
            conn.execute(
                "INSERT INTO annotations (document_id, dimension, text) VALUES (?, ?, ?)",
                (doc["id"], dimension, text),
            )

    conn.commit()
    counts = {
        "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        "annotations": conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0],
        "tags": conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0],
    }
    conn.close()

    print(f"Seeded {db_path}:")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print()
    print("Next: run `python embed.py` (requires sentence-transformers) to add embeddings.")
    print("Then: run `python server.py` to start the MCP server.")


if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB
    seed(db_path)
