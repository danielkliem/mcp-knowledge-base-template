"""Embedding generator for mcp-knowledge-base-template.

Computes embeddings for documents (and their annotations and tags) and
stores them in the embeddings table. Run after seeding or after adding
new documents.

Usage:
    python embed.py                  # (re-)embed all documents
    python embed.py --only-missing   # only documents without an embedding

Model: paraphrase-multilingual-MiniLM-L12-v2 (384-dim, multilingual,
local-only, no API cost).
"""

import os
import sqlite3
import sys
import time

import numpy as np

DB_PATH = os.environ.get("MCP_KB_DB", "./kb.db")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def build_document_text(row, conn):
    """Concatenate everything searchable about a document into one string."""
    parts = []
    if row["title"]:
        parts.append(row["title"])
    if row["source"]:
        parts.append(f"Source: {row['source']}")
    if row["body"]:
        parts.append(row["body"])

    tags = conn.execute(
        "SELECT tag FROM tags WHERE document_id = ?", (row["id"],)
    ).fetchall()
    if tags:
        parts.append("Tags: " + ", ".join(t["tag"] for t in tags))

    annotations = conn.execute(
        "SELECT dimension, text FROM annotations WHERE document_id = ?",
        (row["id"],),
    ).fetchall()
    for a in annotations:
        parts.append(f"[{a['dimension']}] {a['text']}")

    return " | ".join(parts)


def generate_embeddings(only_missing=False):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Error: sentence-transformers not installed.")
        print("  pip install sentence-transformers")
        sys.exit(1)

    print(f"Loading model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    conn = get_db()

    # Ensure the embeddings table exists (idempotent)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS embeddings (
            document_id TEXT PRIMARY KEY,
            embedding BLOB NOT NULL,
            model TEXT NOT NULL,
            updated_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (document_id) REFERENCES documents(id)
        )"""
    )
    conn.commit()

    if only_missing:
        rows = conn.execute(
            """SELECT d.* FROM documents d
            WHERE d.id NOT IN (SELECT document_id FROM embeddings)"""
        ).fetchall()
        print(f"{len(rows)} documents without an embedding.")
    else:
        rows = conn.execute("SELECT * FROM documents").fetchall()
        print(f"{len(rows)} documents found.")

    if not rows:
        print("Nothing to do.")
        conn.close()
        return

    texts = []
    ids = []
    for row in rows:
        texts.append(build_document_text(row, conn))
        ids.append(row["id"])

    print(f"Computing embeddings ({len(texts)} texts)...")
    start = time.monotonic()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    duration = time.monotonic() - start
    print(f"Done in {duration:.1f}s ({len(texts)/max(duration, 0.001):.0f} docs/s)")

    for doc_id, emb in zip(ids, embeddings):
        blob = np.array(emb, dtype=np.float32).tobytes()
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (document_id, embedding, model) VALUES (?, ?, ?)",
            (doc_id, blob, MODEL_NAME),
        )
    conn.commit()
    conn.close()

    print(f"{len(ids)} embeddings stored (model: {MODEL_NAME}, {embeddings.shape[1]}d)")


if __name__ == "__main__":
    only_missing = "--only-missing" in sys.argv
    generate_embeddings(only_missing=only_missing)
