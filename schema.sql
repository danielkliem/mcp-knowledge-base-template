-- mcp-knowledge-base-template schema
-- SQLite with FTS5 + embeddings + query log

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT,
    body TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    dimension TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    UNIQUE(document_id, tag),
    FOREIGN KEY (document_id) REFERENCES documents(id)
);

-- Full-text search
CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    id UNINDEXED,
    title,
    source,
    body,
    content='documents',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts(id, title, source, body)
    VALUES (new.id, new.title, new.source, new.body);
END;

CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
    DELETE FROM documents_fts WHERE id = old.id;
    INSERT INTO documents_fts(id, title, source, body)
    VALUES (new.id, new.title, new.source, new.body);
END;

CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
    DELETE FROM documents_fts WHERE id = old.id;
END;

CREATE VIRTUAL TABLE IF NOT EXISTS annotations_fts USING fts5(
    document_id UNINDEXED,
    dimension,
    text,
    content='annotations',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS annotations_ai AFTER INSERT ON annotations BEGIN
    INSERT INTO annotations_fts(document_id, dimension, text)
    VALUES (new.document_id, new.dimension, new.text);
END;

CREATE TRIGGER IF NOT EXISTS annotations_au AFTER UPDATE ON annotations BEGIN
    DELETE FROM annotations_fts WHERE rowid = old.rowid;
    INSERT INTO annotations_fts(document_id, dimension, text)
    VALUES (new.document_id, new.dimension, new.text);
END;

CREATE INDEX IF NOT EXISTS idx_annotations_doc ON annotations(document_id);
CREATE INDEX IF NOT EXISTS idx_annotations_dim ON annotations(dimension);
CREATE INDEX IF NOT EXISTS idx_tags_doc ON tags(document_id);
CREATE INDEX IF NOT EXISTS idx_tags_tag ON tags(tag);

-- Embeddings (one per document, BLOB = float32 array)
CREATE TABLE IF NOT EXISTS embeddings (
    document_id TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    model TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (document_id) REFERENCES documents(id)
);

-- Query log: every tool call recorded for usage analytics
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    query TEXT,
    result_count INTEGER,
    duration_ms INTEGER,
    timestamp TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_qlog_tool ON query_log(tool);
CREATE INDEX IF NOT EXISTS idx_qlog_ts ON query_log(timestamp);
