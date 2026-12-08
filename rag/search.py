"""SQLite FTS5 index with Russian stemming and document-scoped results."""

import re
import sqlite3
from threading import RLock

import snowballstemmer

from .documents import Document, Fragment

SEARCH_LIMIT = 5
WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = frozenset("""
а без бы был была было были в во вот все где для до его ее если есть же за и из или как
какая какие каким какой какую ко когда кого кто ли мне можно мы на надо не него нее
нет ни но ну о об он она они от по под при про с со свой свою сколько так там
то того тоже только тут у что чтобы эта эти это этот я мной меня
""".split())
SYNONYMS = (
    ("гостиница", "отель", "проживание", "ночлег"),
    ("лимит", "предел", "максимум", "потратить"),
    ("согласование", "согласовать", "одобрение", "разрешение"),
    ("возместить", "возмещение", "компенсировать", "компенсация", "оплатить", "оплата"),
    ("такси", "таксомотор"),
)


def terms(text):
    words = WORD.findall(text.casefold().replace("ё", "е"))
    stemmer = snowballstemmer.stemmer("russian")
    return stemmer.stemWords([word for word in words if word not in STOP_WORDS and len(word) > 1])


def query_expression(question):
    tokens = list(dict.fromkeys(terms(question)))[:32]
    original = set(tokens)
    for group in SYNONYMS:
        stems = terms(" ".join(group))
        if original.intersection(stems):
            tokens.extend(stems)
    return " OR ".join(f'"{token}"' for token in dict.fromkeys(tokens))


class SearchIndex:
    def __init__(self):
        self.lock = RLock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        with self.db as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, media_type TEXT NOT NULL,
                    content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fragments (
                    id TEXT NOT NULL UNIQUE, document_id TEXT NOT NULL REFERENCES documents(id),
                    filename TEXT NOT NULL, text TEXT NOT NULL, page INTEGER,
                    line_start INTEGER, line_end INTEGER, adjacent_before TEXT NOT NULL,
                    adjacent_after TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(tokens);
            """)



    def add(self, document: Document) -> bool:
        with self.lock, self.db as db:
            inserted = db.execute(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?)",
                (document.id, document.filename, document.media_type, document.content),
            )
            if inserted.rowcount == 0:
                return False
            for chunk in document.fragments:
                cursor = db.execute(
                    "INSERT INTO fragments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (chunk.id, chunk.document_id, chunk.filename, chunk.text,
                     chunk.page, chunk.line_start, chunk.line_end,
                     chunk.adjacent_before, chunk.adjacent_after),
                )
                db.execute(
                    "INSERT INTO passages_fts(rowid, tokens) VALUES (?, ?)",
                    (cursor.lastrowid, " ".join(terms(chunk.text))),
                )
        return True

    def search(self, question, document_ids, limit=SEARCH_LIMIT):
        expression = query_expression(question)
        if not document_ids or not expression:
            return ()
        placeholders = ", ".join("?" for _ in document_ids)
        with self.lock, self.db as db:
            rows = db.execute(
                f"""SELECT fragments.* FROM passages_fts
                    JOIN fragments ON fragments.rowid = passages_fts.rowid
                    WHERE passages_fts MATCH ? AND fragments.document_id IN ({placeholders})
                    ORDER BY bm25(passages_fts), fragments.rowid LIMIT ?""",
                (expression, *document_ids, limit),
            )
            return tuple(Fragment(**dict(row)) for row in rows)

    def content(self, key):
        with self.lock, self.db as db:
            row = db.execute("SELECT content FROM documents WHERE id = ?", (key,)).fetchone()
            return row["content"] if row else None
