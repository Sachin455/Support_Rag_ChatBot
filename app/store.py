"""SQLite for text, chats and tickets. Qdrant (embedded) for vectors."""
import math
import sqlite3
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from .text import tokenize

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, company TEXT, source TEXT, location TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS chunks_company ON chunks(company);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, company TEXT, conversation TEXT, role TEXT, text TEXT, at REAL);
CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY, company TEXT, conversation TEXT, question TEXT, reason TEXT, at REAL);
"""


@dataclass
class Hit:
    id: str
    source: str
    location: str
    text: str
    cosine: float = 0.0
    coverage: float = 0.0  # share of the question's words found here, rare words count more


class Store:
    def __init__(self, data_dir: str, embedder):
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        self.embedder, self.lock = embedder, threading.RLock()
        self.db = sqlite3.connect(f"{data_dir}/bot.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.qdrant = QdrantClient(path=f"{data_dir}/qdrant", force_disable_check_same_thread=True)
        self.collection = f"chunks_{embedder.name}"  # vectors from different models never mix
        self._keyword_cache: dict[str, tuple] = {}
        if not self.qdrant.collection_exists(self.collection):
            self.qdrant.create_collection(self.collection, vectors_config=models.VectorParams(
                size=embedder.dim, distance=models.Distance.COSINE))
            self._index(self.db.execute("SELECT * FROM chunks").fetchall())  # re-embed after a model change

    def close(self):
        self.qdrant.close()
        self.db.close()

    @staticmethod
    def _company_filter(company, *extra):
        return models.Filter(must=[
            models.FieldCondition(key="company", match=models.MatchValue(value=company)), *extra])

    def _index(self, rows):
        if not rows:
            return
        vectors = self.embedder.embed([f"{r['location']}\n{r['text']}" for r in rows])
        self.qdrant.upsert(self.collection, [
            models.PointStruct(id=r["id"], vector=v, payload={"company": r["company"], "source": r["source"]})
            for r, v in zip(rows, vectors)])

    def add_document(self, company: str, source: str, chunks) -> int:
        """Add a document, replacing any earlier version with the same name."""
        rows = [dict(id=str(uuid.uuid4()), company=company, source=source, location=c.location, text=c.text)
                for c in chunks]
        with self.lock:
            self.qdrant.delete(self.collection, models.FilterSelector(filter=self._company_filter(
                company, models.FieldCondition(key="source", match=models.MatchValue(value=source)))))
            self._index(rows)
            with self.db:
                self.db.execute("DELETE FROM chunks WHERE company=? AND source=?", (company, source))
                self.db.executemany("INSERT INTO chunks VALUES(:id,:company,:source,:location,:text)", rows)
            self._keyword_cache.pop(company, None)
        return len(rows)

    def documents(self, company):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT source, COUNT(*) chunks FROM chunks WHERE company=? GROUP BY source", (company,))]

    def _keywords(self, company):
        if company not in self._keyword_cache:
            rows = self.db.execute("SELECT * FROM chunks WHERE company=?", (company,)).fetchall()
            counts = {r["id"]: Counter(tokenize(f"{r['location']} {r['text']}")) for r in rows}
            df = Counter(t for c in counts.values() for t in c)
            self._keyword_cache[company] = ({r["id"]: r for r in rows}, counts, df)
        return self._keyword_cache[company]

    def search(self, company: str, query: str, k: int = 4) -> list[Hit]:
        """Hybrid search: BM25 and vector rankings merged with reciprocal rank fusion."""
        with self.lock:
            rows, counts, df = self._keywords(company)
            if not rows:
                return []
            terms, n = set(tokenize(query)), len(rows)
            idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms}
            avg = sum(c.total() for c in counts.values()) / n or 1

            def bm25(c):
                norm = 1.5 * (0.25 + 0.75 * c.total() / avg)
                return sum(idf[t] * c[t] * 2.5 / (c[t] + norm) for t in terms if c[t])

            scores = {i: bm25(c) for i, c in counts.items()}
            by_keyword = sorted((i for i in scores if scores[i] > 0), key=lambda i: -scores[i])[:20]
            points = self.qdrant.query_points(
                self.collection, query=self.embedder.embed([query], query=True)[0],
                query_filter=self._company_filter(company), limit=20).points
            cosine = {str(p.id): p.score for p in points if str(p.id) in rows}

        fused = Counter()
        for ranking in (by_keyword, list(cosine)):
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (60 + rank)
        total = sum(idf.values()) or 1
        return [Hit(i, rows[i]["source"], rows[i]["location"], rows[i]["text"], cosine.get(i, 0.0),
                    sum(idf[t] for t in terms if counts[i][t]) / total)
                for i, _ in fused.most_common(k)]

    def add_message(self, company, conversation, role, text):
        with self.lock, self.db:
            self.db.execute("INSERT INTO messages(company,conversation,role,text,at) VALUES(?,?,?,?,?)",
                            (company, conversation, role, text, time.time()))

    def history(self, company, conversation, limit=6):
        with self.lock:
            rows = self.db.execute("SELECT role,text FROM messages WHERE company=? AND conversation=? "
                                   "ORDER BY id DESC LIMIT ?", (company, conversation, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def add_ticket(self, company, conversation, question, reason) -> int:
        with self.lock, self.db:
            return self.db.execute("INSERT INTO tickets(company,conversation,question,reason,at) VALUES(?,?,?,?,?)",
                                   (company, conversation, question, reason, time.time())).lastrowid

    def tickets(self, company):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM tickets WHERE company=? ORDER BY id DESC", (company,))]
