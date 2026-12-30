"""Three interchangeable embedders. Each has .name, .dim, .semantic and .embed()."""
import hashlib

import httpx
import numpy as np

from .text import tokenize


class HashEmbedder:
    """Offline fallback. Matches shared words, not meaning."""
    name, dim, semantic = "hash", 512, False

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        out = []
        for text in texts:
            vec = np.zeros(self.dim)
            for token in tokenize(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1 if (h >> 64) & 1 else -1
            norm = np.linalg.norm(vec)
            out.append((vec / norm if norm else vec).tolist())
        return out


class FastEmbedder:
    """Free local model. Downloads once, then runs on CPU."""
    name, dim, semantic = "bge-small", 384, True

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed(self, texts, query=False):
        vectors = self.model.query_embed(texts) if query else self.model.embed(texts)
        return [v.tolist() for v in vectors]


class OpenAIEmbedder:
    name, dim, semantic = "openai-3-small", 1536, True

    def __init__(self, key: str):
        self.key = key

    def embed(self, texts, query=False):
        out = []
        for i in range(0, len(texts), 100):
            r = httpx.post("https://api.openai.com/v1/embeddings", timeout=60,
                           headers={"Authorization": f"Bearer {self.key}"},
                           json={"model": "text-embedding-3-small", "input": texts[i:i + 100]})
            r.raise_for_status()
            out += [d["embedding"] for d in r.json()["data"]]
        return out


def make_embedder(settings):
    if settings.embedder == "hash":
        return HashEmbedder()
    if settings.embedder == "openai":
        return OpenAIEmbedder(settings.openai_key)
    if settings.embedder == "fastembed":
        return FastEmbedder()
    raise ValueError(f"Unknown EMBEDDER: {settings.embedder}")
