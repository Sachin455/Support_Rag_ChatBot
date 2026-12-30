"""Loads sample_docs into the demo company. Run once, while the server is stopped: python seed.py"""
from app.config import ROOT, Settings, load_env
from app.documents import SUPPORTED, extract_chunks
from app.embeddings import make_embedder
from app.store import Store

load_env()
settings = Settings()
store = Store(settings.data_dir, make_embedder(settings))
for path in sorted((ROOT / "sample_docs").iterdir()):
    if path.suffix in SUPPORTED:
        print(path.name, store.add_document("demo", path.name, extract_chunks(path.name, path.read_bytes())), "chunks")
store.close()
