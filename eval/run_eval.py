"""Scores the bot on eval/questions.json. Run: python -m eval.run_eval"""
import json
import sys
import tempfile
from pathlib import Path

from app.bot import SupportBot
from app.config import ROOT, Settings, load_env
from app.documents import SUPPORTED, extract_chunks
from app.embeddings import make_embedder
from app.store import Store


def main():
    load_env()
    settings = Settings()
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp, make_embedder(settings))
        for path in sorted((ROOT / "sample_docs").iterdir()):
            if path.suffix in SUPPORTED:
                store.add_document("demo", path.name, extract_chunks(path.name, path.read_bytes()))
        bot = SupportBot(settings, store)
        groups = {"direct": [], "paraphrase": [], "should hand off": []}
        for i, case in enumerate(json.loads((Path(__file__).parent / "questions.json").read_text())):
            r = bot.ask("demo", f"eval-{i}", case["q"])
            if case["source"] is None:
                group, ok = "should hand off", r["escalated"]
            else:
                group = "paraphrase" if case.get("paraphrase") else "direct"
                ok = (case["source"] in [s["file"] for s in r["sources"]]
                      and case["contains"].lower() in r["answer"].lower())
            groups[group].append(ok)
            print(f"{'PASS' if ok else 'FAIL'}  {case['q']}\n      -> {r['answer']}")
        print(f"\nLLM: {settings.llm_provider}   Embedder: {settings.embedder}")
        for name, results in groups.items():
            print(f"{name:16} {sum(results)}/{len(results)}")
        store.close()


if __name__ == "__main__":
    sys.exit(main())
