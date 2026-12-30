"""Settings, read from environment variables or a local .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def env(name: str, default: str = ""):
    return field(default_factory=lambda: os.getenv(name) or default)


@dataclass
class Settings:
    llm_provider: str = env("LLM_PROVIDER", "none")
    llm_model: str = env("LLM_MODEL")
    anthropic_key: str = env("ANTHROPIC_API_KEY")
    openai_key: str = env("OPENAI_API_KEY")
    embedder: str = env("EMBEDDER", "fastembed")
    admin_key: str = env("ADMIN_KEY")
    data_dir: str = env("DATA_DIR", str(ROOT / "data"))
    min_coverage: float = field(default_factory=lambda: float(os.getenv("MIN_COVERAGE") or 0.5))
    min_cosine: float = field(default_factory=lambda: float(os.getenv("MIN_COSINE") or 0.70))
