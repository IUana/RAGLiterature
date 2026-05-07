from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_PATH = BASE_DIR / "data" / "faiss_index"


@dataclass
class AppConfig:
    ollama_base_url: str
    ollama_llm_model: str
    ollama_embed_model: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    temperature: float
    index_path: Path

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_dotenv()
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_llm_model=os.getenv("OLLAMA_LLM_MODEL", "gemma4:e4b"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            top_k=int(os.getenv("TOP_K", "5")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            temperature=float(os.getenv("TEMPERATURE", "0.1")),
            index_path=Path(os.getenv("INDEX_PATH", str(DEFAULT_INDEX_PATH))),
        )

