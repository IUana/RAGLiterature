from __future__ import annotations

import io
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from papersight.config import AppConfig
from papersight.prompts import SYSTEM_PROMPT, build_user_prompt


def _safe_excerpt(text: str, max_chars: int = 260) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_chars else f"{clean[: max_chars - 3]}..."


class PaperSightRAG:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.index_path.mkdir(parents=True, exist_ok=True)
        self.embeddings = OllamaEmbeddings(
            model=config.ollama_embed_model,
            base_url=config.ollama_base_url,
        )
        self.llm = ChatOllama(
            model=config.ollama_llm_model,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
        )
        self.splitter = self._build_splitter()
        self.vector_store: FAISS | None = None
        self.load_vector_store()

    def _build_splitter(self) -> RecursiveCharacterTextSplitter:
        try:
            return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
            )
        except Exception:  # noqa: BLE001
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size * 4,
                chunk_overlap=self.config.chunk_overlap * 4,
                separators=["\n\n", "\n", " ", ""],
            )

    def _index_exists(self) -> bool:
        return (self.config.index_path / "index.faiss").exists() and (
            self.config.index_path / "index.pkl"
        ).exists()

    def load_vector_store(self) -> None:
        if not self._index_exists():
            self.vector_store = None
            return
        self.vector_store = FAISS.load_local(
            folder_path=str(self.config.index_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def _clear_index(self) -> None:
        for file_name in ("index.faiss", "index.pkl"):
            target = self.config.index_path / file_name
            if target.exists():
                target.unlink()
        self.vector_store = None

    def _pdf_to_page_documents(self, filename: str, content: bytes) -> list[Document]:
        reader = PdfReader(io.BytesIO(content))
        page_documents: list[Document] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            page_documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "title": Path(filename).stem,
                        "page": page_idx,
                    },
                )
            )
        return page_documents

    def ingest_pdfs(self, uploaded_files: list[Any], rebuild: bool = False) -> dict:
        start = perf_counter()
        if rebuild:
            self._clear_index()

        page_docs: list[Document] = []
        failed_files: list[str] = []
        successful_files: list[str] = []

        for file in uploaded_files:
            try:
                raw = file.getvalue() if hasattr(file, "getvalue") else file.read()
                docs = self._pdf_to_page_documents(file.name, raw)
                if not docs:
                    failed_files.append(f"{file.name} (no extractable text)")
                    continue
                successful_files.append(file.name)
                page_docs.extend(docs)
            except Exception as exc:  # noqa: BLE001
                failed_files.append(f"{file.name} ({exc})")

        if not page_docs:
            return {
                "ok": False,
                "docs": 0,
                "chunks": 0,
                "elapsed_seconds": round(perf_counter() - start, 2),
                "indexed_files": [],
                "failed_files": failed_files or ["No valid PDF content."],
            }

        chunk_docs = self.splitter.split_documents(page_docs)
        for idx, chunk in enumerate(chunk_docs, start=1):
            chunk.metadata["chunk_id"] = idx

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunk_docs, self.embeddings)
        else:
            self.vector_store.add_documents(chunk_docs)

        self.vector_store.save_local(str(self.config.index_path))

        return {
            "ok": True,
            "docs": len(successful_files),
            "chunks": len(chunk_docs),
            "elapsed_seconds": round(perf_counter() - start, 2),
            "indexed_files": successful_files,
            "failed_files": failed_files,
        }

    def _format_history(self, chat_history: list[dict]) -> list[str]:
        last_turns = chat_history[-4:]
        history_blocks: list[str] = []
        for turn in last_turns:
            q = turn.get("user", "").strip()
            a = turn.get("assistant", "").strip()
            if q and a:
                history_blocks.append(f"Q: {q}\nA: {a}")
        return history_blocks

    def ask(self, question: str, chat_history: list[dict]) -> dict:
        if self.vector_store is None:
            return {
                "answer": "Vector index is empty. Please upload and index papers first.",
                "citations": [],
                "retrieved_chunks": [],
            }

        retrieved = self.vector_store.similarity_search_with_score(
            question,
            k=self.config.top_k,
        )
        docs = [doc for doc, _ in retrieved]
        if not docs:
            return {
                "answer": "I don't know based on the provided context.",
                "citations": [],
                "retrieved_chunks": [],
            }

        context_blocks = []
        for idx, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown_source")
            page = doc.metadata.get("page", "N/A")
            chunk_id = doc.metadata.get("chunk_id", "N/A")
            context_blocks.append(
                f"[{idx}] Source={source}, Page={page}, Chunk={chunk_id}\n{doc.page_content}"
            )

        user_prompt = build_user_prompt(
            question=question,
            context_blocks=context_blocks,
            chat_history_blocks=self._format_history(chat_history),
        )
        llm_response = self.llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", user_prompt),
            ]
        )
        answer_text = (
            llm_response.content
            if isinstance(llm_response.content, str)
            else str(llm_response.content)
        )

        citations = []
        seen = set()
        for doc in docs:
            source = doc.metadata.get("source", "unknown_source")
            page = doc.metadata.get("page", "N/A")
            key = (source, page)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                {
                    "source": source,
                    "title": doc.metadata.get("title", Path(source).stem),
                    "page": page,
                    "chunk_id": doc.metadata.get("chunk_id", "N/A"),
                    "snippet": _safe_excerpt(doc.page_content),
                }
            )

        retrieved_chunks = []
        for doc, score in retrieved:
            retrieved_chunks.append(
                {
                    "source": doc.metadata.get("source", "unknown_source"),
                    "page": doc.metadata.get("page", "N/A"),
                    "chunk_id": doc.metadata.get("chunk_id", "N/A"),
                    "score": float(score),
                    "content": _safe_excerpt(doc.page_content, max_chars=500),
                }
            )

        return {
            "answer": answer_text,
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
        }

