from __future__ import annotations

import streamlit as st

from papersight.config import AppConfig
from papersight.health import check_ollama_health
from papersight.rag import PaperSightRAG
from langchain_ollama import ChatOllama


st.set_page_config(
    page_title="PaperSight",
    page_icon=":books:",
    layout="wide",
)


def _init_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = AppConfig.from_env()
    if "rag" not in st.session_state:
        st.session_state.rag = PaperSightRAG(st.session_state.config)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "qa_turns" not in st.session_state:
        st.session_state.qa_turns = []
    if "health" not in st.session_state:
        st.session_state.health = check_ollama_health(st.session_state.config)


def _render_health() -> None:
    health = st.session_state.health
    if health["ok"]:
        st.sidebar.success(health["message"])
    else:
        st.sidebar.error(health["message"])
    if health["installed_models"]:
        st.sidebar.caption(f"Installed models: {', '.join(health['installed_models'])}")


def _render_sidebar() -> None:
    cfg = st.session_state.config
    rag = st.session_state.rag

    st.sidebar.header("PaperSight Controls")
    st.sidebar.caption(
        "RAG pipeline: PDF -> Chunk -> Embedding -> FAISS -> Retrieval -> LLM"
    )
    _render_health()
    if st.sidebar.button("Refresh Ollama Health"):
        st.session_state.health = check_ollama_health(cfg)
        st.rerun()

    st.sidebar.subheader("Runtime Config")
    top_k = st.sidebar.slider("Top-K", min_value=1, max_value=10, value=cfg.top_k)
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=cfg.temperature,
        step=0.05,
    )
    if st.sidebar.button("Apply Runtime Params"):
        cfg.top_k = top_k
        cfg.temperature = temperature
        rag.config.top_k = top_k
        rag.config.temperature = temperature
        rag.llm = ChatOllama(
            model=cfg.ollama_llm_model,
            base_url=cfg.ollama_base_url,
            temperature=temperature,
        )
        st.sidebar.success("Runtime parameters updated.")

    st.sidebar.subheader("Indexing")
    uploads = st.sidebar.file_uploader(
        "Upload PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
    )
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Incremental Ingest", use_container_width=True):
        if not uploads:
            st.sidebar.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Indexing uploaded papers..."):
                result = rag.ingest_pdfs(uploads, rebuild=False)
            _show_ingest_result(result)
            st.session_state.rag = rag

    if col2.button("Rebuild + Ingest", use_container_width=True):
        if not uploads:
            st.sidebar.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Rebuilding index and indexing uploaded papers..."):
                result = rag.ingest_pdfs(uploads, rebuild=True)
            _show_ingest_result(result)
            st.session_state.rag = rag

    if st.sidebar.button("Clear Chat Session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.qa_turns = []
        st.sidebar.success("Chat session cleared.")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"LLM model: `{cfg.ollama_llm_model}`")
    st.sidebar.caption(f"Embedding model: `{cfg.ollama_embed_model}`")
    st.sidebar.caption(f"Index path: `{cfg.index_path}`")


def _show_ingest_result(result: dict) -> None:
    if result["ok"]:
        st.sidebar.success(
            f"Indexed docs={result['docs']}, chunks={result['chunks']} "
            f"in {result['elapsed_seconds']}s."
        )
    else:
        st.sidebar.error("Indexing failed. See details below.")
    if result["indexed_files"]:
        st.sidebar.write("Indexed files:")
        for item in result["indexed_files"]:
            st.sidebar.write(f"- {item}")
    if result["failed_files"]:
        st.sidebar.write("Failed files:")
        for item in result["failed_files"]:
            st.sidebar.write(f"- {item}")


def _render_chat() -> None:
    st.title("PaperSight: RAG Academic Paper Reader")
    st.caption(
        "Strict grounded QA over uploaded papers with citations. "
        "If evidence is missing, the assistant must say it does not know."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                citations = msg.get("citations", [])
                chunks = msg.get("retrieved_chunks", [])
                if citations:
                    with st.expander("Citations"):
                        for idx, cite in enumerate(citations, start=1):
                            st.markdown(
                                f"{idx}. **{cite['title']}** | page={cite['page']} "
                                f"| chunk={cite['chunk_id']}"
                            )
                            st.caption(cite["snippet"])
                if chunks:
                    with st.expander("Retrieved Chunks"):
                        for idx, chunk in enumerate(chunks, start=1):
                            st.markdown(
                                f"{idx}. {chunk['source']} | page={chunk['page']} | "
                                f"chunk={chunk['chunk_id']} | score={chunk['score']:.4f}"
                            )
                            st.caption(chunk["content"])

    query = st.chat_input("Ask a question about your uploaded papers...")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Reading retrieved context and drafting answer..."):
            result = st.session_state.rag.ask(query, st.session_state.qa_turns)
        st.markdown(result["answer"])
        if result["citations"]:
            with st.expander("Citations"):
                for idx, cite in enumerate(result["citations"], start=1):
                    st.markdown(
                        f"{idx}. **{cite['title']}** | page={cite['page']} | "
                        f"chunk={cite['chunk_id']}"
                    )
                    st.caption(cite["snippet"])
        if result["retrieved_chunks"]:
            with st.expander("Retrieved Chunks"):
                for idx, chunk in enumerate(result["retrieved_chunks"], start=1):
                    st.markdown(
                        f"{idx}. {chunk['source']} | page={chunk['page']} | "
                        f"chunk={chunk['chunk_id']} | score={chunk['score']:.4f}"
                    )
                    st.caption(chunk["content"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
            "retrieved_chunks": result["retrieved_chunks"],
        }
    )
    st.session_state.qa_turns.append({"user": query, "assistant": result["answer"]})
    st.session_state.qa_turns = st.session_state.qa_turns[-4:]


def main() -> None:
    _init_state()
    _render_sidebar()
    _render_chat()


if __name__ == "__main__":
    main()
