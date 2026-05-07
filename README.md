# RAGLiterature

RAGLiterature is a RAG-based academic paper reading assistant built with Streamlit, LangChain, FAISS, and Ollama.

## Features

- Multi-PDF mixed retrieval with local FAISS persistence
- Strict grounded answering: answers must come from retrieved paper context
- Citation-aware output: answer + source snippets (paper/page/chunk)
- Short chat memory (last 4 turns) for follow-up questions
- Ollama startup health check for server and required models

## Stack

- UI: Streamlit
- Orchestration: LangChain
- Vector DB: FAISS (local persistent index)
- LLM: `gemma4:e4b` via Ollama
- Embedding: `nomic-embed-text` via Ollama

## Quick Start

### 1) Create environment and install dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

### 2) Prepare environment variables

```powershell
Copy-Item .env.example .env
```

### 3) Start Ollama and pull required models

```powershell
ollama serve
ollama pull gemma4:e4b
ollama pull nomic-embed-text
```

### 4) Run app

```powershell
streamlit run app.py
```

## How to Use

1. Upload one or more PDF papers in the sidebar.
2. Click `Incremental Ingest` to add them into FAISS index, or `Rebuild + Ingest` to recreate index.
3. Ask questions in chat.
4. Review `Citations` and `Retrieved Chunks` for evidence traceability.

## Default Runtime Config

- `OLLAMA_LLM_MODEL=gemma4:e4b`
- `OLLAMA_EMBED_MODEL=nomic-embed-text`
- `TOP_K=5`
- `CHUNK_SIZE=1000`
- `CHUNK_OVERLAP=200`

## Notes on Python 3.13 + FAISS

If `faiss-cpu` fails to install on Python 3.13 in your environment, switch to Python 3.11 and reinstall dependencies while keeping the same project code and configuration.
