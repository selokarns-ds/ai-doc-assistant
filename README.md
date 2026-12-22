# AI Document Q&A Assistant (RAG)

A live Retrieval-Augmented Generation (RAG) web application that allows users to query PDF documents in natural language and receive context-grounded answers with automatic source file and page-number citations.

**Live Demo:** [Open Deployed App](https://ai-doc-assistant-nyjxw96agmmg36v8xkkv4t.streamlit.app/)

---

## Key Features

- **Grounded Document Q&A:** Retrieves the top 6 most relevant text chunks from ChromaDB and generates structured responses strictly grounded in the source text using **Gemini 2.5 Flash**.
- **Automatic Source Citations:** Every response includes an expandable **Sources Referenced** section listing the exact PDF filename and page number.
- **Dynamic PDF Upload & Indexing:** Upload new PDF documents directly through the sidebar. Files are parsed, split into overlapping chunks, and indexed in batches with built-in retry handling for API rate limits (`429 RESOURCE_EXHAUSTED`).
- **Pre-Indexed Knowledge Base:** Ships with a persistent ChromaDB store (**417 pre-indexed chunks** from sample regulatory and terms-of-service documents) for instant out-of-the-box testing.
- **Lightweight Cloud Architecture:** Uses Google Generative AI embeddings and Streamlit Community Cloud Secrets for fast cold starts and secure API key management.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **LLM** | Google Gemini 2.5 Flash (`langchain-google-genai`) |
| **Embeddings** | Google Generative AI (`models/gemini-embedding-001`) |
| **Vector Database** | ChromaDB (`langchain-chroma`, persistent local store) |
| **Document Processing** | LangChain, `PyPDFLoader`, `RecursiveCharacterTextSplitter` |
| **Frontend & Hosting** | Streamlit, Streamlit Community Cloud |
| **REST API Module** | FastAPI, Uvicorn (`api.py`) |

---

## How It Works

1. **Ingestion & Chunking:** Uploaded PDFs are loaded via `PyPDFLoader` and split using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=100`).
2. **Vector Storage:** Chunks are converted into dense embeddings via `models/gemini-embedding-001` in batches of 10 (with automatic rate-limit backoff) and persisted in `./chroma_db`.
3. **Retrieval & Generation:** User queries run top-`k` (`k=6`) semantic similarity search against ChromaDB. Retrieved context is injected into a grounded system prompt for `gemini-2.5-flash`.
4. **Citation Extraction:** Document metadata (`source` and `page`) from the retrieved chunks is deduplicated and displayed beneath each response.

---

## Project Structure

```text
ai-doc-assistant/
├── app.py               # Main Streamlit RAG web application
├── api.py               # FastAPI backend module (/health, /upload, /chat)
├── chroma_db/           # Pre-indexed persistent ChromaDB vector store (417 chunks)
├── requirements.txt     # Lightweight deployment dependencies
└── .gitignore           # Excludes .env, virtual environments, and local backups
