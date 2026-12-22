import os
import time
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

# 1. Page Configuration
st.set_page_config(
    page_title="Legal AI Assistant",
    page_icon="⚖️",
    layout="wide",
)

# 2. Load API Key (Local .env or Streamlit Cloud Secrets)
load_dotenv(override=True)
if "GOOGLE_API_KEY" not in os.environ:
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass

if os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GOOGLE_API_KEY"].strip()



def extract_text(content) -> str:
    """Safely extracts plain text from Gemini responses."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


@st.cache_resource
def load_rag_engine():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_db = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
    )
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    return vector_db, llm


vector_db, llm = load_rag_engine()


def index_uploaded_pdf(uploaded_file) -> int:
    """Chunks an uploaded PDF and indexes it into ChromaDB with rate-limit retry."""
    temp_path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        loader = PyPDFLoader(temp_path)
        documents = [doc for doc in loader.load() if doc.page_content.strip()]
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = splitter.split_documents(documents)

        if not splits:
            return 0

        batch_size = 10
        progress = st.progress(0.0, text="Indexing document chunks...")
        total = len(splits)

        for i in range(0, total, batch_size):
            batch = splits[i : i + batch_size]
            while True:
                try:
                    vector_db.add_documents(batch)
                    break
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        st.warning("Free-tier rate limit hit — retrying in 40 seconds...")
                        time.sleep(40)
                    else:
                        raise e
            progress.progress(min((i + batch_size) / total, 1.0))
            if i + batch_size < total:
                time.sleep(8)

        progress.empty()
        return total
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def ask_legal_bot(question: str):
    docs = vector_db.similarity_search(question, k=6)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""You are an expert Legal Assistant.
Use the 'Legal Context' provided below to accurately answer the user's question.
Keep answers clear, structured, and grounded strictly in the provided text.
If the answer is not contained within the context, clearly state:
'I could not find the answer to this in the provided documents.'

Legal Context:
{context_text}

User Question: {question}"""

    response = llm.invoke(prompt)
    answer = extract_text(response.content)

    # Extract unique file + page citations
    sources = []
    seen = set()
    for doc in docs:
        src = os.path.basename(doc.metadata.get("source", "Document"))
        page = doc.metadata.get("page", None)
        page_label = f"Page {int(page) + 1}" if page is not None else "Page N/A"
        key = (src, page_label)
        if key not in seen:
            seen.add(key)
            sources.append({"file": src, "page": page_label})

    return answer, sources


# 3. Sidebar
with st.sidebar:
    st.title("⚖️ Legal AI SaaS")
    st.caption("RAG Legal Assistant powered by Gemini 2.5 Flash & ChromaDB")

    try:
        chunk_count = vector_db._collection.count()
    except Exception:
        chunk_count = 0

    st.metric("Indexed Knowledge Chunks", chunk_count)
    st.divider()

    st.subheader("Upload New Legal PDF")
    st.caption("Tip: Best for 1–5 page PDFs on the free API tier.")
    uploaded_file = st.file_uploader("Select a PDF document", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Process & Add to Knowledge Base"):
            with st.spinner(f"Processing '{uploaded_file.name}'..."):
                try:
                    added = index_uploaded_pdf(uploaded_file)
                    st.success(f"Added {added} chunks from '{uploaded_file.name}'!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.divider()
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# 4. Main Chat Area
st.title("Legal Document AI Assistant")
st.caption("Ask questions across indexed legal documents with automatic source citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []

selected_sample = None
if not st.session_state.messages:
    st.markdown("**Try a quick question:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Digital signature rules in IT Act"):
            selected_sample = "What are the rules regarding digital signatures under the IT Act?"
    with col2:
        if st.button("Electronic records provisions"):
            selected_sample = "What does the document say about electronic records?"
    with col3:
        if st.button("Google Terms of Service overview"):
            selected_sample = "What are the key user responsibilities in Google Terms of Service?"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources Referenced"):
                for s in msg["sources"]:
                    st.markdown(f"- `{s['file']}` — {s['page']}")

user_prompt = st.chat_input("Ask a legal question from your indexed documents...")
active_prompt = selected_sample or user_prompt

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching legal knowledge base..."):
            try:
                answer, sources = ask_legal_bot(active_prompt)
                st.markdown(answer)
                if sources:
                    with st.expander("Sources Referenced"):
                        for s in sources:
                            st.markdown(f"- `{s['file']}` — {s['page']}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as e:
                st.error(f"Error generating response: {e}")
