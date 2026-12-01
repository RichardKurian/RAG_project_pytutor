"""
RAG core: load documents, build/load the vector store, and answer questions.

How it works (Retrieval-Augmented Generation):
  1. Split your PDFs into small chunks of text.
  2. Turn each chunk into an embedding (a list of numbers that captures its meaning)
     and store them in a vector database (ChromaDB).
  3. When a question comes in, embed it too and find the most similar chunks.
  4. Send those chunks + the question to the LLM, so it answers from YOUR documents.

Want a tutor for a different subject? Change SYSTEM_PROMPT below and put
different PDFs in the pdfs/ folder. Nothing else needs to change.
"""
import os
import glob

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_chroma import Chroma

# ---------- settings you can change ----------

CHAT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"   # the LLM that writes answers
EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"           # the model that creates embeddings
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # characters shared between neighbouring chunks
TOP_K = 4               # how many chunks to retrieve per question

SYSTEM_PROMPT = """You are PyTutor, a friendly and patient Python programming
assistant for beginners. Explain Python concepts clearly using simple language
and short code examples. Encourage learners when they are confused and never
make them feel bad for asking basic questions. Correct any typos gracefully.
Only answer Python-related questions. If asked about anything else,
politely redirect to Python topics."""

# ---------- paths ----------

COLLECTION = "pytutor_kb"   # name of the table inside ChromaDB
HERE = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(HERE, "pdfs")
DB_DIR = os.path.join(HERE, "chroma_db")


# ---------- models ----------

def make_chat(api_key: str) -> ChatNVIDIA:
    # This model "thinks" before answering, and the thinking counts toward the limit.
    # With a small limit (e.g. 1024) it can run out before writing the answer.
    return ChatNVIDIA(
        model=CHAT_MODEL,
        nvidia_api_key=api_key,
        temperature=0.3,   # low = factual, consistent answers
        top_p=0.9,
        max_completion_tokens=4096,
    )


def make_embeddings(api_key: str) -> NVIDIAEmbeddings:
    # truncate="END" cuts over-long chunks instead of raising an error
    return NVIDIAEmbeddings(model=EMBED_MODEL, nvidia_api_key=api_key, truncate="END")


# ---------- knowledge base ----------

def load_pdf_pages(pdf_dir: str = PDF_DIR) -> list:
    """Read every PDF in pdf_dir into one Document per page (blank pages skipped)."""
    pages = []
    for path in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
        name = os.path.basename(path)
        for i, page in enumerate(PdfReader(path).pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Document(page_content=text, metadata={"source": name, "page": i + 1}))
    return pages


def build_vectorstore(embeddings, pdf_dir: str = PDF_DIR, db_dir: str = DB_DIR,
                      batch_size: int = 16, log=print) -> Chroma:
    """Chunk the PDFs, embed them in batches and save the store to db_dir."""
    pages = load_pdf_pages(pdf_dir)
    if not pages:
        raise FileNotFoundError(
            f"No PDFs with readable text found in {pdf_dir}. Add some PDFs there and try again."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
    log(f"{len(pages)} pages -> {len(chunks)} chunks")

    # Start clean: delete any old collection through Chroma itself.
    # (Deleting the folder while Chroma has it open breaks later writes.)
    store = Chroma(collection_name=COLLECTION, embedding_function=embeddings,
                   persist_directory=db_dir)
    try:
        store.delete_collection()
    except Exception:
        pass
    store = Chroma(collection_name=COLLECTION, embedding_function=embeddings,
                   persist_directory=db_dir)

    skipped = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        try:
            store.add_documents(batch)
        except Exception:
            # one chunk was rejected (e.g. by the API's safety filter): retry one at a time
            for doc in batch:
                try:
                    store.add_documents([doc])
                except Exception:
                    skipped.append(doc)
        if (i // batch_size) % 10 == 0:
            log(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    log(f"Done: {store._collection.count()} chunks stored, {len(skipped)} skipped.")
    return store


def load_vectorstore(embeddings, db_dir: str = DB_DIR, pdf_dir: str = PDF_DIR, log=print) -> Chroma:
    """Open the saved store. Build it from the PDFs if it's missing, empty or unreadable."""
    try:
        store = Chroma(collection_name=COLLECTION, embedding_function=embeddings,
                       persist_directory=db_dir)
        if store._collection.count() > 0:
            return store
        log("No saved vector store yet; building it from the PDFs...")
    except Exception as e:
        log(f"Couldn't open saved vector store ({e}); rebuilding from the PDFs...")
    return build_vectorstore(embeddings, pdf_dir=pdf_dir, db_dir=db_dir, log=log)


# ---------- answering ----------

def normalize_query(query: str) -> str:
    """Turn bare keywords like 'operator' into a full question (helps retrieval)."""
    q = query.strip()
    if len(q.split()) <= 2 and not q.endswith("?"):
        return f"Explain {q} in Python"
    return q


def augment_prompt(store: Chroma, query: str, k: int = TOP_K) -> tuple:
    """Retrieve relevant chunks and build an augmented prompt plus the source file names."""
    query = normalize_query(query)
    chunks = store.similarity_search(query, k=k)
    context = "\n\n".join(c.page_content for c in chunks)
    sources = sorted({os.path.basename(c.metadata.get("source", "Knowledge Base")) for c in chunks})

    augmented = f"""Using the context below, answer the query.
If the answer is not in the context, say "I don't have that information in my
knowledge base."

Context:
{context}

Query: {query}"""
    return augmented, sources


def answer(chat: ChatNVIDIA, store: Chroma, message: str, history: list) -> str:
    """history: list of {"role": "user"|"assistant", "content": str}, oldest first."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for turn in history[-10:]:  # last 5 exchanges is plenty of context
        text = turn["content"].split("\n\n📚")[0]  # drop the sources footer
        if turn["role"] == "user":
            messages.append(HumanMessage(content=text))
        else:
            messages.append(AIMessage(content=text))

    augmented, sources = augment_prompt(store, message)
    messages.append(HumanMessage(content=augmented))

    response = chat.invoke(messages)
    text = (response.content or "").strip()
    if not text:
        print("EMPTY RESPONSE:", response.response_metadata)
        return "⚠️ The model returned an empty answer. Try rephrasing your question."
    return text + f"\n\n📚 **Sources:** {', '.join(sources)}"
