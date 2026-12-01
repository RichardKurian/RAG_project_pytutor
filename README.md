# 🐍 PyTutor: a beginner-friendly RAG chatbot

A simple, readable **Retrieval-Augmented Generation (RAG)** project you can run in minutes.
Drop in your own PDFs and get a chatbot that answers from *your* documents and shows its sources.

**▶ Live demo:** [ADD YOUR STREAMLIT LINK HERE]

Built with Python, [LangChain](https://python.langchain.com), [ChromaDB](https://www.trychroma.com),
free [NVIDIA NIM](https://build.nvidia.com) models and [Streamlit](https://streamlit.io).

---

## What is RAG?

LLMs answer from what they learned during training, which can be outdated, generic or simply made up.
RAG fixes this by looking things up first:

```
 Your PDFs ──► split into chunks ──► embeddings ──► vector database (ChromaDB)
                                                          │
 Question ──► embedding ──► find most similar chunks ◄────┘
                                     │
                                     ▼
              LLM gets: question + those chunks ──► answer + sources
```

1. **Chunk:** split documents into small pieces (500 characters here).
2. **Embed:** turn each chunk into a list of numbers that captures its meaning.
3. **Retrieve:** embed the question and find the chunks with the closest meaning.
4. **Generate:** send the question *and* those chunks to the LLM, which answers from them.

---

## Project structure

| File | What it does |
|---|---|
| `rag_walkthrough.ipynb` | **Start here to learn.** Builds the RAG pipeline step by step, with explanations. Runs in Google Colab. |
| `rag.py` | The RAG logic: loading PDFs, chunking, embeddings, vector store, answering. |
| `app.py` | The Streamlit chat interface. |
| `build_index.py` | Optional: builds the vector store ahead of time. |
| `pdfs/` | Put your PDFs here. |

---

## Quick start (run it on your computer)

You'll need **Python 3.11+**.

**1. Get the code**
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
```

**2. Install the packages** (a virtual environment is recommended)
```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**3. Get a free NVIDIA API key**
Sign in at [build.nvidia.com](https://build.nvidia.com), open any model and click **Get API Key**.
Copy the example secrets file and paste your key into it:
```bash
# Windows:      copy .streamlit\secrets.toml.example .streamlit\secrets.toml
# Mac / Linux:  cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
`secrets.toml` is in `.gitignore`, so your key never gets pushed to GitHub.

**4. Add some PDFs** to the `pdfs/` folder.
No PDFs? Download the official Python docs as PDF from
[docs.python.org/3/download.html](https://docs.python.org/3/download.html) and use `tutorial.pdf`.

**5. Run it**
```bash
streamlit run app.py
```
The first run builds the vector store (a few minutes, depending on how many pages you have).
After that it loads from the saved `chroma_db/` folder in seconds.

> Changed your PDFs? Delete the `chroma_db/` folder (or run `python build_index.py`) to rebuild.

---

## Just want to learn? Use the notebook

Open `rag_walkthrough.ipynb` in [Google Colab](https://colab.research.google.com) (File → Upload notebook),
add your key under the 🔑 Secrets tab as `NVIDIA_API_KEY`, and run the cells top to bottom.
It shows chunking, embeddings, retrieval, and a side-by-side **RAG vs no-RAG** comparison.

---

## Deploy it for free (Streamlit Community Cloud)

1. Push your copy to GitHub. If you want your PDFs online, use a **private** repo
   and remove `pdfs/*.pdf` and `chroma_db/` from `.gitignore` so they get uploaded.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Pick your repo, set the main file to `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   NVIDIA_API_KEY = "nvapi-your-key-here"
   ```
5. Click **Deploy**.

---

## Make it your own

- **Different subject:** put other PDFs in `pdfs/` and edit `SYSTEM_PROMPT` at the top of `rag.py`.
  Also update the title and example questions at the top of `app.py`.
- **Tune retrieval:** try different `CHUNK_SIZE`, `CHUNK_OVERLAP` and `TOP_K` values in `rag.py`.
- **Different models:** change `CHAT_MODEL` / `EMBED_MODEL` in `rag.py` to any model on build.nvidia.com.
  If you change the embedding model, delete `chroma_db/` so it's rebuilt.

---

## Notes

- NVIDIA's free API tier is meant for prototyping and learning, and is rate-limited
  (around 40 requests per minute). Each question uses two requests: one to embed it, one to answer.
- Only add documents you have the right to use. PDFs and the vector store are git-ignored by default
  so you don't accidentally publish someone else's material.

## License

MIT. See [LICENSE](LICENSE).
