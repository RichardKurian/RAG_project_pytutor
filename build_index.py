"""
Build the vector store from the PDFs in pdfs/ (optional: the app does this itself on first run).

Usage:
    python build_index.py

Run it again whenever you add, remove or change PDFs.
"""
import os
import sys

import rag


def get_key():
    key = os.environ.get("NVIDIA_API_KEY")
    if key:
        return key
    # fall back to .streamlit/secrets.toml
    path = os.path.join(rag.HERE, ".streamlit", "secrets.toml")
    if os.path.exists(path):
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f).get("NVIDIA_API_KEY")
    return None


if __name__ == "__main__":
    key = get_key()
    if not key:
        sys.exit("NVIDIA_API_KEY not found. Set it in .streamlit/secrets.toml or as an environment variable.")
    rag.build_vectorstore(rag.make_embeddings(key))
