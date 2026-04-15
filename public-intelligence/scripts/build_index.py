"""
Build the FAISS vector index from knowledge base documents.

Run standalone:  python -m scripts.build_index
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.vector_store import build_index


if __name__ == "__main__":
    count = build_index()
    print(f"Built FAISS index with {count} chunks.")
