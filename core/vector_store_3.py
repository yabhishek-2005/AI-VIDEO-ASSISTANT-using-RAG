"""
ChromaDB vector-store setup.

Transcript chunks are embedded with all-MiniLM-L6-v2 and persisted locally.
I am useing similarity retrieval with a configurable top-k.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"  # vector database directory
COLLECTION_NAME = "meeting_transcript"  # name of the collection
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # embedding model


def get_embeddings(): # function to get the embedding model
    """Create the sentence-transformer embedding function on CPU."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    transcript: str,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Split, embed and persist transcript chunks in a named collection."""
    if not transcript.strip():
        raise ValueError("Cannot build a vector store from an empty transcript.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(transcript)

    documents = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": index},
        )
        for index, chunk in enumerate(chunks)
    ]

    return Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
    )


def load_vector_store(collection_name: str = COLLECTION_NAME) -> Chroma:
    """Connect to an existing persisted collection."""
    if not Path(CHROMA_DIR).exists():
        raise FileNotFoundError(
            f"Vector database directory '{CHROMA_DIR}' does not exist."
        )
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def get_retriever(vector_store: Chroma, k: int = 4):
    """Return a similarity retriever; k controls how many chunks are returned."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
