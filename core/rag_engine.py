"""
Retrieval-Augmented Generation (RAG).

At indexing time:
    transcript -> chunks -> embeddings -> ChromaDB

At question time:
    question -> semantic retrieval -> context formatting -> prompt -> LLM

The public functions retain the interfaces used by main.py and app.py.
"""

import os
import uuid

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.vector_store import build_vector_store, load_vector_store, get_retriever


def get_llm():
    """Return the configured Groq model."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_api_key=api_key,
        temperature=0.2,
    )


def format_docs(documents) -> str:
    """Join retrieved document text and retain chunk labels for traceability."""
    return "\n\n".join(
        f"[Transcript chunk {doc.metadata.get('chunk_index', '?')}]\n{doc.page_content}"
        for doc in documents
    )


def _create_chain(retriever):
    """Build one shared LCEL chain for both new and loaded vector stores."""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an accurate video transcript assistant. Answer using only "
         "the transcript context below. Do not use outside knowledge or invent "
         "details. If the context does not contain the answer, say exactly: "
         "'I could not find this information in the meeting transcript.' "
         "Be concise. When possible, mention the transcript chunk label that "
         "supports the answer.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])

    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_llm()
        | StrOutputParser()
    )


def build_rag_chain(transcript: str, collection_name: str | None = None):
    """Create a unique per-video collection and return its Q&A chain."""
    if collection_name is None:
        collection_name = f"video_{uuid.uuid4().hex[:12]}"

    vector_store = build_vector_store(transcript, collection_name)
    retriever = get_retriever(vector_store, k=4)
    return _create_chain(retriever)


def load_rag_chain(collection_name: str = "meeting_transcript"):
    """Load a previously persisted collection and rebuild its Q&A chain."""
    vector_store = load_vector_store(collection_name)
    return _create_chain(get_retriever(vector_store, k=4))


def ask_question(rag_chain, question: str) -> str:
    """Run one question through the RAG chain."""
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    return rag_chain.invoke(question)
