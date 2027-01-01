"""
Title and summary generation.

The summary uses a simple Map-Reduce strategy:
1. Split a long transcript into overlapping text chunks.
2. Summarise each chunk (Map).
3. Combine the partial summaries into one coherent summary (Reduce).

This keeps the full transcript from being placed into one very large prompt.
"""

import os

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_llm():
    """Create the Groq chat model used by this module."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_api_key=api_key,
        temperature=0.2,
    )


def split_transcript(transcript: str) -> list[str]:
    """Split transcript into overlapping character chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    """Create a concise, structured meeting/video summary."""
    if not transcript.strip():
        raise ValueError("Cannot summarise an empty transcript.")

    llm = get_llm()
    map_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Summarise this transcript section. Preserve important facts, "
         "names, numbers, decisions, deadlines and unresolved issues. "
         "Do not invent information."),
        ("human", "{text}"),
    ])
    map_chain = map_prompt | llm | StrOutputParser()

    # Sequential calls are intentional for a simple, predictable baseline.
    partial_summaries = [
        map_chain.invoke({"text": chunk})
        for chunk in split_transcript(transcript)
    ]

    reduce_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Combine the partial summaries into one professional summary. "
         "Use clear headings and concise bullet points. Remove repetition. "
         "Do not add facts that are absent from the supplied summaries."),
        ("human", "{text}"),
    ])
    reduce_chain = reduce_prompt | llm | StrOutputParser()
    return reduce_chain.invoke({"text": "\n\n".join(partial_summaries)}).strip()


def generate_title(transcript: str) -> str:
    """Generate a short title using an initial transcript sample."""
    if not transcript.strip():
        return "Untitled video"

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Generate a professional title of no more than 8 words. "
         "Return only the title, with no quotation marks or explanation."),
        ("human", "{text}"),
    ])
    chain = prompt | get_llm() | StrOutputParser()
    return chain.invoke({"text": transcript[:4000]}).strip()
