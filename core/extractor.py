"""
Extract structured meeting intelligence as readable text.

This intentionally keeps the original three-function interface so main.py,
the Streamlit UI and the API do not need complicated changes.
"""

import os

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def get_llm():
    """Create a low-temperature model for relatively consistent extraction."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_api_key=api_key,
        temperature=0.1,
    )


def run_extraction(transcript: str, instructions: str) -> str:
    """Run one extraction prompt with explicit anti-hallucination rules."""
    if not transcript.strip():
        raise ValueError("Cannot extract information from an empty transcript.")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a careful meeting analyst. Use only the transcript. "
         "Never invent an owner, deadline, decision or question. "
         "If a field is not stated, write 'Not specified'. "
         "Keep output concise and remove duplicate items.\n\n"
         "{instructions}"),
        ("human", "Transcript:\n{text}"),
    ])
    chain = prompt | get_llm() | StrOutputParser()
    return chain.invoke({
        "instructions": instructions,
        "text": transcript,
    }).strip()


def extract_action_items(transcript: str) -> str:
    """Extract tasks, owners and deadlines."""
    return run_extraction(
        transcript,
        "Extract confirmed action items. For each include Task, Owner, "
        "Deadline and (if explicitly clear) Status. Distinguish an actual "
        "assignment from a suggestion. If none exist, say 'No action items found.'",
    )


def extract_key_decisions(transcript: str) -> str:
    """Extract decisions that were actually agreed or confirmed."""
    return run_extraction(
        transcript,
        "Extract key decisions that were agreed or confirmed. Do not treat "
        "ideas or suggestions as final decisions. If none exist, say "
        "'No key decisions found.'",
    )


def extract_questions(transcript: str) -> str:
    """Extract unresolved questions and follow-up topics."""
    return run_extraction(
        transcript,
        "Extract unresolved questions and topics requiring follow-up. "
        "Do not include questions that were clearly answered. If none exist, "
        "say 'No open questions found.'",
    )
