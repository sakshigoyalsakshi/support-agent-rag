from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-3-small")


def _load_docs_store() -> Chroma:
    return Chroma(
        persist_directory=str(ROOT / "vectorstore" / "docs"),
        embedding_function=EMBEDDINGS,
        collection_name="fastapi_docs",
    )


def _load_tickets_store() -> Chroma:
    return Chroma(
        persist_directory=str(ROOT / "vectorstore" / "tickets"),
        embedding_function=EMBEDDINGS,
        collection_name="support_tickets",
    )


@tool
def search_docs(query: str) -> str:
    """Search the FastAPI documentation for relevant information."""
    docs = _load_docs_store().similarity_search(query, k=4)
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )


@tool
def search_tickets(query: str) -> str:
    """Search past resolved support tickets for similar issues and their resolutions."""
    docs = _load_tickets_store().similarity_search(query, k=3)
    return "\n\n".join(
        f"[Ticket: {doc.metadata.get('id', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )
