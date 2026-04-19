import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "data" / "docs" / "fastapi_repo" / "docs" / "en" / "docs"
TICKETS_FILE = ROOT / "data" / "tickets" / "tickets.json"
VECTORSTORE_DIR = ROOT / "vectorstore"
EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-3-small")


def ingest_docs() -> None:
    print("Loading FastAPI docs...")
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} files")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    print("Embedding and storing docs...")
    (VECTORSTORE_DIR / "docs").mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=chunks,
        embedding=EMBEDDINGS,
        persist_directory=str(VECTORSTORE_DIR / "docs"),
        collection_name="fastapi_docs",
    )
    print(f"Done. {len(chunks)} doc chunks stored.")


def ingest_tickets() -> None:
    print("Loading support tickets...")
    tickets = json.loads(TICKETS_FILE.read_text())

    docs = [
        Document(
            page_content=f"Question: {t['question']}\nResolution: {t['resolution']}",
            metadata={"id": t["id"]},
        )
        for t in tickets
    ]
    print(f"Loaded {len(docs)} tickets")

    print("Embedding and storing tickets...")
    (VECTORSTORE_DIR / "tickets").mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=docs,
        embedding=EMBEDDINGS,
        persist_directory=str(VECTORSTORE_DIR / "tickets"),
        collection_name="support_tickets",
    )
    print(f"Done. {len(docs)} tickets stored.")


if __name__ == "__main__":
    ingest_docs()
    ingest_tickets()
