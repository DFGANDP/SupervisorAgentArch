
from pathlib import Path
from typing import List, Sequence
from typing import Dict, Optional, Set

import re
import unicodedata
from hashlib import sha256

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

import tiktoken
_ENC = tiktoken.get_encoding("cl100k_base")

# --- tokeny ---

def count_tokens(text: str) -> int:
    """Policz tokeny przy użyciu globalnego enkodera _ENC (np. tiktoken)."""
    return len(_ENC.encode(text))


# --- normalizacja + stabilne ID ---

def normalize_text_pdf(text: str) -> str:
    """Lekka normalizacja: NFKC + trim + kolaps spacji."""
    t = unicodedata.normalize("NFKC", text or "")
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t


def stable_id_pdf(
    file_name: str,
    page_start: int,
    page_end: int,
    text: str,
) -> str:
    """Stabilne ID chunku PDF: plik + zakres stron + treść po normalizacji."""
    head = normalize_text_pdf(text)[:512]
    raw = f"{file_name}|{page_start}|{page_end}|{head}".encode("utf-8")
    return sha256(raw).hexdigest()


# --- wczytywanie PDF-ów z katalogu ---

def load_pdf_documents_from_dir(
    directory: str | Path,
    chunk_size: int = 700,
    chunk_overlap: int = 90,
) -> List[Document]:
    """
    Wczytaj wszystkie PDF-y z katalogu i podziel je na chunki jako Documenty.

    Zwracane dokumenty mają:
      - page_content: tekst chunku
      - metadata:
          - source: pełna ścieżka do pliku
          - page: numer strony (0-based od PyPDFLoader)
          - file: nazwa pliku (np. report.pdf)
          - page_start / page_end: numery stron (tu == page)
    """
    dir_path = Path(directory)

    loader = DirectoryLoader(
        path=str(dir_path),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        recursive=True,
        show_progress=True,
    )
    # Tu dostajesz po jednym dokumencie na stronę, z metadata["source"], ["page"]
    page_docs: List[Document] = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", " ", ""],
    )

    chunk_docs = splitter.split_documents(page_docs)

    enriched_docs: List[Document] = []
    for doc in chunk_docs:
        md = dict(doc.metadata or {})
        source = md.get("source", "")
        file_name = Path(source).name if source else "unknown.pdf"
        page = int(md.get("page", 0))

        # Ustandaryzuj metadane, żeby downstream był prosty
        md.setdefault("file", file_name)
        md.setdefault("page_start", page)
        md.setdefault("page_end", page)

        enriched_docs.append(
            Document(page_content=doc.page_content, metadata=md)
        )

    return enriched_docs


def existing_ids(store: Chroma, ids: Sequence[str]) -> set[str]:
    """Zwraca te ID, które istnieją w kolekcji Chroma."""
    found = set()
    batch_size = 512

    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]
        res = store.get(ids=list(batch), include=[])
        if res and "ids" in res:
            found.update(res["ids"])

    return found


def build_or_update_chroma_pdf(
    documents: Sequence[Document],
    emb: OpenAIEmbeddings,
    persist_directory: str | Path = ".chroma_store",
    collection_name: str = "pdf_market_2025",
    model: str = "text-embedding-3-small",
    dimensions: Optional[int] = None,
    data_version: str = "v1",
    default_file: str = "unknown.pdf",
    default_type: str = "doc",
):
    """
    Zbuduj lub zaktualizuj kolekcję Chroma na podstawie Documentów z PDF.

    Zakłada, że w metadata masz:
      - file (opcjonalnie – jak nie ma, użyje default_file)
      - page_start, page_end (opcjonalnie – jak nie ma, ustawi 0)
      - source, page itd. (pochodzą z loadera, ale nie są wymagane)
    """
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        collection_name=collection_name,
        embedding_function=emb,
        persist_directory=str(persist_path),
    )

    prepared: List[Dict] = []

    for doc in documents:
        text = doc.page_content or ""
        md = dict(doc.metadata or {})

        file_name = str(md.get("file") or default_file)
        page_start = int(md.get("page_start") or md.get("page") or 0)
        page_end = int(md.get("page_end") or page_start)

        ex_id = stable_id_pdf(file_name, page_start, page_end, text)
        norm_text = normalize_text_pdf(text)

        prepared.append(
            {
                "id": ex_id,
                "text": norm_text,
                "metadata": {
                    **md,
                    "id": ex_id,
                    "file": file_name,
                    "page_start": page_start,
                    "page_end": page_end,
                    "type": md.get("type", default_type),
                    "embed_model": model,
                    "dims": dimensions,
                    "data_version": data_version,
                },
            }
        )

    ids = [p["id"] for p in prepared]
    have = existing_ids(store, ids)
    need = [p for p in prepared if p["id"] not in have]

    if need:
        store.add_texts(
            texts=[p["text"] for p in need],
            metadatas=[p["metadata"] for p in need],
            ids=[p["id"] for p in need],
        )
        # w nowych wersjach Chroma nie trzeba ręcznie persistować

    return store
