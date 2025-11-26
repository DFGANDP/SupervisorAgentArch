from typing import Any, Dict, List, Tuple

from langchain.tools import tool
from langchain_tavily import TavilySearch


def _serialize_docs(docs: Any) -> List[Dict[str, Any]]:
    if not isinstance(docs, list):
        raise ValueError("retrieve_context: expected a list of documents.")
    serialized: List[Dict[str, Any]] = []
    for doc in docs:
        content = getattr(doc, "page_content", None)
        metadata = getattr(doc, "metadata", None)
        if not isinstance(content, str):
            raise ValueError("retrieve_context: document content is invalid.")
        serialized.append({"content": content, "metadata": metadata})
    return serialized


def create_retrieve_context_tool(pdf_retriever):
    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Retrieve information from PDF embeddings to help answer a query."""
        retrieved_docs = pdf_retriever.invoke(query)
        docs = _serialize_docs(retrieved_docs)

        serialized = "\n\n".join(
            f"Source: {doc.get('metadata')}\nContent: {doc.get('content')}"
            for doc in docs
        )

        return serialized, docs

    return retrieve_context


def _serialize_web_results(result: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if not isinstance(result, dict):
        raise ValueError("web_search: result must be a dict.")
    items = result.get("results", [])
    if items is not None and not isinstance(items, list):
        raise ValueError("web_search: results field must be a list.")

    lines: List[str] = []
    for i, item in enumerate(items or [], start=1):
        if not isinstance(item, dict):
            raise ValueError("web_search: each result must be a dict.")
        title = item.get("title") or "No title"
        url = item.get("url") or "No url"
        snippet = item.get("content") or ""
        lines.append(f"[{i}] {title}\nURL: {url}\n{snippet}")

    answer = result.get("answer")
    header = f"Answer: {answer}\n\n" if isinstance(answer, str) and answer else ""
    serialized = header + "\n\n---\n\n".join(lines)
    return serialized, result


def create_websearch_tool(tavily_search_tool: TavilySearch):
    @tool(response_format="content_and_artifact")
    def web_search(query: str) -> Tuple[str, Dict[str, Any]]:
        """
        Wykonaj zapytanie web search do Tavily, zwraca tekst dla LLM oraz surowy wynik.
        """
        result: Dict[str, Any] = tavily_search_tool.invoke({"query": query})
        return _serialize_web_results(result)

    return web_search
