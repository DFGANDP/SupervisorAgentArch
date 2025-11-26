from dataclasses import dataclass
from typing import Any, Dict, List

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.embeddings import Embeddings
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma

from app.vectorstore.query_steam_example import question_query as EXAMPLES

SQL_AGENT_PROMPT_TEMPLATE = "\n".join(
    [
        "You are an agent designed to interact with a SQL database.",
        "Always call fetch_sql_examples first to review similar NL-to-SQL pairs for the question.",
        "Generate a syntactically correct {dialect} query and keep results to at most {top_k} rows unless the user asks otherwise.",
        "Never perform any DML or schema-changing statements.",
        "When ready, call run_query_tool with the final query to return the result rows.",
    ]
)


@dataclass
class SqlAgentConfig:
    dialect: str = "PostgreSQL"
    top_k: int = 5
    example_k: int = 4

    def build_prompt(self) -> str:
        return SQL_AGENT_PROMPT_TEMPLATE.format(
            dialect=self.dialect,
            top_k=self.top_k,
        )


def build_sql_example_selector(
    embeddings: Embeddings,
    k: int = 4,
) -> SemanticSimilarityExampleSelector:
    return SemanticSimilarityExampleSelector.from_examples(
        examples=EXAMPLES,
        embeddings=embeddings,
        vectorstore_cls=Chroma,
        k=k,
        input_keys=["question"],
    )


def create_sql_example_tool(
    embeddings: Embeddings,
    k: int = 4,
):
    selector = build_sql_example_selector(embeddings, k)

    @tool
    def fetch_sql_examples(question: str) -> List[Dict[str, str]]:
        """Return up to k NL-to-SQL examples relevant to the question."""
        if not isinstance(question, str):
            raise ValueError("fetch_sql_examples: question must be a string.")
        examples = selector.select_examples({"question": question})
        if not isinstance(examples, list):
            raise ValueError("fetch_sql_examples: selector returned invalid data.")
        serialized: List[Dict[str, str]] = []
        for example in examples:
            if not isinstance(example, dict):
                raise ValueError("fetch_sql_examples: example must be a dict.")
            question_text = example.get("question")
            sql_text = example.get("sql")
            if isinstance(question_text, str) and isinstance(sql_text, str):
                serialized.append(
                    {"question": question_text, "sql": sql_text},
                )
        return serialized

    return fetch_sql_examples


def _validate_sql_result(result: Any) -> List[Any]:
    if result is None:
        return []
    if isinstance(result, list):
        return result
    if isinstance(result, tuple):
        return list(result)
    try:
        return list(result)
    except Exception as exc:
        raise ValueError("run_query_tool: result is not iterable.") from exc


def create_run_query_tool(db):
    @tool
    def run_query_tool(sql: str) -> List[Any]:
        """Execute a read-only SQL query."""
        statement = (sql or "").strip()
        lowered = statement.lower()
        blocked = (
            "insert",
            "update",
            "delete",
            "drop",
            "alter",
            "create",
            "truncate",
        )
        if any(keyword in lowered for keyword in blocked):
            raise ValueError("DML statements are not allowed.")
        result = db.run(statement)
        return _validate_sql_result(result)

    return run_query_tool


def create_sql_agent(
    model,
    db,
    embeddings,
    config: SqlAgentConfig | None = None,
):
    cfg = config or SqlAgentConfig()
    tools = [
        create_sql_example_tool(embeddings, cfg.example_k),
        create_run_query_tool(db),
    ]
    system_prompt = cfg.build_prompt()
    return create_agent(model, tools=tools, system_prompt=system_prompt)
