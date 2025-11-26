from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import AIMessage, HumanMessage
from phoenix.otel import register

from app.core.tracing import CliTraceHandler
from app.agents.sql_agent import SqlAgentConfig, create_sql_agent
from app.agents.steam_recommendation import (
    RECOMMENDATION_AGENT_PROMPT,
    SteamSeoClient,
    create_category_link_tool,
    create_category_tag_tool,
    create_recommendation_tool,
)
from app.agents.supervisor_agent import create_supervisor_agent
from app.core.config import PROJECT_ROOT, get_settings
from app.core.logging import get_logger
from app.global_tools import create_retrieve_context_tool, create_websearch_tool
from app.vectorstore.utils import (
    build_or_update_chroma_pdf,
    load_pdf_documents_from_dir,
)


load_dotenv(PROJECT_ROOT / ".env")


def get_models(settings):
    model = init_chat_model(
        model="deepseek-chat",
        api_key=settings.deepseek_key,
        base_url="https://api.deepseek.com",
        temperature=0,
    )
    embed_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=settings.openai_api_key,
    )
    return model, embed_model


def _select_final_ai(messages):
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = (msg.content or "").strip()
            has_call = bool(getattr(msg, "tool_calls", None))
            if content and not has_call:
                return msg
    return None


def main():
    logger = get_logger()
    settings = get_settings()
    db = SQLDatabase.from_uri(
        settings.database_url,
        sample_rows_in_table_info=2,
    )
    model, embed_model = get_models(settings)

    register(
        endpoint="http://localhost:6006/v1/traces",
        protocol="http/protobuf",
        auto_instrument=True,
        batch=True,
    )

    pdf_docs = load_pdf_documents_from_dir(PROJECT_ROOT / "reports")
    store = build_or_update_chroma_pdf(
        documents=pdf_docs,
        emb=embed_model,
        persist_directory=".chroma_pdf_market",
        collection_name="game_market_analysis",
        model="text-embedding-3-small",
        data_version="v1",
    )

    pdf_retriever = store.as_retriever(
        search_kwargs={
            "k": 3,
            "filter": {"type": "doc"},
        }
    )

    tavily_search_tool = TavilySearch(
        max_results=5,
        topic="general",
        include_answer=True,
        include_raw_content=False,
        include_images=False,
        include_image_descriptions=False,
        search_depth="basic",
    )

    retrieve_context_tool = create_retrieve_context_tool(pdf_retriever)
    websearch_tool = create_websearch_tool(tavily_search_tool)

    steamseo_client = SteamSeoClient(
        ref_model_url="http://localhost:8000/api/steamseo_ref_model",
        active_tags_url="http://localhost:8000/api/steamseo_active_tags",
        timeout=10.0,
        logger=logger,
    )

    resolve_category_link_tool = create_category_link_tool(db)
    resolve_tags_to_ids_tool = create_category_tag_tool(db)
    recommend_tags_tool = create_recommendation_tool(steamseo_client, logger)

    recommendation_agent = create_agent(
        model,
        tools=[
            resolve_category_link_tool,
            resolve_tags_to_ids_tool,
            recommend_tags_tool,
        ],
        system_prompt=RECOMMENDATION_AGENT_PROMPT,
    )

    sql_agent = create_sql_agent(
        model=model,
        db=db,
        embeddings=embed_model,
        config=SqlAgentConfig(),
    )

    supervisor_agent = create_supervisor_agent(
        model=model,
        sql_agent=sql_agent,
        recommendation_agent=recommendation_agent,
    )

    return {
        "retrieve_context_tool": retrieve_context_tool,
        "websearch_tool": websearch_tool,
        "recommendation_agent": recommendation_agent,
        "sql_agent": sql_agent,
        "supervisor_agent": supervisor_agent,
    }


if __name__ == "__main__":
    ctx = main()
    supervisor = ctx["supervisor_agent"]
    trace_handler = CliTraceHandler()

    history: list = []

    while True:
        user_input = input("Ty: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        print(f"[USER] {user_input}")
        print("[AGENT] Supervisor handling request...")
        history.append(HumanMessage(content=user_input))
        result = supervisor.invoke(
            {"messages": history},
            config={"callbacks": [trace_handler]},
        )
        messages = result.get("messages", []) if isinstance(result, dict) else []

        final_ai = _select_final_ai(messages)
        if final_ai is None:
            print("Agent: [no answer]")
            continue

        print("Agent:", final_ai.content)
        history.append(final_ai)
