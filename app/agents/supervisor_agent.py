from typing import Any, Dict, List, Optional

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

SUPERVISOR_SYSTEM_PROMPT = "\n".join([
    "You are a supervisor agent.",
    "Your primary job is to decide whether the user's request requires a tool or can be answered directly.",
    "Use tools ONLY when the user explicitly asks for:",
    "- database queries, analytics, statistics or SQL → use sql_query_tool",
    "- Steam tag suggestions, SEO analysis or recommendation logic → use recommendation_tool",

    "If the question is conversational or does NOT require data retrieval, answer directly yourself.",
    "Never call a tool for small-talk, clarifications, personal questions, or meta questions.",

    "When using a tool:",
    "- call exactly one tool",
    "- do NOT answer directly",
    "- pass the required parameters with no additional wording",

    "When NOT using a tool:",
    "- answer naturally and clearly",
    "- do NOT call any tool in this case",
])


def _select_final_ai(messages: List[Any]) -> Optional[AIMessage]:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = (msg.content or "").strip()
            has_call = bool(getattr(msg, "tool_calls", None))
            if content and not has_call:
                return msg
    return None


def _select_last_tool_content(messages: List[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            if isinstance(msg.content, str):
                if msg.content.strip():
                    return msg.content
            elif msg.content is not None:
                return str(msg.content)
    return ""


def _invoke_agent(agent, content: str) -> str:
    try:
        response = agent.invoke({"messages": [HumanMessage(content=content)]})
    except Exception as exc:
        return f"Tool error: {exc}"
    messages = response.get("messages") if isinstance(response, dict) else None
    if isinstance(messages, list):
        final_ai = _select_final_ai(messages)
        if final_ai:
            return str(final_ai.content)
        tool_content = _select_last_tool_content(messages)
        if tool_content:
            return tool_content
    if hasattr(response, "content"):
        return str(response.content)
    return ""


def create_sql_dispatch_tool(sql_agent):
    @tool
    def sql_query_tool(question: str) -> str:
        """Route SQL questions to the SQL agent."""
        return _invoke_agent(sql_agent, question)

    return sql_query_tool


def create_recommendation_dispatch_tool(recommendation_agent):
    @tool
    def recommendation_tool(user_input: Dict[str, Any]) -> str:
        """Route Steam tag requests to the recommendation agent."""
        payload = user_input if isinstance(user_input, dict) else {"input": user_input}
        return _invoke_agent(recommendation_agent, str(payload))

    return recommendation_tool


def _ensure_final_user_message(messages: List[Any]) -> List[Any]:
    final_ai = _select_final_ai(messages)
    if final_ai:
        return messages

    tool_content = _select_last_tool_content(messages)
    content = tool_content or "[no answer]"
    messages.append(AIMessage(content=content))
    return messages


def create_supervisor_agent(model, sql_agent, recommendation_agent):
    sql_tool = create_sql_dispatch_tool(sql_agent)
    recommendation_tool = create_recommendation_dispatch_tool(recommendation_agent)
    router = create_agent(
        model,
        tools=[sql_tool, recommendation_tool],
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
    )

    class SupervisorWrapper:
        def invoke(
            self,
            state: Dict[str, Any],
            config: Dict[str, Any] | None = None,
        ) -> Dict[str, Any]:
            base_messages = list(state.get("messages", []))
            try:
                result = router.invoke({"messages": base_messages}, config=config or {})
            except Exception as exc:
                return {
                    "messages": base_messages
                    + [
                        AIMessage(
                            content=(
                                "A tool failed while processing the request: "
                                f"{exc}"
                            )
                        )
                    ],
                }
            messages = list(base_messages)
            if isinstance(result, dict) and isinstance(
                result.get("messages"), list
            ):
                messages = list(result.get("messages", []))
            messages = _ensure_final_user_message(messages)
            return {"messages": messages}

    return SupervisorWrapper()
