from typing import Any, Dict

from langchain_core.callbacks import BaseCallbackHandler


def _preview_sql(args: Dict[str, Any]) -> str:
    sql = args.get("sql")
    if not isinstance(sql, str):
        return ""
    first_line = sql.strip().splitlines()[0] if sql.strip() else ""
    return (first_line[:60] + "...") if len(first_line) > 60 else first_line


def _preview_args(args: Dict[str, Any]) -> str:
    if not isinstance(args, dict):
        return ""
    if "sql" in args:
        return _preview_sql(args)
    for key in ("query", "question", "category_links", "tag_list", "user_input"):
        val = args.get(key)
        if isinstance(val, str):
            return val[:60] + ("..." if len(val) > 60 else "")
    return ""


class CliTraceHandler(BaseCallbackHandler):
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        name = serialized.get("name") if isinstance(serialized, dict) else None
        args = kwargs.get("inputs") if isinstance(kwargs.get("inputs"), dict) else {}
        preview = _preview_args(args) or input_str
        print(f"[TOOL] {name or 'tool'} args: {preview}")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        messages = outputs.get("messages") if isinstance(outputs, dict) else None
        if not messages or not isinstance(messages, list):
            return
        for msg in reversed(messages):
            content = getattr(msg, "content", None)
            has_call = bool(getattr(msg, "tool_calls", None))
            if isinstance(content, str) and content.strip() and not has_call:
                print(f"[AGENT] Final: {content.strip()}")
                break
