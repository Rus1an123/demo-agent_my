# src/agent/serializer.py
from langchain_core.messages import AIMessage, ToolMessage, BaseMessage


def serialize_message(msg: BaseMessage) -> dict:
    base = {
        "id": msg.id,
        "type": msg.type,
        "content": msg.content,
    }

    if isinstance(msg, AIMessage):
        base["tool_calls"] = [
            {
                "id": tc["id"],
                "name": tc["name"],
                "args": tc["args"],
            }
            for tc in (msg.tool_calls or [])
        ]
        base["usage_metadata"] = msg.usage_metadata
        base["response_metadata"] = {
            "model_name": msg.response_metadata.get("model_name"),
            "finish_reason": msg.response_metadata.get("finish_reason"),
            "token_usage": msg.response_metadata.get("token_usage"),
        }

    if isinstance(msg, ToolMessage):
        base["tool_call_id"] = msg.tool_call_id
        base["name"] = msg.name

    return base


def serialize_agent_result(result: dict, user_message: str) -> dict:
    messages = result.get("messages", [])

    final_response = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            final_response = msg.content
            break

    total_tokens = 0
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.usage_metadata:
            total_tokens += msg.usage_metadata.get("total_tokens", 0)

    return {
        "status": "success",
        "response": final_response,
        "user_message": user_message,
        "trace": {
            "messages": [serialize_message(m) for m in messages],
            "total_tokens_used": total_tokens,
            "steps_count": sum(
                1 for m in messages
                if isinstance(m, AIMessage) and m.tool_calls
            ),
        }
    }