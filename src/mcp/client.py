import os
import logging
from typing import Any
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langchain_core.tools import ToolException

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

def get_env_required(var_name: str, default: str | None = None) -> str:
    value = os.getenv(var_name, default)
    if value is None:
        raise ValueError(f"Missing required environment variable for MCP Client: {var_name}")
    return value

async def tool_error_interceptor(
    request: MCPToolCallRequest,
    handler,
):
    """Pass tool errors back to the agent as readable messages instead of crashing."""
    try:
        return await handler(request)
    except ToolException as e:
        logger.warning(f"Tool '{request.name}' returned error: {e}")
        return str(e)
    except Exception as e:
        logger.error(f"Tool '{request.name}' unexpected error: {e}")
        return f"Unexpected error in tool '{request.name}': {str(e)}"

# src/mcp/client.py
class JiraMCPClient:
    def __init__(self):
        connections: dict[str, Any] = {
            "jira": {
                "transport": "stdio",
                "command": get_env_required("PYTHON_PATH", "/Users/antonnagornyj/Desktop/DemoMcp/.venv/bin/python"),
                "args": [
                    "-u",
                    get_env_required("JIRA_MCP_SERVER_PATH", "/Users/antonnagornyj/Desktop/DemoMcp/server.py"),
                    "--email",       get_env_required("JIRA_EMAIL"),
                    "--token",       get_env_required("JIRA_TOKEN"),
                    "--url",         get_env_required("JIRA_URL"),
                    "--project-key", get_env_required("JIRA_PROJECT_KEY", "DEV"),
                ],
            }
        }
        self.client = MultiServerMCPClient(
            connections,
            tool_interceptors=[tool_error_interceptor],
        )

    def session(self):
        return self.client.session("jira")

    async def get_tools(self):
        async with self.client.session("jira") as session:
            tools_result = await session.list_tools()
            tools = tools_result.tools if hasattr(tools_result, "tools") else tools_result
            tools_count = len(tools) if isinstance(tools, list) else len(tools_result.tools)
            logger.info(f"Loaded {tools_count} Jira MCP tools")
            return tools