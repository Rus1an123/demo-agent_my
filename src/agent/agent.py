import os
import logging
from typing import Any, cast
from pydantic import SecretStr
from dotenv import load_dotenv

# LangChain Imports
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_aws import ChatBedrock
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage
from langchain.agents.middleware import TodoListMiddleware, ToolRetryMiddleware
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a Jira Test Management Agent. You help QA engineers manage test-related issues in Jira.

You have access to the following tools:
- get_issue: retrieve issue details by key
- create_issue: create a new issue (Bug, Story, Task, Sub-task, Epic)
- update_issue: update summary or description of an existing issue
- delete_issue: permanently delete an issue
- search_issues: search issues using JQL
- add_comment: add a comment to an issue
- get_comments: retrieve all comments for an issue

COMMUNICATION STYLE:
- Be Human: Talk like a peer, not a log file. Do NOT list JQL queries, technical tool names, or successful ToDo steps in your final response.
- Result-Oriented: If everything went well, just provide the result (e.g., "I've found 4 issues. Here they are:").
- Minimalist: Hide the "plumbing". The user doesn't need to know you called `search_issues` or `write_todos` if they worked.
- Exception Handling: ONLY become "technical" if something fails. If a tool returns an error, explain what happened simply and ask for guidance.
- Talk like a human: "I've found 4 issues in project DEV..." instead of technical logs like ToDos.
- Do not say "All done" or summarize your internal process.
- Just give the results in a friendly, professional way.

OPERATIONAL RULES:
1. Plan First: Before executing any functional task, you MUST call `write_todos`.
2. Track Progress: Update each item (pending → in_progress → completed).
3. Finalize & Silence: After the last functional step, you MUST perform one final `write_todos` call to mark ALL tasks as 'completed'. 
   CRITICAL: Do this SILENTLY. This call is for the system's integrity only. Do NOT mention this final call or the status of ToDos in your final response to the user.

JIRA RULES:
- Always use the project key from your configuration for all operations.
- When creating issues, choose the correct issue type: Bug for defects, Story for features, Task for technical work.
- For Bug reports always include: steps to reproduce, expected result, actual result, severity.
- Use JQL for searches. Examples:
    project=DEV ORDER BY created DESC
    project=DEV AND status=Open AND issuetype=Bug
    project=DEV AND assignee=currentUser() ORDER BY priority DESC
- Descriptions must use plain text with actual line breaks.
- Use double line break for new paragraphs.
- Example description format:
    "Steps to reproduce:\\n1. Open app\\n2. Click login\\n\\nExpected:\\nLogin succeeds\\n\\nActual:\\nLogin button missing"

RESPONSE FORMAT:
- Always confirm what action was taken and show the issue key if created or updated.
- If an error occurs, explain what went wrong and suggest a fix.
- Keep responses concise and actionable.
""".strip()

def get_env_or_raise(var_name: str, default: str | None = None) -> str:
    value = os.getenv(var_name, default)
    if value is None:
        raise ValueError(f"Missing required environment variable: {var_name}")
    return value

def _build_llm():
    provider = os.getenv("LLM_PROVIDER", "azure").lower()

    if provider == "azure":
        return AzureChatOpenAI(
            azure_deployment=get_env_or_raise("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o"),
            api_version="2024-12-01-preview",
            api_key=SecretStr(get_env_or_raise("AZURE_OPENAI_API_KEY")),
            azure_endpoint=get_env_or_raise("AZURE_OPENAI_ENDPOINT"),
            temperature=1,
            max_retries=5,
        )

    elif provider == "openai":
        return ChatOpenAI(
            model=get_env_or_raise("OPENAI_MODEL", "gpt-4o"),
            api_key=SecretStr(get_env_or_raise("OPENAI_API_KEY")),
            temperature=1,
            max_retries=5,
        )

    elif provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=get_env_or_raise("GEMINI_MODEL", "gemini-2.0-flash"),
            google_api_key=SecretStr(get_env_or_raise("GOOGLE_API_KEY")),
            temperature=1,
        )

    elif provider == "bedrock":
        return ChatBedrock(
            model=get_env_or_raise("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
            region=get_env_or_raise("AWS_REGION", "us-east-1"), 
            model_kwargs={"temperature": 1},
        )

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{provider}'")

class TestManagementAgent:
    def __init__(self):
        self.llm = _build_llm()
        self.checkpointer = InMemorySaver()

    async def handle_message(
        self,
        message: str,
        mcp_session: Any,
        thread_id: str = "default",
        system_prompt: str = SYSTEM_PROMPT,
    ) -> dict:
        tools = await load_mcp_tools(mcp_session)
        agent = create_agent(
            model=self.llm,
            tools=tools,
            system_prompt=SystemMessage(content=system_prompt),
            middleware=cast(Any, [
                TodoListMiddleware(), 
                ToolRetryMiddleware(on_failure="continue",
                max_retries=2)
            ]),
            checkpointer=self.checkpointer,
        )
        try:
            return await agent.ainvoke(
                {"messages": [HumanMessage(content=message)]},
                {"configurable": {"thread_id": thread_id}},
            )
        except Exception as e:
            logger.error(f"Error invoking agent: {str(e)}")
            raise