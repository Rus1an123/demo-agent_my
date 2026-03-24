# Demo Agent

## Environment Variables

Create a `.env` file in the project root:

```env
# Jira MCP Server
JIRA_EMAIL=you@example.com
JIRA_TOKEN=your_jira_api_token
JIRA_URL=https://your-domain.atlassian.net
JIRA_PROJECT_KEY=DEV

# MCP Server paths
PYTHON_PATH=/path/to/your/mcp-venv/bin/python
JIRA_MCP_SERVER_PATH=/path/to/DemoMcp/server.py

# LLM
OPENAI_API_KEY=your_openai_api_key
```

## Setup & Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make dev   # with auto-reload
make run   # production
```
