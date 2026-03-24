# src/server.py
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from src.agent.agent import TestManagementAgent
from src.agent.serializer import serialize_agent_result
from src.mcp.client import JiraMCPClient

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp_client = JiraMCPClient()
agent = TestManagementAgent()

app = FastAPI(title="Test Management Agent")


class MessageRequest(BaseModel):
    message: str
    thread_id: str = "default"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/test_management")
async def test_management(req: MessageRequest):
    logger.info(f"Processing message: {req.message}")

    try:
        async with mcp_client.session() as session:
            result = await agent.handle_message(
                message=req.message,
                mcp_session=session,
                thread_id=req.thread_id,
            )
        return serialize_agent_result(result, user_message=req.message)

    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "response": f"agent faced a technical issue: {str(e)}",
            "user_message": req.message
        }