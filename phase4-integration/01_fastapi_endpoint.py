"""
Phase 4 - File 01: FastAPI Endpoint
======================================
CONCEPT:  Wrap a LangGraph agent behind a REST API so clients can
          interact with it over HTTP.

WHAT YOU'LL LEARN:
  - Setting up FastAPI with a LangGraph chatbot
  - POST /chat endpoint for sending messages
  - GET /history/{thread_id} for retrieving conversation history
  - Thread-based session management
  - Request/response models with Pydantic

BUILDS ON: Phase 1 (chatbot), Phase 3 (checkpointing)

RUN: uvicorn phase4-integration.01_fastapi_endpoint:app --reload --port 8000

TEST:
  # Send a message
  curl -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "What is LangGraph?", "thread_id": "user-1"}'

  # Get conversation history
  curl http://localhost:8000/history/user-1

  # Continue the conversation
  curl -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "Tell me more about it.", "thread_id": "user-1"}'
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm


# =============================================================================
# Step 1: Build the LangGraph Chatbot (reusable from earlier phases)
# =============================================================================
llm = get_llm()

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful assistant. Be concise but thorough."
)


def chatbot(state: MessagesState) -> dict:
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Using MemorySaver for this demo. In production, use SqliteSaver or
# PostgresSaver so conversations persist across server restarts.
#
# PRODUCTION UPGRADE:
#   from langgraph.checkpoint.sqlite import SqliteSaver
#   checkpointer = SqliteSaver.from_conn_string("conversations.sqlite")
checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)


# =============================================================================
# Step 2: Define Request/Response Models
# =============================================================================
# Pydantic models define the shape of API requests and responses.
# FastAPI uses these for:
#   1. Request validation (auto-reject malformed requests)
#   2. Response serialization (auto-convert to JSON)
#   3. API documentation (auto-generate OpenAPI/Swagger docs)

class ChatRequest(BaseModel):
    message: str = Field(..., description="The user's message")
    thread_id: str = Field(
        default="default",
        description="Session ID. Different thread_ids = different conversations."
    )


class ChatResponse(BaseModel):
    response: str = Field(..., description="The assistant's reply")
    thread_id: str = Field(..., description="The session ID used")
    message_count: int = Field(..., description="Total messages in the conversation")


class MessageItem(BaseModel):
    role: str = Field(..., description="Message role: human, ai, system, tool")
    content: str = Field(..., description="Message content")


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[MessageItem]
    message_count: int


# =============================================================================
# Step 3: Create the FastAPI App
# =============================================================================
app = FastAPI(
    title="LangGraph Chat API",
    description="A REST API wrapping a LangGraph chatbot with session persistence.",
    version="1.0.0",
)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message and get a response.

    The conversation is persisted using the thread_id. Send the same
    thread_id to continue a conversation; use a new thread_id to start fresh.

    IMPLEMENTATION NOTES:
    - We use invoke() (sync) here. For production, consider ainvoke() for
      better async performance under load.
    - The checkpointer handles all state persistence automatically.
    - Thread IDs can be anything: UUIDs, user IDs, session tokens, etc.
    """
    config = {"configurable": {"thread_id": request.thread_id}}

    try:
        result = graph.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {str(e)}")

    # Get the AI's response (last message)
    ai_message = result["messages"][-1]

    # Get the full state to count messages
    state = graph.get_state(config)
    total_messages = len(state.values["messages"])

    return ChatResponse(
        response=ai_message.content,
        thread_id=request.thread_id,
        message_count=total_messages,
    )


@app.get("/history/{thread_id}", response_model=HistoryResponse)
async def get_history(thread_id: str):
    """
    Retrieve the full conversation history for a thread.

    Returns all messages in order. Returns 404 if the thread doesn't exist.

    USEFUL FOR:
    - Displaying conversation history in a UI
    - Debugging conversation flow
    - Auditing what the agent said
    """
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)

    if not state.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")

    messages = []
    for msg in state.values["messages"]:
        # Map message class names to simple role strings
        role_map = {
            "HumanMessage": "human",
            "AIMessage": "ai",
            "SystemMessage": "system",
            "ToolMessage": "tool",
        }
        role = role_map.get(msg.__class__.__name__, "unknown")
        messages.append(MessageItem(role=role, content=msg.content))

    return HistoryResponse(
        thread_id=thread_id,
        messages=messages,
        message_count=len(messages),
    )


@app.delete("/history/{thread_id}")
async def delete_history(thread_id: str):
    """
    Delete a conversation thread.

    NOTE: With MemorySaver, this just returns success (no actual deletion).
    With a real database checkpointer, you'd delete the records.

    PRODUCTION NOTE: Consider soft-deletes (mark as deleted, don't actually
    remove) for audit trails and compliance.
    """
    # MemorySaver doesn't support deletion out of the box.
    # With SqliteSaver or PostgresSaver, you'd run a DELETE query.
    return {"status": "deleted", "thread_id": thread_id}


@app.get("/health")
async def health_check():
    """Health check endpoint for load balancers / monitoring."""
    return {"status": "healthy", "model": "langgraph-chatbot"}


# =============================================================================
# Step 4: Run Instructions
# =============================================================================
# Start the server:
#   uvicorn phase4-integration.01_fastapi_endpoint:app --reload --port 8000
#
# Then test with curl:
#   curl -X POST http://localhost:8000/chat \
#     -H "Content-Type: application/json" \
#     -d '{"message": "Hello!", "thread_id": "test-1"}'
#
# Or visit http://localhost:8000/docs for interactive Swagger documentation.
#
# PRODUCTION CONSIDERATIONS:
#   - Use SqliteSaver or PostgresSaver for persistence across restarts
#   - Add authentication (API keys, JWT, OAuth)
#   - Add rate limiting
#   - Add CORS middleware for browser clients
#   - Use ainvoke() for better async throughput
#   - Add request logging / observability (covered in 04_event_emission.py)
