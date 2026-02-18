"""
Phase 4 - File 02: WebSocket Streaming
=========================================
CONCEPT:  Stream intermediate graph results to the client in real-time
          over WebSocket, so the UI can show progress as nodes execute.

WHAT YOU'LL LEARN:
  - FastAPI WebSocket endpoint
  - Streaming graph execution via astream()
  - Sending node-level updates as JSON events
  - A minimal HTML/JS test client
  - Combining WebSocket streaming with checkpointing

BUILDS ON: 01_fastapi_endpoint.py, Phase 1/04 (streaming)

RUN: uvicorn phase4-integration.02_websocket_streaming:app --reload --port 8001

TEST: Open http://localhost:8001 in a browser for the test client.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm, fix_messages


# =============================================================================
# Step 1: Build an Agent with Tools (more interesting to stream)
# =============================================================================
# We use an agent with tools so there are multiple nodes to stream:
# call_llm → tools → call_llm → ... → END

@tool
def get_time() -> str:
    """Get the current time."""
    from datetime import datetime
    return datetime.now().strftime("%H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        allowed = {"__builtins__": {}}
        return str(eval(expression, allowed))
    except Exception as e:
        return f"Error: {e}"


tools = [get_time, calculate]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(content="You are a helpful assistant with tools. Be concise.")


def call_llm(state: MessagesState) -> dict:
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(fix_messages(messages))
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("call_llm", call_llm)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "call_llm")
graph_builder.add_conditional_edges("call_llm", tools_condition)
graph_builder.add_edge("tools", "call_llm")

checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)


# =============================================================================
# Step 2: FastAPI App with WebSocket
# =============================================================================
app = FastAPI(title="LangGraph WebSocket Streaming")


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    """
    WebSocket endpoint for streaming graph execution.

    Protocol:
    1. Client connects to /ws/{thread_id}
    2. Client sends a JSON message: {"message": "user input"}
    3. Server streams back JSON events as nodes execute:
       {"type": "node_start", "node": "call_llm"}
       {"type": "node_end", "node": "call_llm", "output": "..."}
       {"type": "done", "response": "final answer"}
    4. Connection stays open for more messages

    DESIGN CHOICES:
    - We use astream() for node-level streaming (updates after each node).
    - For token-level streaming, you'd use astream_events() instead
      (shown in Phase 1/04_streaming.py).
    - Each thread_id maintains its own conversation via checkpointing.
    """
    await websocket.accept()

    config = {"configurable": {"thread_id": thread_id}}

    try:
        while True:
            # Wait for the client to send a message
            data = await websocket.receive_text()
            message_data = json.loads(data)
            user_message = message_data.get("message", "")

            if not user_message:
                await websocket.send_json({"type": "error", "message": "Empty message"})
                continue

            # Stream the graph execution
            start_time = time.time()
            final_response = ""

            # astream yields updates after each node completes
            async for event in graph.astream(
                {"messages": [HumanMessage(content=user_message)]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, updates in event.items():
                    elapsed = time.time() - start_time

                    # Extract message content from the update
                    messages = updates.get("messages", [])
                    content = ""
                    for msg in messages:
                        if hasattr(msg, "content") and msg.content:
                            content = msg.content

                    # Check if this is a tool call
                    tool_calls = []
                    for msg in messages:
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            tool_calls = [
                                {"name": tc["name"], "args": tc["args"]}
                                for tc in msg.tool_calls
                            ]

                    # Send the update to the client
                    event_data = {
                        "type": "node_update",
                        "node": node_name,
                        "elapsed_seconds": round(elapsed, 2),
                    }

                    if content:
                        event_data["content"] = content
                        final_response = content
                    if tool_calls:
                        event_data["tool_calls"] = tool_calls

                    await websocket.send_json(event_data)

            # Send completion signal
            await websocket.send_json({
                "type": "done",
                "response": final_response,
                "total_seconds": round(time.time() - start_time, 2),
            })

    except WebSocketDisconnect:
        pass  # Client disconnected — clean up silently
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


# =============================================================================
# Step 3: Minimal HTML/JS Test Client
# =============================================================================
# A simple in-browser client for testing the WebSocket endpoint.
# In production, this would be a React/Vue/Svelte app.

TEST_CLIENT_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>LangGraph WebSocket Chat</title>
    <style>
        body { font-family: monospace; max-width: 700px; margin: 40px auto; padding: 0 20px; }
        #messages { border: 1px solid #ccc; padding: 15px; height: 400px; overflow-y: scroll;
                    margin-bottom: 10px; background: #f9f9f9; }
        .human { color: #0066cc; }
        .ai { color: #009933; }
        .node { color: #999; font-size: 0.85em; }
        .error { color: red; }
        input { width: 80%; padding: 8px; font-family: monospace; }
        button { padding: 8px 16px; }
    </style>
</head>
<body>
    <h2>LangGraph WebSocket Chat</h2>
    <div id="messages"></div>
    <input type="text" id="input" placeholder="Type a message..." onkeypress="if(event.key==='Enter')send()">
    <button onclick="send()">Send</button>
    <script>
        const threadId = 'browser-' + Math.random().toString(36).substr(2, 9);
        const ws = new WebSocket(`ws://localhost:8001/ws/${threadId}`);
        const messages = document.getElementById('messages');

        function log(html) {
            messages.innerHTML += html + '<br>';
            messages.scrollTop = messages.scrollHeight;
        }

        ws.onopen = () => log('<span class="node">Connected (thread: ' + threadId + ')</span>');
        ws.onclose = () => log('<span class="error">Disconnected</span>');
        ws.onerror = () => log('<span class="error">WebSocket error</span>');

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.type === 'node_update') {
                let info = `<span class="node">[${data.elapsed_seconds}s] Node: ${data.node}`;
                if (data.tool_calls) info += ` | Tools: ${data.tool_calls.map(t=>t.name).join(', ')}`;
                if (data.content) info += `</span><br><span class="ai">AI: ${data.content}</span>`;
                else info += '</span>';
                log(info);
            } else if (data.type === 'done') {
                log(`<span class="node">--- Done (${data.total_seconds}s) ---</span>`);
            } else if (data.type === 'error') {
                log(`<span class="error">Error: ${data.message}</span>`);
            }
        };

        function send() {
            const input = document.getElementById('input');
            const msg = input.value.trim();
            if (!msg) return;
            log(`<span class="human">You: ${msg}</span>`);
            ws.send(JSON.stringify({message: msg}));
            input.value = '';
        }
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def get_test_client():
    """Serve the minimal HTML/JS test client."""
    return TEST_CLIENT_HTML


# =============================================================================
# Step 4: Usage
# =============================================================================
# Start the server:
#   uvicorn phase4-integration.02_websocket_streaming:app --reload --port 8001
#
# Then open http://localhost:8001 in your browser.
#
# Try these messages to see tool calls streaming:
#   "What time is it?"
#   "What is 42 * 17?"
#   "What time is it and what is 2^10?"
#
# PRODUCTION CONSIDERATIONS:
#   - Add authentication to WebSocket connections
#   - Handle reconnection (client-side retry with exponential backoff)
#   - Consider Server-Sent Events (SSE) as an alternative to WebSocket
#     for one-directional streaming (simpler, works through HTTP proxies)
#   - Add heartbeat/ping-pong for connection health
#   - Rate limit messages per connection
