# Phase 4 — Integration With Real Systems

Integrating LangGraph into a production-style backend with FastAPI, WebSockets, and Redis.

## Files

| # | File | What It Covers |
|---|------|----------------|
| 01 | `01_fastapi_endpoint.py` | REST API with POST /chat, GET /history, SQLite persistence |
| 02 | `02_websocket_streaming.py` | WebSocket endpoint streaming node updates in real-time |
| 03 | `03_redis_persistence.py` | Custom RedisSaver checkpointer replacing SQLite |
| 04 | `04_event_emission.py` | Node-level event emission for observability |

## How to Run

```bash
# File 01 & 02: FastAPI apps
uvicorn phase4-integration.01_fastapi_endpoint:app --reload --port 8000
uvicorn phase4-integration.02_websocket_streaming:app --reload --port 8001

# File 03: Requires Redis
docker run -d --name redis -p 6379:6379 redis:latest
python phase4-integration/03_redis_persistence.py

# File 04: Event emission demo
python phase4-integration/04_event_emission.py
```

## Key Concepts

- **FastAPI + LangGraph**: Wrap graph execution behind REST endpoints.
- **WebSocket Streaming**: Push intermediate node results to the client in real-time.
- **Custom Checkpointer**: Implement your own persistence backend (Redis, DynamoDB, etc.).
- **Event Emission**: Observe and log what the graph is doing at each step.
