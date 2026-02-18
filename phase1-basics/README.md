# Phase 1 — Foundations

Core LangGraph building blocks: graphs, nodes, edges, state, and streaming.

## Files

| # | File | What It Covers |
|---|------|----------------|
| 01 | `01_simple_graph.py` | StateGraph, nodes, edges, START/END, compile, invoke |
| 02 | `02_tool_node.py` | `@tool` decorator, `ToolNode`, `bind_tools` |
| 03 | `03_conditional_edges.py` | Conditional routing, `Annotated` reducers |
| 04 | `04_streaming.py` | `stream()`, `astream_events()`, execution timing |
| 05 | `05_messages_state_chat.py` | `MessagesState`, `add_messages`, multi-turn chat |

## How to Run

```bash
# From the repo root
python phase1-basics/01_simple_graph.py
python phase1-basics/02_tool_node.py
# ... and so on
```

## Key Concepts

- **StateGraph**: A directed graph where state (a TypedDict) flows through nodes.
- **Nodes**: Python functions that receive state and return state updates.
- **Edges**: Connections between nodes that define execution order.
- **Conditional Edges**: Edges that route to different nodes based on state.
- **Reducers**: Functions (via `Annotated`) that control how state updates are merged (e.g. `operator.add` appends to lists instead of replacing).
- **MessagesState**: A built-in state schema with a `messages` list that auto-appends, designed for chat applications.
