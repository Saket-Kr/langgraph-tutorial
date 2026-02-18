"""
Phase 3 - File 01: Checkpointing & Persistence
=================================================
CONCEPT:  Save graph state after each node execution so you can
          resume, inspect history, and isolate sessions.

WHAT YOU'LL LEARN:
  - MemorySaver for in-memory checkpointing (dev/testing)
  - SqliteSaver for persistent checkpointing (production)
  - thread_id for session isolation
  - Resuming a conversation from a checkpoint
  - Listing and inspecting saved checkpoints

BUILDS ON: Phase 1 (MessagesState, chatbot graph)

RUN: python phase3-production/01_checkpointing.py

HOW CHECKPOINTING WORKS:
  After each node executes, LangGraph saves a "checkpoint" — a snapshot
  of the entire state at that point. Checkpoints are keyed by thread_id.

  On the next invoke with the same thread_id, LangGraph loads the latest
  checkpoint and CONTINUES the conversation from where it left off.

  Think of it like a database session: each thread_id is a separate
  conversation with its own history.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from config import get_llm


# =============================================================================
# Step 1: Build a Chatbot Graph (Same as Phase 1)
# =============================================================================
llm = get_llm()

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful assistant. Keep answers brief (1-2 sentences)."
)


def chatbot(state: MessagesState) -> dict:
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)


# =============================================================================
# Step 2: Compile with a Checkpointer
# =============================================================================
# The checkpointer is passed to compile(). LangGraph will automatically
# save state after each node execution.
#
# CHECKPOINTER OPTIONS:
#   MemorySaver       — in-memory, lost on process restart (good for dev)
#   SqliteSaver       — persists to SQLite file (good for single-server prod)
#   PostgresSaver     — persists to Postgres (good for distributed prod)
#   RedisSaver        — persists to Redis (custom, shown in Phase 4)
#
# For production, always use a persistent checkpointer (SQLite or Postgres).
# MemorySaver is only for development and testing.

# --- Option A: In-memory checkpointer (data lost on restart) ---
memory_checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=memory_checkpointer)

# --- Option B: SQLite checkpointer (persistent) ---
# Uncomment below to use SQLite instead:
#
# from langgraph.checkpoint.sqlite import SqliteSaver
# sqlite_checkpointer = SqliteSaver.from_conn_string("checkpoints.sqlite")
# graph = graph_builder.compile(checkpointer=sqlite_checkpointer)


# =============================================================================
# Step 3: Using thread_id for Session Isolation
# =============================================================================
# Every invoke() call needs a config with a thread_id.
# Different thread_ids = different conversations, completely isolated.
#
# This is how you support multiple users / sessions:
#   User A → thread_id = "user-a-session-1"
#   User B → thread_id = "user-b-session-1"
#   User A starts a new chat → thread_id = "user-a-session-2"

def demo_session_isolation():
    """Show that different thread_ids maintain separate conversations."""
    print("=== Session Isolation ===\n")

    # Thread 1: Talk about Python
    config_1 = {"configurable": {"thread_id": "thread-python"}}
    result_1 = graph.invoke(
        {"messages": [HumanMessage(content="What is Python?")]},
        config=config_1,
    )
    print(f"  [thread-python] AI: {result_1['messages'][-1].content}")

    # Thread 2: Talk about Rust (completely separate conversation)
    config_2 = {"configurable": {"thread_id": "thread-rust"}}
    result_2 = graph.invoke(
        {"messages": [HumanMessage(content="What is Rust?")]},
        config=config_2,
    )
    print(f"  [thread-rust]   AI: {result_2['messages'][-1].content}")

    # Continue Thread 1 — the context is preserved!
    result_3 = graph.invoke(
        {"messages": [HumanMessage(content="What's it used for?")]},
        config=config_1,  # Same thread_id as before
    )
    print(f"  [thread-python] AI: {result_3['messages'][-1].content}")
    print(f"    ^ This should be about Python, not Rust!\n")

    # Show message counts per thread
    state_1 = graph.get_state(config_1)
    state_2 = graph.get_state(config_2)
    print(f"  thread-python messages: {len(state_1.values['messages'])}")
    print(f"  thread-rust messages:   {len(state_2.values['messages'])}")
    print()


# =============================================================================
# Step 4: Resuming Conversations
# =============================================================================
# When you invoke with a thread_id that has existing checkpoints,
# LangGraph automatically loads the previous state. The new message
# is appended to the existing history.
#
# This means you don't need to pass the full history — just the new message.

def demo_resume_conversation():
    """Show how checkpointing enables multi-turn conversations automatically."""
    print("=== Resuming Conversations ===\n")

    config = {"configurable": {"thread_id": "thread-resume-demo"}}

    turns = [
        "My name is Alice.",
        "What's my name?",                    # Should remember "Alice"
        "What was the first thing I said?",    # Should recall turn 1
    ]

    for turn in turns:
        # Only pass the NEW message — checkpoint has the history
        result = graph.invoke(
            {"messages": [HumanMessage(content=turn)]},
            config=config,
        )
        print(f"  Human: {turn}")
        print(f"  AI:    {result['messages'][-1].content}")
        print()

    # Inspect the full state
    state = graph.get_state(config)
    print(f"  Total messages in checkpoint: {len(state.values['messages'])}")
    print(f"  (1 system message is prepended at invoke time, not stored)")


# =============================================================================
# Step 5: Inspecting Checkpoints
# =============================================================================
# You can list all checkpoints for a thread and inspect their contents.
# Each checkpoint has metadata including which node created it and when.

def demo_inspect_checkpoints():
    """Show how to list and inspect saved checkpoints."""
    print("=== Inspecting Checkpoints ===\n")

    config = {"configurable": {"thread_id": "thread-inspect-demo"}}

    # Create a few checkpoints by having a conversation
    graph.invoke(
        {"messages": [HumanMessage(content="Hello!")]},
        config=config,
    )
    graph.invoke(
        {"messages": [HumanMessage(content="How are you?")]},
        config=config,
    )

    # Get the latest state
    current_state = graph.get_state(config)
    print(f"  Current state has {len(current_state.values['messages'])} messages")
    print(f"  Next node(s): {current_state.next}")  # Empty if graph is done

    # List checkpoint history
    print(f"\n  Checkpoint history:")
    for i, checkpoint in enumerate(graph.get_state_history(config)):
        msg_count = len(checkpoint.values.get("messages", []))
        created_by = checkpoint.metadata.get("source", "unknown")
        print(f"    [{i}] messages={msg_count}, source={created_by}")
        if i >= 5:  # Limit output
            print(f"    ... (more checkpoints)")
            break
    print()


# =============================================================================
# Run All Demos
# =============================================================================
if __name__ == "__main__":
    demo_session_isolation()
    print("=" * 60)
    demo_resume_conversation()
    print("=" * 60)
    demo_inspect_checkpoints()
