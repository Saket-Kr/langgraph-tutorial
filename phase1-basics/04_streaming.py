"""
Phase 1 - File 04: Streaming Execution
========================================
CONCEPT:  Stream intermediate results as the graph executes, instead
          of waiting for the entire run to finish.

WHAT YOU'LL LEARN:
  - graph.stream() for node-level updates
  - Different stream_mode options (updates, values, debug)
  - Async streaming with astream()
  - Token-level streaming with astream_events()
  - Timing each node's execution

BUILDS ON: 01_simple_graph.py (graph basics)

RUN: python phase1-basics/04_streaming.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import time
import asyncio
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from config import get_llm


# =============================================================================
# Step 1: Build a Multi-Step Graph to Stream
# =============================================================================
# We'll create a 3-node pipeline so we can see streaming in action:
#   step_1 (quick processing) → step_2 (LLM call) → step_3 (post-processing)

class State(TypedDict):
    topic: str
    research: str
    summary: str


llm = get_llm()


def research_topic(state: State) -> dict:
    """Node 1: Ask the LLM to research a topic."""
    response = llm.invoke(f"Write 2-3 sentences about: {state['topic']}")
    return {"research": response.content}


def summarize(state: State) -> dict:
    """Node 2: Summarize the research into one sentence."""
    response = llm.invoke(
        f"Summarize this in exactly one sentence:\n{state['research']}"
    )
    return {"summary": response.content}


def finalize(state: State) -> dict:
    """Node 3: Add a prefix to the summary (simple post-processing)."""
    return {"summary": f"FINAL: {state['summary']}"}


graph_builder = StateGraph(State)
graph_builder.add_node("research", research_topic)
graph_builder.add_node("summarize", summarize)
graph_builder.add_node("finalize", finalize)
graph_builder.add_edge(START, "research")
graph_builder.add_edge("research", "summarize")
graph_builder.add_edge("summarize", "finalize")
graph_builder.add_edge("finalize", END)
graph = graph_builder.compile()


# =============================================================================
# Step 2: stream() — Node-Level Streaming (Sync)
# =============================================================================
# graph.stream() is a generator that yields output after each node completes.
#
# stream_mode controls what you get:
#   "updates" (default) — yields only the state CHANGES from each node
#   "values"            — yields the FULL state after each node
#   "debug"             — yields detailed debug info (node timings, etc.)
#
# WHEN TO USE WHAT:
#   "updates" — when you care about what changed (most common)
#   "values"  — when you want a snapshot of the full state at each step
#   "debug"   — for troubleshooting graph execution

def demo_stream_updates():
    """Stream with mode='updates' — see what each node changed."""
    print("=== stream(stream_mode='updates') ===")
    print("Shows only the state CHANGES from each node:\n")

    for event in graph.stream(
        {"topic": "quantum computing", "research": "", "summary": ""},
        stream_mode="updates",
    ):
        # event is a dict: {"node_name": {state_updates}}
        for node_name, updates in event.items():
            print(f"  Node '{node_name}' updated:")
            for key, value in updates.items():
                # Truncate long values for display
                display = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                print(f"    {key} = {display}")
        print()


def demo_stream_values():
    """Stream with mode='values' — see the full state after each node."""
    print("=== stream(stream_mode='values') ===")
    print("Shows the FULL state after each node completes:\n")

    for step_num, state_snapshot in enumerate(graph.stream(
        {"topic": "quantum computing", "research": "", "summary": ""},
        stream_mode="values",
    )):
        print(f"  After step {step_num}:")
        for key, value in state_snapshot.items():
            display = str(value)[:80] + "..." if len(str(value)) > 80 else str(value)
            print(f"    {key} = {display}")
        print()


# =============================================================================
# Step 3: Streaming with Timing
# =============================================================================
# In production, you often want to know how long each node takes.
# stream() makes this easy — just time between yields.

def demo_stream_with_timing():
    """Stream and measure how long each node takes."""
    print("=== Streaming with Timing ===\n")

    start = time.time()
    last_time = start

    for event in graph.stream(
        {"topic": "artificial intelligence", "research": "", "summary": ""},
        stream_mode="updates",
    ):
        now = time.time()
        for node_name in event:
            elapsed = now - last_time
            total = now - start
            print(f"  Node '{node_name}' completed in {elapsed:.2f}s (total: {total:.2f}s)")
        last_time = now

    print(f"\n  Total execution time: {time.time() - start:.2f}s")


# =============================================================================
# Step 4: Async Streaming with astream()
# =============================================================================
# astream() is the async version of stream(). Use it when your application
# is async (FastAPI, WebSockets, etc.).
#
# IMPORTANT: LangGraph's async support is first-class. In production,
# you'll almost always use async for better concurrency.

async def demo_async_stream():
    """Async streaming — same as stream() but with async for."""
    print("=== astream() — Async Streaming ===\n")

    async for event in graph.astream(
        {"topic": "machine learning", "research": "", "summary": ""},
        stream_mode="updates",
    ):
        for node_name, updates in event.items():
            print(f"  [async] Node '{node_name}' completed")
            for key, value in updates.items():
                display = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                print(f"    {key} = {display}")
        print()


# =============================================================================
# Step 5: Token-Level Streaming with astream_events()
# =============================================================================
# astream_events() gives you fine-grained events including individual
# LLM tokens as they're generated. This is what you need for "typing
# indicator" UIs where text appears character by character.
#
# Event kinds you'll see:
#   "on_chat_model_stream" — individual tokens from the LLM
#   "on_chain_start/end"   — node execution start/end
#   "on_tool_start/end"    — tool execution
#
# ALTERNATIVE: You can also use stream_mode="messages" with graph.stream()
# for a simpler message-level streaming approach.

async def demo_token_streaming():
    """Token-level streaming — see individual tokens as they're generated."""
    print("=== astream_events() — Token-Level Streaming ===\n")
    print("  Tokens from the 'research' node: ", end="", flush=True)

    async for event in graph.astream_events(
        {"topic": "neural networks", "research": "", "summary": ""},
        version="v2",
    ):
        kind = event["event"]

        # Filter for LLM token events from a specific node
        if kind == "on_chat_model_stream":
            token = event["data"]["chunk"].content
            if token:
                print(token, end="", flush=True)

    print("\n")


# =============================================================================
# Run All Demos
# =============================================================================
if __name__ == "__main__":
    demo_stream_updates()
    print("=" * 60)
    demo_stream_values()
    print("=" * 60)
    demo_stream_with_timing()
    print("=" * 60)
    asyncio.run(demo_async_stream())
    print("=" * 60)
    asyncio.run(demo_token_streaming())
