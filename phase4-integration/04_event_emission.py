"""
Phase 4 - File 04: Event Emission & Observability
====================================================
CONCEPT:  Capture and emit events as the graph executes — which node
          ran, how long it took, what it produced. Essential for
          monitoring, debugging, and audit trails.

WHAT YOU'LL LEARN:
  - Using astream_events() for fine-grained event capture
  - Building an event logger that records all graph activity
  - Node-level timing and output capture
  - Publishing events to external systems (console, Redis pub/sub)
  - Patterns for production observability

BUILDS ON: Phase 1/04 (streaming), Phase 3/01 (checkpointing)

RUN: python phase4-integration/04_event_emission.py

WHY THIS MATTERS:
  In production, you MUST know what your agent is doing:
    - Which nodes ran and in what order?
    - How long did each node take?
    - What did the LLM say? What tools were called?
    - Where did it fail, and why?
  Without observability, debugging agent issues is nearly impossible.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import asyncio
import time
import json
from datetime import datetime
from typing import Any
from dataclasses import dataclass, field, asdict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm, fix_messages


# =============================================================================
# Step 1: Event Data Model
# =============================================================================
# Define a structured event format. In production, this would feed into
# your logging/monitoring stack (ELK, Datadog, Prometheus, etc.).

@dataclass
class GraphEvent:
    """A structured event emitted during graph execution."""
    event_type: str          # "node_start", "node_end", "tool_call", "llm_token", etc.
    node: str = ""           # Which node emitted this event
    timestamp: str = ""      # ISO timestamp
    elapsed_ms: float = 0    # Time since graph started
    data: dict = field(default_factory=dict)  # Event-specific payload

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


class EventCollector:
    """
    Collects events during graph execution.

    In production, this would publish to:
      - Redis Pub/Sub (real-time notifications)
      - Kafka (event streaming)
      - A logging service (ELK, CloudWatch, Datadog)
      - A database (for audit trails)

    Here we just collect in memory and print.
    """
    def __init__(self):
        self.events: list[GraphEvent] = []
        self.start_time: float = 0

    def start(self):
        self.events = []
        self.start_time = time.time()

    def emit(self, event: GraphEvent):
        event.elapsed_ms = round((time.time() - self.start_time) * 1000, 1)
        self.events.append(event)
        # Print to console (in production, publish to your event system)
        print(f"  EVENT | {event.elapsed_ms:>8.1f}ms | {event.event_type:<14} | "
              f"node={event.node:<12} | {json.dumps(event.data, default=str)[:80]}")

    def summary(self) -> dict:
        """Generate an execution summary from collected events."""
        node_timings = {}
        for event in self.events:
            if event.event_type == "node_end" and event.node:
                node_timings[event.node] = event.data.get("duration_ms", 0)

        return {
            "total_events": len(self.events),
            "total_time_ms": round((time.time() - self.start_time) * 1000, 1),
            "node_timings": node_timings,
            "nodes_executed": [e.node for e in self.events if e.event_type == "node_end"],
        }


# =============================================================================
# Step 2: Build an Agent to Observe
# =============================================================================

@tool
def lookup_data(query: str) -> str:
    """Look up information in the database."""
    time.sleep(0.3)  # Simulate DB latency
    return f"Data found for '{query}': 42 records matching."


@tool
def format_report(data: str) -> str:
    """Format raw data into a readable report."""
    return f"=== Report ===\n{data}\n==============="


tools = [lookup_data, format_report]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(content="You are an assistant with database access. Be concise.")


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

graph = graph_builder.compile(checkpointer=MemorySaver())


# =============================================================================
# Step 3: Stream Events with astream_events()
# =============================================================================
# astream_events() provides the most granular view of graph execution.
# It emits events for everything: node starts/ends, LLM tokens, tool
# calls, and more.
#
# KEY EVENT TYPES:
#   "on_chain_start"       — a node is about to execute
#   "on_chain_end"         — a node finished executing
#   "on_chat_model_start"  — LLM call is starting
#   "on_chat_model_stream" — individual LLM token generated
#   "on_chat_model_end"    — LLM call completed
#   "on_tool_start"        — tool is being called
#   "on_tool_end"          — tool execution finished

async def demo_event_streaming():
    """Capture and display fine-grained events from graph execution."""
    print("=== Demo: Event Streaming with astream_events() ===\n")

    collector = EventCollector()
    collector.start()

    config = {"configurable": {"thread_id": "event-demo"}}
    node_start_times = {}

    async for event in graph.astream_events(
        {"messages": [HumanMessage(content="Look up data about 'sales Q4' and format a report")]},
        config=config,
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")

        # Track node execution
        if kind == "on_chain_start" and name in ("call_llm", "tools"):
            node_start_times[name] = time.time()
            collector.emit(GraphEvent(
                event_type="node_start",
                node=name,
            ))

        elif kind == "on_chain_end" and name in ("call_llm", "tools"):
            duration = (time.time() - node_start_times.get(name, time.time())) * 1000
            collector.emit(GraphEvent(
                event_type="node_end",
                node=name,
                data={"duration_ms": round(duration, 1)},
            ))

        # Track tool calls
        elif kind == "on_tool_start":
            collector.emit(GraphEvent(
                event_type="tool_call",
                node="tools",
                data={"tool": name, "input": str(event.get("data", {}).get("input", ""))[:100]},
            ))

        elif kind == "on_tool_end":
            collector.emit(GraphEvent(
                event_type="tool_result",
                node="tools",
                data={"tool": name, "output": str(event.get("data", {}).get("output", ""))[:100]},
            ))

        # Track LLM tokens (for token-level observability)
        elif kind == "on_chat_model_stream":
            token = event["data"]["chunk"].content
            if token:
                collector.emit(GraphEvent(
                    event_type="llm_token",
                    node="call_llm",
                    data={"token": token[:20]},
                ))

    # Print summary
    summary = collector.summary()
    print(f"\n  === Execution Summary ===")
    print(f"  Total events : {summary['total_events']}")
    print(f"  Total time   : {summary['total_time_ms']:.1f}ms")
    print(f"  Nodes executed: {summary['nodes_executed']}")
    print(f"  Node timings : {summary['node_timings']}")
    print()


# =============================================================================
# Step 4: Simpler Approach — stream() with Custom Callbacks
# =============================================================================
# If you don't need token-level events, stream() with stream_mode="updates"
# is much simpler. You get one event per node completion.

async def demo_simple_node_events():
    """Simpler event capture using astream() — one event per node."""
    print("=== Demo: Simple Node Events (astream) ===\n")

    collector = EventCollector()
    collector.start()

    config = {"configurable": {"thread_id": "simple-event-demo"}}

    async for event in graph.astream(
        {"messages": [HumanMessage(content="What time is it? Use the lookup tool.")]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, updates in event.items():
            # Extract useful info from the update
            messages = updates.get("messages", [])
            summary_data = {}

            for msg in messages:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    summary_data["tool_calls"] = [tc["name"] for tc in msg.tool_calls]
                if hasattr(msg, "content") and msg.content:
                    summary_data["content_preview"] = msg.content[:80]

            collector.emit(GraphEvent(
                event_type="node_end",
                node=node_name,
                data=summary_data,
            ))

    summary = collector.summary()
    print(f"\n  Nodes executed: {summary['nodes_executed']}")
    print()


# =============================================================================
# Step 5: Redis Pub/Sub Event Publishing (Optional)
# =============================================================================
# In production, you'd publish events to Redis Pub/Sub or Kafka
# so other services can react in real-time.
#
# Example (uncomment if Redis is available):
#
# import redis
# r = redis.Redis()
#
# class RedisPubSubEmitter:
#     def __init__(self, redis_client, channel="langgraph:events"):
#         self.redis = redis_client
#         self.channel = channel
#
#     def emit(self, event: GraphEvent):
#         self.redis.publish(self.channel, event.to_json())
#
# Usage:
#   emitter = RedisPubSubEmitter(r)
#   emitter.emit(GraphEvent(event_type="node_end", node="call_llm"))
#
# Subscribe from another process:
#   pubsub = r.pubsub()
#   pubsub.subscribe("langgraph:events")
#   for message in pubsub.listen():
#       print(message["data"])


# =============================================================================
# Run Demos
# =============================================================================
if __name__ == "__main__":
    asyncio.run(demo_event_streaming())
    print("=" * 60)
    asyncio.run(demo_simple_node_events())
