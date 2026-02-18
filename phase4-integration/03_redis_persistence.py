"""
Phase 4 - File 03: Redis Persistence
=======================================
CONCEPT:  Replace the default in-memory or SQLite checkpointer with
          Redis for fast, distributed state persistence.

WHAT YOU'LL LEARN:
  - Writing a custom checkpointer by extending BaseCheckpointSaver
  - Storing graph state in Redis as JSON
  - Using thread_id as Redis key prefix
  - Comparing Redis vs. SQLite vs. Postgres for checkpointing
  - Running with Docker Redis

BUILDS ON: Phase 3/01 (checkpointing concepts)

REQUIRES: A running Redis instance.
  docker run -d --name redis -p 6379:6379 redis:latest

RUN: python phase4-integration/03_redis_persistence.py

WHY REDIS?
  - Fast (in-memory) — great for real-time applications
  - Supports TTL — auto-expire old sessions
  - Distributed — works across multiple server instances
  - Pub/Sub — can notify other services of state changes

WHEN TO USE WHAT:
  MemorySaver    — development/testing only
  SqliteSaver    — single server, simple deployment
  PostgresSaver  — multi-server, needs strong consistency
  Redis (custom) — multi-server, needs speed, OK with eventual consistency
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
from typing import Any, Optional, Iterator
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from config import get_llm


# =============================================================================
# Step 1: Custom Redis Checkpointer
# =============================================================================
# To create a custom checkpointer, extend BaseCheckpointSaver and implement:
#   - put()   — save a checkpoint
#   - get_tuple() — retrieve the latest checkpoint for a thread
#   - list()  — list checkpoint history for a thread
#
# We use Redis hashes to store checkpoints, keyed by thread_id.
#
# REDIS KEY STRUCTURE:
#   langgraph:checkpoint:{thread_id}:latest   → latest checkpoint
#   langgraph:checkpoint:{thread_id}:history  → list of all checkpoints

class RedisSaver(BaseCheckpointSaver):
    """
    Custom checkpointer that persists LangGraph state to Redis.

    This is a simplified implementation for learning purposes.
    For production, you'd want:
      - Connection pooling
      - Error handling with retries
      - Configurable TTL per thread
      - Async version (aput, aget_tuple, alist)
    """

    def __init__(self, redis_client, ttl_seconds: int = 86400):
        """
        Args:
            redis_client: A redis.Redis client instance
            ttl_seconds: Time-to-live for checkpoints (default: 24 hours)
        """
        super().__init__()
        self.redis = redis_client
        self.ttl = ttl_seconds
        self.serde = JsonPlusSerializer()

    def _key(self, thread_id: str, checkpoint_ns: str = "") -> str:
        """Build the Redis key for a checkpoint."""
        ns = f":{checkpoint_ns}" if checkpoint_ns else ""
        return f"langgraph:checkpoint:{thread_id}{ns}"

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: Optional[dict] = None,
    ) -> RunnableConfig:
        """
        Save a checkpoint to Redis.

        Called automatically by LangGraph after each node executes.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]

        key = self._key(thread_id, checkpoint_ns)

        # Serialize checkpoint and metadata
        data = {
            "checkpoint": self.serde.dumps(checkpoint),
            "metadata": self.serde.dumps(metadata),
            "checkpoint_id": checkpoint_id,
            "thread_id": thread_id,
            "timestamp": datetime.now().isoformat(),
        }

        # Store as a Redis hash
        self.redis.hset(f"{key}:latest", mapping={
            k: v if isinstance(v, (str, bytes)) else json.dumps(v)
            for k, v in data.items()
        })

        # Set TTL so old sessions auto-expire
        self.redis.expire(f"{key}:latest", self.ttl)

        # Also push to history list (for get_state_history)
        self.redis.lpush(f"{key}:history", json.dumps({
            "checkpoint_id": checkpoint_id,
            "timestamp": data["timestamp"],
        }))
        self.redis.expire(f"{key}:history", self.ttl)

        # Return the updated config with the checkpoint_id
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """
        Load the latest checkpoint for a thread.

        Called by LangGraph at the start of invoke() to restore state.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        key = self._key(thread_id, checkpoint_ns)

        # Fetch from Redis
        data = self.redis.hgetall(f"{key}:latest")
        if not data:
            return None

        # Deserialize
        checkpoint = self.serde.loads(data[b"checkpoint"])
        metadata = self.serde.loads(data[b"metadata"])
        checkpoint_id = data[b"checkpoint_id"].decode()

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """
        List checkpoint history for a thread.

        Used by get_state_history() to show the full execution timeline.
        """
        # Simplified — just yields the latest checkpoint
        if config:
            result = self.get_tuple(config)
            if result:
                yield result

    def put_writes(self, config, writes, task_id):
        """Store pending writes. Simplified for this tutorial."""
        pass


# =============================================================================
# Step 2: Build a Chatbot with Redis Checkpointing
# =============================================================================

llm = get_llm()
SYSTEM_PROMPT = SystemMessage(content="You are a helpful assistant. Be concise.")


def chatbot(state: MessagesState) -> dict:
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)


# =============================================================================
# Step 3: Demo — Swap Checkpointers Without Changing Graph Logic
# =============================================================================
# The beauty of the checkpointer interface: you can swap backends
# without touching any graph code. The graph doesn't know or care
# whether state is in memory, SQLite, Redis, or Postgres.

def demo_with_memory():
    """Demo with in-memory checkpointer (always works)."""
    print("=== Demo: MemorySaver (baseline) ===\n")

    graph = graph_builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "memory-demo"}}

    # Multi-turn conversation
    for msg in ["Hi, I'm Alice.", "What's my name?"]:
        result = graph.invoke(
            {"messages": [HumanMessage(content=msg)]},
            config=config,
        )
        print(f"  Human: {msg}")
        print(f"  AI:    {result['messages'][-1].content}")
    print()


def demo_with_redis():
    """Demo with Redis checkpointer."""
    print("=== Demo: RedisSaver ===\n")

    try:
        import redis
        r = redis.Redis(host="localhost", port=6379, db=0)
        r.ping()  # Test connection
    except Exception as e:
        print(f"  Redis not available: {e}")
        print(f"  Start Redis with: docker run -d --name redis -p 6379:6379 redis:latest")
        print(f"  Skipping Redis demo.\n")
        return

    # Compile with Redis checkpointer
    redis_saver = RedisSaver(r, ttl_seconds=3600)
    graph = graph_builder.compile(checkpointer=redis_saver)
    config = {"configurable": {"thread_id": "redis-demo"}}

    # Multi-turn conversation — state persists in Redis
    for msg in ["Hi, I'm Bob.", "What's my name?", "Where do I live?"]:
        result = graph.invoke(
            {"messages": [HumanMessage(content=msg)]},
            config=config,
        )
        print(f"  Human: {msg}")
        print(f"  AI:    {result['messages'][-1].content}")

    # Show what's in Redis
    print(f"\n  Redis keys created:")
    for key in r.keys("langgraph:*"):
        ttl = r.ttl(key)
        print(f"    {key.decode()} (TTL: {ttl}s)")
    print()


# =============================================================================
# Step 4: Run
# =============================================================================
if __name__ == "__main__":
    demo_with_memory()
    print("=" * 60)
    demo_with_redis()
