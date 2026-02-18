"""
Phase 3 - File 04: Message Trimming & Summarization
======================================================
CONCEPT:  Manage long conversations by trimming old messages or
          summarizing them, so you don't exceed the LLM's context window.

WHAT YOU'LL LEARN:
  - trim_messages utility for removing old messages
  - Different trimming strategies (by count, by token estimate)
  - Summarization node that compresses history
  - Combining trimming with checkpointing
  - Real-world patterns for context window management

BUILDS ON: 01_checkpointing.py, Phase 1/05 (MessagesState)

RUN: python phase3-production/04_message_trimming.py

WHY THIS MATTERS:
  LLMs have a fixed context window (e.g. 4K, 8K, 128K tokens).
  In a long conversation, messages pile up and eventually:
    1. Exceed the context window → API error
    2. Fill the context with irrelevant old messages → worse answers
    3. Cost more money (you pay per token)

  Solution: periodically trim or summarize the message history,
  keeping only what's relevant.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, RemoveMessage, trim_messages,
)
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm


llm = get_llm()


# Some OpenAI-compatible servers don't expose a tokenizer for custom model
# names. We use a simple estimator: ~4 characters per token is a reasonable
# approximation for English text. In production with OpenAI models, you can
# pass the LLM directly as token_counter and it will use tiktoken.
def estimate_tokens(messages) -> int:
    """Estimate token count: ~4 characters per token."""
    return sum(len(msg.content) // 4 + 1 for msg in messages)


# =============================================================================
# DEMO 1: trim_messages — The Built-in Utility
# =============================================================================
# trim_messages removes old messages from a list based on a token budget.
# It's a pure utility function — you can use it anywhere.
#
# KEY PARAMETERS:
#   max_tokens        — maximum total tokens to keep
#   token_counter     — function to count tokens (or an LLM to estimate)
#   strategy          — "last" (keep recent) or "first" (keep oldest)
#   start_on          — which message type to start keeping from
#   include_system    — always keep the system message (usually True)
#   allow_partial     — if True, can truncate a message to fit

def demo_trim_messages():
    """Show how trim_messages works with different strategies."""
    print("=== Demo: trim_messages ===\n")

    # Simulate a long conversation
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is Python?"),
        AIMessage(content="Python is a high-level programming language known for its simplicity."),
        HumanMessage(content="What about JavaScript?"),
        AIMessage(content="JavaScript is a language primarily used for web development."),
        HumanMessage(content="Compare them."),
        AIMessage(content="Python excels in data science and backend; JS dominates web frontends."),
        HumanMessage(content="Which should I learn first?"),
        AIMessage(content="It depends on your goals. Python for data/AI, JS for web development."),
        HumanMessage(content="I want to do AI."),
        AIMessage(content="Then start with Python. Learn NumPy, pandas, and then PyTorch or TensorFlow."),
    ]

    print(f"  Original messages: {len(messages)}")
    for msg in messages:
        print(f"    [{msg.__class__.__name__[:6]:6}] {msg.content[:60]}...")
    print()

    # --- Strategy 1: Keep last N messages by token count ---
    # Uses our token estimator (~4 chars/token). With OpenAI models you
    # can pass the LLM directly as token_counter for exact tiktoken counts.
    trimmed = trim_messages(
        messages,
        max_tokens=100,          # Keep ~100 tokens worth of messages
        token_counter=estimate_tokens,       # Use the LLM to count tokens
        strategy="last",         # Keep the most recent messages
        include_system=True,     # Always keep the system message
        start_on="human",        # Start the kept messages on a human turn
    )

    print(f"  After trimming (last 100 tokens, keep system):")
    print(f"  Kept {len(trimmed)} of {len(messages)} messages:")
    for msg in trimmed:
        print(f"    [{msg.__class__.__name__[:6]:6}] {msg.content[:60]}")
    print()


# =============================================================================
# DEMO 2: Chatbot with Automatic Trimming
# =============================================================================
# Integrate trim_messages into a chatbot graph. Before each LLM call,
# trim the history to fit within a token budget.
#
# This is the simplest production pattern: just trim before every call.

def chatbot_with_trimming(state: MessagesState) -> dict:
    """
    Chatbot that trims message history before each LLM call.

    This prevents context window overflow in long conversations.
    The system message and recent messages are always preserved.
    """
    # Trim before calling the LLM
    trimmed = trim_messages(
        state["messages"],
        max_tokens=200,          # Adjust based on your model's context window
        token_counter=estimate_tokens,
        strategy="last",
        include_system=True,
        start_on="human",
    )

    # Call LLM with trimmed history
    response = llm.invoke(trimmed)
    return {"messages": [response]}


trimming_graph = StateGraph(MessagesState)
trimming_graph.add_node("chatbot", chatbot_with_trimming)
trimming_graph.add_edge(START, "chatbot")
trimming_graph.add_edge("chatbot", END)
trimming_graph = trimming_graph.compile(checkpointer=MemorySaver())


def demo_chatbot_trimming():
    """Show the trimming chatbot handling a long conversation."""
    print("=== Demo: Chatbot with Trimming ===\n")

    config = {"configurable": {"thread_id": "trim-chat"}}

    # Simulate a multi-turn conversation
    turns = [
        "My name is Alice and I live in Seattle.",
        "What's my name?",
        "I work as a software engineer at a startup.",
        "Tell me about Python decorators.",
        "What about context managers?",
        "Do you remember where I live?",  # May or may not remember (depends on trim)
    ]

    for turn in turns:
        result = trimming_graph.invoke(
            {"messages": [HumanMessage(content=turn)]},
            config=config,
        )
        print(f"  Human: {turn}")
        print(f"  AI:    {result['messages'][-1].content[:120]}")
        print()

    # Show how many messages are in the full checkpoint vs. what the LLM saw
    state = trimming_graph.get_state(config)
    print(f"  Total messages in checkpoint: {len(state.values['messages'])}")
    print(f"  (Trimming happens before each LLM call, but full history is saved)")
    print()


# =============================================================================
# DEMO 3: Summarization Node
# =============================================================================
# A more sophisticated approach: instead of just dropping old messages,
# SUMMARIZE them into a single message. This preserves context better
# than simple trimming.
#
# Pattern:
#   1. Check if message count exceeds a threshold
#   2. If yes, summarize older messages into a summary
#   3. Replace old messages with the summary
#   4. Keep recent messages intact
#
# ALTERNATIVE: You could also run summarization as a background task
# or on a schedule, rather than inline with every LLM call.

SUMMARIZE_THRESHOLD = 8  # Summarize when message count exceeds this


def should_summarize(state: MessagesState) -> str:
    """Route to summarizer if too many messages, else straight to chatbot."""
    if len(state["messages"]) > SUMMARIZE_THRESHOLD:
        return "summarize"
    return "chatbot"


def summarize_history(state: MessagesState) -> dict:
    """
    Compress older messages into a summary.

    Keeps the last 4 messages intact. Everything older gets summarized
    into one SystemMessage. Uses RemoveMessage to explicitly delete
    old messages from state.

    IMPORTANT: With the add_messages reducer, returning new messages
    APPENDS them — it doesn't replace the list. To actually remove old
    messages, you must return RemoveMessage objects with the IDs of
    messages to delete. This is a common gotcha!
    """
    messages = state["messages"]
    print(f"  [summarize] {len(messages)} messages — summarizing older ones")

    # Split: keep last 4 messages, summarize the rest
    to_summarize = messages[:-4]
    to_keep = messages[-4:]

    # Build a summary of old messages
    summary_text = "\n".join(
        f"{msg.__class__.__name__}: {msg.content[:200]}"
        for msg in to_summarize
    )
    summary_response = llm.invoke(
        f"Summarize this conversation history in 2-3 sentences. "
        f"Capture key facts (names, preferences, topics discussed):\n\n{summary_text}"
    )

    summary_message = SystemMessage(
        content=f"[Summary of earlier conversation]: {summary_response.content}"
    )

    print(f"  [summarize] Compressed {len(to_summarize)} messages into 1 summary")

    # Step 1: Remove old messages by ID
    # Step 2: Add the new summary message
    # The to_keep messages stay untouched (we don't return them again).
    removals = [RemoveMessage(id=msg.id) for msg in to_summarize]
    return {"messages": removals + [summary_message]}


BRIEF_PROMPT = SystemMessage(content="You are a helpful assistant. Keep answers to 1-2 sentences.")


def chatbot_node(state: MessagesState) -> dict:
    """Standard chatbot node — calls the LLM with current messages."""
    response = llm.invoke([BRIEF_PROMPT] + state["messages"])
    return {"messages": [response]}


# Build the graph with conditional summarization
summary_builder = StateGraph(MessagesState)
summary_builder.add_node("summarize", summarize_history)
summary_builder.add_node("chatbot", chatbot_node)
summary_builder.add_edge(START, "chatbot")
# NOTE: Summarization can be added as a pre-processing step.
# Here we keep it simple — summarize after the chatbot responds
# when the history gets too long.
summary_builder.add_conditional_edges("chatbot", should_summarize, {
    "summarize": "summarize",
    "chatbot": END,     # Not enough messages, skip summarization
})
summary_builder.add_edge("summarize", END)

summary_graph = summary_builder.compile(checkpointer=MemorySaver())


def demo_summarization():
    """Show the summarization pattern in action."""
    print("=== Demo: Summarization Node ===\n")

    config = {"configurable": {"thread_id": "summary-chat"}}

    turns = [
        "Hi, I'm Bob. I'm a data scientist.",
        "I mainly use Python and R.",
        "I'm working on a recommendation system.",
        "It uses collaborative filtering.",
        "The dataset has 1 million users.",
        "We're seeing cold start problems.",        # After this, > threshold
        "What approaches can help with cold start?", # Should trigger summarization
    ]

    for i, turn in enumerate(turns):
        result = summary_graph.invoke(
            {"messages": [HumanMessage(content=turn)]},
            config=config,
        )
        state = summary_graph.get_state(config)
        msg_count = len(state.values["messages"])
        ai_response = result["messages"][-1].content[:100]
        print(f"  Turn {i+1} ({msg_count} msgs): {turn}")
        print(f"    AI: {ai_response}")
        print()


# =============================================================================
# Run All Demos
# =============================================================================
if __name__ == "__main__":
    demo_trim_messages()
    print("=" * 60)
    demo_chatbot_trimming()
    print("=" * 60)
    demo_summarization()
