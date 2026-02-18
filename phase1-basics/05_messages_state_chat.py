"""
Phase 1 - File 05: MessagesState & Multi-Turn Chat
=====================================================
CONCEPT:  Use the built-in MessagesState for chat-style applications
          where messages accumulate over multiple turns.

WHAT YOU'LL LEARN:
  - MessagesState and its built-in add_messages reducer
  - How messages automatically accumulate (append, not replace)
  - HumanMessage, AIMessage, SystemMessage types
  - Building an interactive multi-turn chatbot
  - Inspecting the full message history in state

BUILDS ON: 01_simple_graph.py, 02_tool_node.py

RUN: python phase1-basics/05_messages_state_chat.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from config import get_llm


# =============================================================================
# Step 1: Understanding MessagesState
# =============================================================================
# MessagesState is a pre-defined TypedDict that looks like this:
#
#   class MessagesState(TypedDict):
#       messages: Annotated[list[AnyMessage], add_messages]
#
# The key feature is the `add_messages` reducer. When a node returns
# {"messages": [new_message]}, the new message is APPENDED to the list
# (not replaced). This is exactly what you want for chat: each turn
# adds a message, and the full history is preserved.
#
# WHAT add_messages DOES:
#   - Appends new messages to the existing list
#   - If a message has the same ID as an existing one, it UPDATES it
#   - Handles deduplication automatically
#
# WHEN TO USE MessagesState:
#   - Chat applications (most common use case)
#   - Any graph where you need message history
#   - When using tool calling (tool results are messages too)
#
# WHEN TO USE A CUSTOM STATE INSTEAD:
#   - When you need additional fields beyond messages
#   - When you need different accumulation patterns
#   - Tip: You can extend MessagesState by subclassing it
#
# EXAMPLE of extending:
#   class MyState(MessagesState):
#       user_name: str
#       session_id: str


# =============================================================================
# Step 2: Build a Simple Chatbot Graph
# =============================================================================
# The simplest possible chatbot: one node that calls the LLM.
#
#   START ──> chatbot ──> END
#
# Each invocation adds a HumanMessage + AIMessage to the state.

llm = get_llm()


def chatbot(state: MessagesState) -> dict:
    """
    The chatbot node: pass the full message history to the LLM.

    The LLM sees ALL previous messages (human + AI) so it maintains
    context across the conversation. This is the simplest possible
    chat pattern.
    """
    response = llm.invoke(state["messages"])
    # Return as a list — add_messages will append it
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()


# =============================================================================
# Step 3: Single-Turn Usage
# =============================================================================
def demo_single_turn():
    """Show how a single invocation works with MessagesState."""
    print("=== Single Turn ===\n")

    result = graph.invoke({
        "messages": [HumanMessage(content="What is Python?")]
    })

    # The result contains the full message list
    print(f"  Messages in state: {len(result['messages'])}")
    for msg in result["messages"]:
        role = msg.__class__.__name__
        content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
        print(f"  [{role}] {content}")
    print()


# =============================================================================
# Step 4: Multi-Turn Conversation (Manual History)
# =============================================================================
# IMPORTANT: By default, each invoke() call starts fresh — there's no
# automatic memory between calls. To have a multi-turn conversation,
# you must pass the full message history each time.
#
# This is by design: it keeps the graph stateless and predictable.
# For automatic persistence across calls, use Checkpointing (Phase 3).

def demo_multi_turn():
    """Show how to maintain conversation history across multiple turns."""
    print("=== Multi-Turn Conversation (Manual History) ===\n")

    # We'll manually accumulate messages across turns
    conversation = [
        SystemMessage(content="You are a helpful assistant. Keep answers brief (1-2 sentences)."),
    ]

    turns = [
        "What's the largest planet in our solar system?",
        "How many moons does it have?",          # Requires context from turn 1
        "Which is the most interesting one?",     # Requires context from turn 2
    ]

    for user_input in turns:
        # Add the user's message
        conversation.append(HumanMessage(content=user_input))

        # Invoke with the full history
        result = graph.invoke({"messages": conversation})

        # Get the AI's response (the last message in the result)
        ai_message = result["messages"][-1]

        # Add the AI's response to our history for the next turn
        conversation.append(ai_message)

        print(f"  Human: {user_input}")
        print(f"  AI:    {ai_message.content}")
        print()

    # Show the full conversation at the end
    print(f"  Total messages in history: {len(conversation)}")
    print(f"  (1 system + {len(turns)} human + {len(turns)} AI)")


# =============================================================================
# Step 5: Interactive Chat Loop
# =============================================================================
def demo_interactive_chat():
    """
    Interactive chatbot — type messages and chat with the LLM.
    Type 'quit' to exit, 'history' to see the full message list.
    """
    print("=== Interactive Chat ===")
    print("Type your message (or 'quit' to exit, 'history' to see messages)\n")

    conversation = [
        SystemMessage(content="You are a helpful assistant. Be concise."),
    ]

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "history":
            print(f"\n  --- Message History ({len(conversation)} messages) ---")
            for i, msg in enumerate(conversation):
                role = msg.__class__.__name__
                content = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
                print(f"  [{i}] {role}: {content}")
            print()
            continue

        if not user_input:
            continue

        conversation.append(HumanMessage(content=user_input))
        result = graph.invoke({"messages": conversation})
        ai_message = result["messages"][-1]
        conversation.append(ai_message)
        print(f"AI: {ai_message.content}\n")


# =============================================================================
# Run Demos
# =============================================================================
if __name__ == "__main__":
    demo_single_turn()
    print("=" * 60)
    demo_multi_turn()
    print("=" * 60)
    # Uncomment below for interactive mode:
    # demo_interactive_chat()
