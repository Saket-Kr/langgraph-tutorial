"""
Phase 1 - File 02: Tool Node
==============================
CONCEPT:  Give the LLM access to tools (functions it can call).

WHAT YOU'LL LEARN:
  - Define tools with the @tool decorator
  - Bind tools to an LLM with bind_tools()
  - Use the prebuilt ToolNode to execute tool calls
  - Use tools_condition for routing (LLM decided to call a tool or not)

BUILDS ON: 01_simple_graph.py (StateGraph, nodes, edges)

RUN: python phase1-basics/02_tool_node.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from config import get_llm, fix_messages


# =============================================================================
# Step 1: Define Tools
# =============================================================================
# A "tool" is a Python function the LLM can choose to call.
# The @tool decorator converts a function into a LangChain Tool object,
# which includes the function's name, description, and parameter schema.
#
# The LLM sees the tool's docstring and parameter types to decide
# WHEN and HOW to call it. Good docstrings = better tool usage.
#
# ALTERNATIVE: You can also define tools with the Tool class directly,
# or use Pydantic models for complex input schemas. The @tool decorator
# is the simplest approach.

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together. Use this when asked to add or sum numbers."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers. Use this for multiplication tasks."""
    return a * b


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Returns a short weather summary."""
    # In a real app, this would call a weather API.
    # For this demo we return a static response.
    return f"The weather in {city} is 22°C and sunny."


# Collect all tools into a list
tools = [add, multiply, get_weather]


# =============================================================================
# Step 2: Bind Tools to the LLM
# =============================================================================
# bind_tools() tells the LLM about available tools. After binding:
#   - The LLM can decide to return a tool_call instead of plain text
#   - The tool_call contains the tool name and arguments
#   - We then execute the tool and feed the result back
#
# Under the hood, bind_tools converts each tool's schema into the
# OpenAI function-calling format and attaches it to every LLM request.

llm = get_llm()
llm_with_tools = llm.bind_tools(tools)


# =============================================================================
# Step 3: Define the LLM Node
# =============================================================================
# We use MessagesState here — a built-in state that has a single field
# `messages` (a list) with an auto-append reducer. Every message we return
# gets appended to the list rather than replacing it.
#
# This is the standard pattern for chat-based graphs. We'll dive deeper
# into MessagesState in 05_messages_state_chat.py.

def call_llm(state: MessagesState) -> dict:
    """Call the LLM with the full message history + tool definitions."""
    # fix_messages patches empty-content AI messages that have tool_calls —
    # some OpenAI-compatible servers can't handle content="" alongside tool_calls.
    response = llm_with_tools.invoke(fix_messages(state["messages"]))
    # Return the AI message — MessagesState auto-appends it to the list
    return {"messages": [response]}


# =============================================================================
# Step 4: Build the Graph with Tool Routing
# =============================================================================
# The key pattern here is:
#
#   START ──> call_llm ──> [tools_condition] ──> tools ──> call_llm ──> ...
#                                │
#                                └──> END (if no tool calls)
#
# tools_condition is a prebuilt function that checks if the LLM's
# response contains tool_calls:
#   - If yes → route to "tools" node
#   - If no  → route to END
#
# ToolNode is a prebuilt node that:
#   1. Reads tool_calls from the last AI message
#   2. Executes each tool
#   3. Returns ToolMessage(s) with the results
#
# The graph then loops back to call_llm, which sees the tool results
# and can either call more tools or give a final answer.

graph_builder = StateGraph(MessagesState)

# Add the LLM node
graph_builder.add_node("call_llm", call_llm)

# Add the ToolNode — it automatically executes whatever tools the LLM requested
# ALTERNATIVE: You could write your own tool-execution node for more control
# (we do exactly that in Phase 2). ToolNode is the convenient shortcut.
graph_builder.add_node("tools", ToolNode(tools))

# Wire it up
graph_builder.add_edge(START, "call_llm")

# Conditional edge: after call_llm, check if tools were called
# tools_condition returns "tools" if tool_calls exist, END otherwise
graph_builder.add_conditional_edges("call_llm", tools_condition)

# After tools execute, loop back to the LLM so it can see the results
graph_builder.add_edge("tools", "call_llm")

graph = graph_builder.compile()

print("=== Graph Structure ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 5: Test It
# =============================================================================
if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    # Test 1: A question that requires a tool
    print("=== Test 1: Tool Call (add) ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What is 42 + 17?")]
    })
    # Print the full message flow
    for msg in result["messages"]:
        print(f"  {msg.__class__.__name__}: {msg.content}")
    print()

    # Test 2: A question that does NOT need a tool
    print("=== Test 2: No Tool Needed ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What is the capital of France?")]
    })
    for msg in result["messages"]:
        print(f"  {msg.__class__.__name__}: {msg.content}")
    print()

    # Test 3: A question that uses a different tool
    print("=== Test 3: Tool Call (weather) ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What's the weather in Tokyo?")]
    })
    for msg in result["messages"]:
        print(f"  {msg.__class__.__name__}: {msg.content}")
