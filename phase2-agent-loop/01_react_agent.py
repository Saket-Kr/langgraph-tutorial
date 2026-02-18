"""
Phase 2 - File 01: ReAct Agent from Scratch
=============================================
CONCEPT:  Build a ReAct (Reason + Act) agent manually, without using
          create_react_agent or other helper abstractions.

WHAT YOU'LL LEARN:
  - The ReAct loop: LLM → decide → tool → loop back → stop
  - Writing your own tool execution node (instead of prebuilt ToolNode)
  - Conditional edges for looping vs. stopping
  - Max iteration guard to prevent infinite loops
  - How the agent "thinks" by reading tool results and re-reasoning

BUILDS ON: Phase 1 (StateGraph, edges, tools, MessagesState)

RUN: python phase2-agent-loop/01_react_agent.py

ARCHITECTURE:
  START ──> call_llm ──> should_continue? ──┬──> execute_tools ──> call_llm (loop)
                                            └──> END (no more tool calls)
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
from typing import Annotated
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from config import get_llm, fix_messages


# =============================================================================
# Step 1: Define Tools
# =============================================================================
# These are the tools our agent can use. Each tool is a function the LLM
# can decide to call during its reasoning loop.

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression. Supports basic arithmetic.
    Examples: '2 + 3', '10 * 5', '100 / 4', '2 ** 8'
    """
    try:
        # Using eval with a restricted namespace for safety
        allowed = {"__builtins__": {}}
        result = eval(expression, allowed)
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def string_length(text: str) -> int:
    """Count the number of characters in a text string."""
    return len(text)


@tool
def reverse_string(text: str) -> str:
    """Reverse a text string. Example: 'hello' -> 'olleh'."""
    return text[::-1]


tools = [calculator, string_length, reverse_string]

# Create a lookup dict so we can find tools by name during execution
tool_map = {t.name: t for t in tools}


# =============================================================================
# Step 2: Set Up the LLM with Tools Bound
# =============================================================================
# bind_tools tells the LLM about available tools. The LLM then decides
# whether to call a tool (and which one) or just respond directly.
#
# WHY WE DO THIS MANUALLY:
# Phase 1 used the prebuilt ToolNode which handles tool execution
# automatically. Here we write our own execution logic so we understand
# exactly what's happening and can customize behavior (error handling,
# retry logic, logging, etc.).

llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

# System prompt that guides the agent's behavior
SYSTEM_PROMPT = SystemMessage(content="""You are a helpful assistant with access to tools.
When you need to perform calculations, measure strings, or reverse text, use the appropriate tool.
Always use tools when they're relevant — don't try to compute things in your head.
After getting a tool result, provide a clear final answer to the user.""")

# Maximum number of reasoning loops before we force-stop the agent
# This is a safety guard against infinite loops.
MAX_ITERATIONS = 10


# =============================================================================
# Step 3: Define the LLM Node
# =============================================================================
# This node calls the LLM with the full message history.
# The LLM can either:
#   a) Return a regular text response (no tool calls) → we're done
#   b) Return one or more tool_calls → we need to execute them

def call_llm(state: MessagesState) -> dict:
    """
    Call the LLM with the current message history.

    The LLM decides whether to use a tool or respond directly.
    Its response (with or without tool_calls) is appended to messages.
    """
    # Prepend the system prompt to guide behavior
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(fix_messages(messages))

    # Log what the LLM decided
    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        print(f"  [call_llm] Decided to call tools: {tool_names}")
    else:
        print(f"  [call_llm] Responding directly (no tool calls)")

    return {"messages": [response]}


# =============================================================================
# Step 4: Define the Router (Should We Continue Looping?)
# =============================================================================
# This is the conditional edge function. After every LLM call, we check:
#   - Did the LLM request any tool calls? → continue to execute_tools
#   - Did the LLM just respond with text? → we're done, go to END
#
# We also count iterations to prevent infinite loops.
#
# WHY THIS MATTERS:
# This is the heart of the ReAct pattern. The agent loops between
# "thinking" (LLM) and "acting" (tools) until it has enough information
# to answer. The router controls when to stop.

def should_continue(state: MessagesState) -> str:
    """
    Decide whether to continue the agent loop or stop.

    Returns:
        "execute_tools" if the LLM wants to call tools
        "end" if the LLM is done reasoning
    """
    last_message = state["messages"][-1]

    # Count how many LLM calls we've made (safety guard)
    llm_call_count = sum(
        1 for msg in state["messages"]
        if hasattr(msg, "tool_calls")  # AIMessages have this attribute
    )

    if llm_call_count >= MAX_ITERATIONS:
        print(f"  [should_continue] Hit max iterations ({MAX_ITERATIONS}), stopping")
        return "end"

    # If the LLM returned tool calls, we need to execute them
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "execute_tools"

    # Otherwise, the LLM gave a final answer
    return "end"


# =============================================================================
# Step 5: Define the Tool Execution Node
# =============================================================================
# This is where we MANUALLY execute the tools the LLM requested.
# For each tool_call in the LLM's response:
#   1. Look up the tool by name
#   2. Call it with the provided arguments
#   3. Wrap the result in a ToolMessage
#   4. Append all ToolMessages to state
#
# The ToolMessage includes a tool_call_id that links it back to the
# original request, so the LLM knows which result goes with which call.
#
# COMPARISON WITH PREBUILT ToolNode:
#   ToolNode does all of this automatically, but you can't customize it.
#   Writing it manually lets you add logging, error handling, retry logic,
#   result transformation, etc.

def execute_tools(state: MessagesState) -> dict:
    """
    Execute all tool calls from the last LLM message.

    Returns ToolMessages with the results, which get appended to
    the conversation so the LLM can see them on the next loop.
    """
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"  [execute_tools] Running {tool_name}({tool_args})")

        # Look up and execute the tool
        if tool_name in tool_map:
            result = tool_map[tool_name].invoke(tool_args)
        else:
            result = f"Error: Unknown tool '{tool_name}'"

        print(f"  [execute_tools] Result: {result}")

        # Wrap the result in a ToolMessage
        # tool_call_id links this result back to the original request
        tool_results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": tool_results}


# =============================================================================
# Step 6: Assemble the Graph
# =============================================================================
# The ReAct loop:
#
#   START ──> call_llm ──> should_continue ──┬──> execute_tools ──┐
#                                            │                    │
#                                            │    (loop back)     │
#                                            │    ┌───────────────┘
#                                            │    v
#                                            │  call_llm
#                                            │
#                                            └──> END

graph_builder = StateGraph(MessagesState)

# Add nodes
graph_builder.add_node("call_llm", call_llm)
graph_builder.add_node("execute_tools", execute_tools)

# Entry point
graph_builder.add_edge(START, "call_llm")

# After LLM, conditionally route
graph_builder.add_conditional_edges(
    "call_llm",
    should_continue,
    {
        "execute_tools": "execute_tools",   # Tools needed → execute them
        "end": END,                          # No tools → done
    },
)

# After tool execution, loop back to LLM
graph_builder.add_edge("execute_tools", "call_llm")

graph = graph_builder.compile()

print("=== ReAct Agent Graph ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 7: Test the Agent
# =============================================================================
if __name__ == "__main__":

    # Test 1: Simple tool use (single loop)
    print("=== Test 1: Calculator ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What is 2^10 + 3^5?")]
    })
    print(f"  Final answer: {result['messages'][-1].content}\n")

    # Test 2: Multiple tools in sequence
    print("=== Test 2: Multiple Tools ===")
    result = graph.invoke({
        "messages": [HumanMessage(
            content="How many characters are in the word 'LangGraph', and what is it reversed?"
        )]
    })
    print(f"  Final answer: {result['messages'][-1].content}\n")

    # Test 3: No tools needed
    print("=== Test 3: No Tools Needed ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What is the capital of Japan?")]
    })
    print(f"  Final answer: {result['messages'][-1].content}\n")

    # Test 4: Multi-step reasoning
    print("=== Test 4: Multi-Step ===")
    result = graph.invoke({
        "messages": [HumanMessage(
            content="Calculate 15 * 7, then tell me how many digits are in the result."
        )]
    })
    print(f"  Final answer: {result['messages'][-1].content}\n")
