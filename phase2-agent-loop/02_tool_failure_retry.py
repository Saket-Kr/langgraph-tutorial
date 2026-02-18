"""
Phase 2 - File 02: Tool Failure Handling & Retry
==================================================
CONCEPT:  Make the agent resilient when tools fail — catch errors,
          feed them back to the LLM, and let it self-correct.

WHAT YOU'LL LEARN:
  - Catching tool execution errors gracefully
  - Feeding error messages back to the LLM as ToolMessages
  - Retry counter in state to cap retries
  - How the LLM self-corrects after seeing an error
  - Deliberately flaky tools for testing resilience

BUILDS ON: 01_react_agent.py (the ReAct loop)

RUN: python phase2-agent-loop/02_tool_failure_retry.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import random
import operator
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from config import get_llm, fix_messages


# =============================================================================
# Step 1: Define Tools (Including a Flaky One)
# =============================================================================

@tool
def reliable_calculator(expression: str) -> str:
    """Evaluate a math expression. Always works. Use for basic arithmetic."""
    try:
        allowed = {"__builtins__": {}}
        return str(eval(expression, allowed))
    except Exception as e:
        return f"Error: {e}"


@tool
def flaky_api_call(query: str) -> str:
    """
    Search for information. WARNING: This API is unreliable and fails ~50% of the time.
    When it fails, try again with the same or a rephrased query.
    """
    # Simulate a flaky external API
    if random.random() < 0.5:
        raise ConnectionError(f"API timeout: service unavailable for query '{query}'")
    return f"Search results for '{query}': Found 3 relevant articles about the topic."


@tool
def strict_formatter(text: str, format_type: str) -> str:
    """
    Format text into a specific style.
    format_type must be one of: 'uppercase', 'lowercase', 'title'.
    Raises an error if format_type is invalid.
    """
    formatters = {
        "uppercase": str.upper,
        "lowercase": str.lower,
        "title": str.title,
    }
    if format_type not in formatters:
        raise ValueError(
            f"Invalid format_type '{format_type}'. Must be one of: {list(formatters.keys())}"
        )
    return formatters[format_type](text)


tools = [reliable_calculator, flaky_api_call, strict_formatter]
tool_map = {t.name: t for t in tools}


# =============================================================================
# Step 2: State with Retry Counter
# =============================================================================
# We extend MessagesState with a retry_count field that tracks how many
# times we've retried after errors. This prevents infinite retry loops.
#
# The retry_count uses operator.add as its reducer, meaning each node
# that returns {"retry_count": 1} increments the counter by 1.

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    retry_count: Annotated[int, operator.add]   # Accumulates via addition

MAX_RETRIES = 3


# =============================================================================
# Step 3: Nodes
# =============================================================================

llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(content="""You are a resilient assistant with access to tools.
If a tool call fails, read the error message carefully and try again.
You may rephrase your input or try different arguments.
If a tool keeps failing after multiple attempts, apologize and explain what happened.""")


def call_llm(state: AgentState) -> dict:
    """Call the LLM with the full message history."""
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(fix_messages(messages))

    if response.tool_calls:
        names = [tc["name"] for tc in response.tool_calls]
        print(f"  [call_llm] Tool calls: {names}")
    else:
        print(f"  [call_llm] Final response (no tool calls)")

    return {"messages": [response]}


def execute_tools(state: AgentState) -> dict:
    """
    Execute tools with error handling.

    When a tool raises an exception, we:
    1. Catch the error
    2. Wrap it in a ToolMessage with the error text
    3. Send it back to the LLM so it can self-correct
    4. Increment the retry counter

    This is the KEY difference from Phase 2/01 — errors become learning
    opportunities for the agent instead of crashes.
    """
    last_message = state["messages"][-1]
    tool_results = []
    errors_occurred = 0

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        print(f"  [execute_tools] Calling {tool_name}({tool_args})")

        try:
            # Attempt to execute the tool
            result = tool_map[tool_name].invoke(tool_args)
            print(f"  [execute_tools] Success: {result}")
            tool_results.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        except Exception as e:
            # Tool failed — send the error back to the LLM
            error_msg = f"TOOL ERROR ({type(e).__name__}): {str(e)}"
            print(f"  [execute_tools] FAILED: {error_msg}")
            errors_occurred += 1

            # The ToolMessage with error content lets the LLM see what went wrong.
            # A well-prompted LLM will try a different approach or retry.
            tool_results.append(
                ToolMessage(content=error_msg, tool_call_id=tool_call["id"])
            )

    return {
        "messages": tool_results,
        "retry_count": errors_occurred,   # Adds to the running total via reducer
    }


# =============================================================================
# Step 4: Router with Retry Awareness
# =============================================================================

def should_continue(state: AgentState) -> str:
    """
    Decide whether to continue, with retry limit enforcement.

    Three possible outcomes:
    1. No tool calls → END (LLM gave a final answer)
    2. Tool calls + under retry limit → execute_tools (continue looping)
    3. Tool calls + over retry limit → END (force stop to prevent infinite loop)
    """
    last_message = state["messages"][-1]

    # Check retry limit
    if state.get("retry_count", 0) >= MAX_RETRIES:
        print(f"  [should_continue] Retry limit ({MAX_RETRIES}) reached, forcing stop")
        return "end"

    # Check for tool calls
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "execute_tools"

    return "end"


# =============================================================================
# Step 5: Build the Graph
# =============================================================================

graph_builder = StateGraph(AgentState)
graph_builder.add_node("call_llm", call_llm)
graph_builder.add_node("execute_tools", execute_tools)
graph_builder.add_edge(START, "call_llm")
graph_builder.add_conditional_edges(
    "call_llm",
    should_continue,
    {"execute_tools": "execute_tools", "end": END},
)
graph_builder.add_edge("execute_tools", "call_llm")

graph = graph_builder.compile()

print("=== Tool Failure & Retry Agent ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 6: Test It
# =============================================================================
if __name__ == "__main__":

    # Test 1: Reliable tool (should work first try)
    print("=== Test 1: Reliable Calculator ===")
    result = graph.invoke({
        "messages": [HumanMessage(content="What is 256 * 384?")],
        "retry_count": 0,
    })
    print(f"  Answer: {result['messages'][-1].content}")
    print(f"  Total errors encountered: {result['retry_count']}\n")

    # Test 2: Flaky API (may need retries)
    print("=== Test 2: Flaky API (may retry) ===")
    random.seed(42)  # For reproducibility — remove for true randomness
    result = graph.invoke({
        "messages": [HumanMessage(content="Search for information about LangGraph")],
        "retry_count": 0,
    })
    print(f"  Answer: {result['messages'][-1].content}")
    print(f"  Total errors encountered: {result['retry_count']}\n")

    # Test 3: Invalid tool arguments (LLM should self-correct)
    print("=== Test 3: Strict Formatter (may get args wrong first) ===")
    result = graph.invoke({
        "messages": [HumanMessage(
            content="Format the text 'hello world' in uppercase using the formatter tool"
        )],
        "retry_count": 0,
    })
    print(f"  Answer: {result['messages'][-1].content}")
    print(f"  Total errors encountered: {result['retry_count']}\n")
