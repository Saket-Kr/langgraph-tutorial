"""
Phase 1 - File 03: Conditional Edges & Reducers
=================================================
CONCEPT:  Route execution to different nodes based on state values,
          and control how state updates merge with reducers.

WHAT YOU'LL LEARN:
  - add_conditional_edges() for dynamic routing
  - Writing a router function
  - Annotated reducers (operator.add for list appending)
  - How state merging works (replace vs. append)

BUILDS ON: 01_simple_graph.py, 02_tool_node.py

RUN: python phase1-basics/03_conditional_edges.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from config import get_llm


# =============================================================================
# Step 1: State with Reducers
# =============================================================================
# By default, when a node returns {"field": value}, the field is REPLACED.
# But sometimes you want to APPEND instead of replace — e.g., building up
# a list of log entries, or accumulating results from multiple branches.
#
# Reducers control this behavior. You declare them using Annotated:
#
#   field: Annotated[list, operator.add]
#
# This tells LangGraph: "when a node returns a value for this field,
# ADD it to the existing list instead of replacing."
#
# COMMON REDUCERS:
#   operator.add   — concatenates lists (most common)
#   custom function — any fn(existing, new) -> merged
#
# GOTCHA: With operator.add, both the existing value AND the returned value
# must be lists. So you return {"log": ["new entry"]} not {"log": "new entry"}.

class State(TypedDict):
    text: str                                         # The input text (replaced each time)
    classification: str                               # The classification result
    log: Annotated[list[str], operator.add]            # Append-only log of what happened
    response: str                                     # Final response


# =============================================================================
# Step 2: Define Nodes for Each Branch
# =============================================================================
llm = get_llm()


def classify(state: State) -> dict:
    """
    Node: Classify the input text as 'technical', 'creative', or 'general'.

    Uses the LLM with structured output to get a clean classification.
    """
    # We use with_structured_output to get a clean, typed response.
    # This asks the LLM to return a specific schema instead of free text.
    #
    # ALTERNATIVE: You could parse the LLM's text response manually,
    # but structured output is more reliable and less error-prone.
    from pydantic import BaseModel, Field

    class Classification(BaseModel):
        """Classify the user's text into a category."""
        category: str = Field(
            description="One of: 'technical', 'creative', or 'general'"
        )

    structured_llm = llm.with_structured_output(Classification)
    result = structured_llm.invoke(
        f"Classify this text into exactly one category "
        f"(technical, creative, or general): '{state['text']}'"
    )
    category = result.category.lower().strip()

    # Normalize — if the LLM returns something unexpected, default to 'general'
    if category not in ("technical", "creative", "general"):
        category = "general"

    print(f"  [classify] Category: {category}")
    return {
        "classification": category,
        "log": [f"Classified as: {category}"],  # Note: this is a LIST (for the reducer)
    }


def handle_technical(state: State) -> dict:
    """Node: Handle technical questions with a detailed, precise response."""
    response = llm.invoke(
        f"You are a senior engineer. Give a precise technical answer to: {state['text']}"
    )
    print(f"  [handle_technical] Responded")
    return {
        "response": response.content,
        "log": ["Routed to technical handler"],
    }


def handle_creative(state: State) -> dict:
    """Node: Handle creative requests with an imaginative response."""
    response = llm.invoke(
        f"You are a creative writer. Respond imaginatively to: {state['text']}"
    )
    print(f"  [handle_creative] Responded")
    return {
        "response": response.content,
        "log": ["Routed to creative handler"],
    }


def handle_general(state: State) -> dict:
    """Node: Handle general questions with a balanced response."""
    response = llm.invoke(
        f"Give a helpful, balanced answer to: {state['text']}"
    )
    print(f"  [handle_general] Responded")
    return {
        "response": response.content,
        "log": ["Routed to general handler"],
    }


# =============================================================================
# Step 3: Define the Router Function
# =============================================================================
# A router function takes state and returns the NAME of the next node.
# It's used with add_conditional_edges() to create dynamic branching.
#
# The router must return one of the node names you've added to the graph,
# or END to stop execution.
#
# IMPORTANT: The router does NOT modify state. It only reads state and
# decides where to go. All state changes happen in nodes.

def route_by_classification(state: State) -> str:
    """Route to the appropriate handler based on classification."""
    classification = state["classification"]
    if classification == "technical":
        return "handle_technical"
    elif classification == "creative":
        return "handle_creative"
    else:
        return "handle_general"


# =============================================================================
# Step 4: Build the Graph with Conditional Edges
# =============================================================================
# GRAPH VISUALIZATION:
#
#                          ┌─> handle_technical ─┐
#   START ──> classify ──> ├─> handle_creative  ─├──> END
#                          └─> handle_general   ─┘

graph_builder = StateGraph(State)

# Add all nodes
graph_builder.add_node("classify", classify)
graph_builder.add_node("handle_technical", handle_technical)
graph_builder.add_node("handle_creative", handle_creative)
graph_builder.add_node("handle_general", handle_general)

# START always goes to classify first
graph_builder.add_edge(START, "classify")

# After classify, route conditionally based on the classification
# add_conditional_edges takes:
#   1. Source node name
#   2. Router function (returns next node name)
graph_builder.add_conditional_edges("classify", route_by_classification)

# All handlers lead to END
graph_builder.add_edge("handle_technical", END)
graph_builder.add_edge("handle_creative", END)
graph_builder.add_edge("handle_general", END)

graph = graph_builder.compile()

print("=== Graph Structure ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 5: Test with Different Inputs
# =============================================================================
if __name__ == "__main__":
    test_inputs = [
        "Explain how a hash map works internally",
        "Write me a haiku about the ocean",
        "What's a good book to read?",
    ]

    for text in test_inputs:
        print(f"=== Input: '{text}' ===")
        result = graph.invoke({
            "text": text,
            "classification": "",
            "log": [],   # Must initialize list fields for the reducer
            "response": "",
        })
        print(f"  Classification : {result['classification']}")
        print(f"  Response       : {result['response'][:120]}...")
        print(f"  Log            : {result['log']}")
        print()
