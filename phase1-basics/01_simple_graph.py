"""
Phase 1 - File 01: Simple Graph
================================
CONCEPT:  The most basic LangGraph pattern — a linear graph with nodes and edges.

WHAT YOU'LL LEARN:
  - Define a state schema with TypedDict
  - Create a StateGraph
  - Add nodes (Python functions that transform state)
  - Connect nodes with edges
  - Compile and invoke a graph

BUILDS ON: Nothing — this is the starting point.

RUN: python phase1-basics/01_simple_graph.py
"""

# === Setup: add repo root to path so we can import config.py ===
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from config import get_llm


# =============================================================================
# Step 1: Define Your State
# =============================================================================
# In LangGraph, "state" is a TypedDict that flows through the graph.
# Every node receives the FULL current state and returns a dict with
# only the fields it wants to update. LangGraph merges the updates
# back into the state automatically.
#
# Think of state as a shared data bag that all nodes can read/write.
#
# IMPORTANT: By default, returning a field REPLACES its value.
# If you want append behavior (e.g. for lists), you need "reducers" —
# covered in 03_conditional_edges.py.

class State(TypedDict):
    user_input: str   # The user's question
    response: str     # The LLM's answer (empty until call_llm runs)


# =============================================================================
# Step 2: Define Nodes
# =============================================================================
# A node is just a Python function that:
#   1. Takes the current state as its argument
#   2. Does some work (call an LLM, process data, whatever)
#   3. Returns a dict with the state fields to update
#
# Nodes are where ALL the actual logic lives. Edges are just wiring.

llm = get_llm()


def format_input(state: State) -> dict:
    """
    Node 1: Format the user's input.

    In a real app you might inject system prompts, add context from a
    database, etc. Here we just pass it through to keep things simple.
    """
    print(f"  [format_input] Received: '{state['user_input']}'")
    return {"user_input": state["user_input"]}


def call_llm(state: State) -> dict:
    """
    Node 2: Send the input to the LLM and store its response.
    """
    response = llm.invoke(state["user_input"])
    print(f"  [call_llm] Got response ({len(response.content)} chars)")
    return {"response": response.content}


# =============================================================================
# Step 3: Build the Graph
# =============================================================================
# A StateGraph is a directed graph where:
#   - Nodes are processing steps (the functions above)
#   - Edges define execution order
#   - State flows through every node in sequence
#
# Two special nodes:
#   START — where execution begins (you never define it, just edge FROM it)
#   END   — where execution stops  (you never define it, just edge TO it)
#
# VISUALIZATION:
#
#   START ──> format_input ──> call_llm ──> END

# Create the graph builder with our State schema
graph_builder = StateGraph(State)

# Add nodes: first arg is the name (used in edges), second is the function
graph_builder.add_node("format_input", format_input)
graph_builder.add_node("call_llm", call_llm)

# Wire them together with edges
graph_builder.add_edge(START, "format_input")
graph_builder.add_edge("format_input", "call_llm")
graph_builder.add_edge("call_llm", END)

# =============================================================================
# Step 4: Compile and Run
# =============================================================================
# compile() validates the graph structure (all nodes reachable, no dangling
# edges) and returns a CompiledGraph you can invoke.
#
# ALTERNATIVE APPROACHES:
#   - graph.stream()  — yields state updates after each node (see 04_streaming.py)
#   - graph.ainvoke() — async version of invoke
#   - graph.astream() — async version of stream

graph = graph_builder.compile()

# Print an ASCII diagram of the graph
print("=== Graph Structure ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 5: Run it
# =============================================================================
if __name__ == "__main__":
    # invoke() runs the full graph and returns the final state
    print("=== Running Graph ===")
    result = graph.invoke({"user_input": "What is LangGraph in one sentence?"})

    print(f"\n=== Final State ===")
    print(f"  user_input : {result['user_input']}")
    print(f"  response   : {result['response']}")
