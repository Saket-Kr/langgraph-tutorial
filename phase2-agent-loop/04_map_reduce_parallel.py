"""
Phase 2 - File 04: Map-Reduce / Parallel Execution
=====================================================
CONCEPT:  Execute multiple tasks in parallel using the Send API,
          then aggregate results. This is the fan-out/fan-in pattern.

WHAT YOU'LL LEARN:
  - The Send API for dynamic parallel dispatch
  - Fan-out: dispatch N tasks to worker nodes
  - Fan-in: aggregate results with a reducer (operator.add)
  - How to use add_conditional_edges with Send
  - Comparing parallel vs. sequential execution time

BUILDS ON: 01_react_agent.py (graph loops), 03_subgraph_composition.py

RUN: python phase2-agent-loop/04_map_reduce_parallel.py

ARCHITECTURE:
  START ──> generate_topics ──> [Send to worker for EACH topic] ──> aggregate ──> END

  The Send API dispatches multiple copies of the "worker" node
  in parallel, one per topic. Results accumulate via a list reducer.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import time
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from config import get_llm


llm = get_llm()


# =============================================================================
# Step 1: Define State
# =============================================================================
# The key pattern here is the `section_results` field with an operator.add
# reducer. When multiple parallel worker nodes each return a list item,
# the reducer CONCATENATES all of them into a single list.
#
# Without the reducer, each worker would REPLACE the field, and you'd
# only get the result from the last worker to finish.

class MapReduceState(TypedDict):
    topic: str                                                    # The main topic
    subtopics: list[str]                                          # Generated subtopics (map targets)
    section_results: Annotated[list[str], operator.add]           # Results from parallel workers
    final_report: str                                             # Aggregated output


# Each worker node receives its own isolated state via Send.
# This is a SEPARATE state schema — one per parallel task.
class WorkerState(TypedDict):
    subtopic: str                                                 # The specific subtopic to research
    section_results: Annotated[list[str], operator.add]           # Worker appends its result here


# =============================================================================
# Step 2: Define Nodes
# =============================================================================

def generate_subtopics(state: MapReduceState) -> dict:
    """
    MAP PHASE (Step 1): Break the main topic into subtopics.

    The LLM generates a list of subtopics. Each subtopic will be
    processed by a separate worker node in parallel.
    """
    from pydantic import BaseModel, Field

    class Subtopics(BaseModel):
        """A list of subtopics to research."""
        subtopics: list[str] = Field(
            description="List of 3-4 subtopics to research about the main topic"
        )

    # method="function_calling" uses tool_calls under the hood, which is
    # more compatible with OpenAI-compatible servers than the default
    # "json_schema" method that requires native structured output support.
    structured_llm = llm.with_structured_output(Subtopics, method="function_calling")
    result = structured_llm.invoke(
        f"Break this topic into 3-4 distinct subtopics for research: '{state['topic']}'. "
        f"Each subtopic should cover a different aspect."
    )

    print(f"  [generate_subtopics] Created {len(result.subtopics)} subtopics:")
    for i, st in enumerate(result.subtopics):
        print(f"    {i+1}. {st}")

    return {"subtopics": result.subtopics}


def research_worker(state: WorkerState) -> dict:
    """
    MAP PHASE (Step 2): Process ONE subtopic.

    This node runs in PARALLEL — one instance per subtopic.
    Each instance gets its own WorkerState via Send.
    """
    subtopic = state["subtopic"]
    print(f"  [worker] Researching: '{subtopic}'")

    response = llm.invoke(
        f"Write a brief section (2-3 sentences) about: {subtopic}"
    )

    # Return as a single-element list — operator.add will concatenate
    # all workers' results into the parent's section_results list.
    return {
        "section_results": [f"## {subtopic}\n{response.content}"],
    }


def aggregate_results(state: MapReduceState) -> dict:
    """
    REDUCE PHASE: Combine all parallel worker results into a final report.

    By the time this node runs, section_results contains the output
    from ALL worker nodes, concatenated by the operator.add reducer.
    """
    sections = state["section_results"]
    print(f"  [aggregate] Combining {len(sections)} sections")

    combined = "\n\n".join(sections)
    response = llm.invoke(
        f"You have the following research sections. Write a brief introduction "
        f"and conclusion to tie them together. Keep the sections as-is.\n\n{combined}"
    )

    return {"final_report": response.content}


# =============================================================================
# Step 3: The Routing Function with Send
# =============================================================================
# This is where the magic happens. Instead of returning a single node name,
# we return a list of Send objects. Each Send dispatches a parallel task
# to a worker node with its own state.
#
# Send takes:
#   1. The target node name (the worker)
#   2. The state to send to that node
#
# LangGraph runs all Send targets in parallel, collects their outputs,
# and merges them back into the parent state using reducers.
#
# IMPORTANT: The number of Send objects is DYNAMIC — it depends on
# how many subtopics were generated. This is what makes Send powerful:
# you can fan out to any number of parallel tasks at runtime.

def dispatch_workers(state: MapReduceState) -> list[Send]:
    """Create a Send for each subtopic → parallel worker execution."""
    sends = []
    for subtopic in state["subtopics"]:
        sends.append(
            Send(
                "research_worker",             # Target node
                {"subtopic": subtopic},         # State for this worker
            )
        )
    print(f"  [dispatch] Sending {len(sends)} parallel tasks")
    return sends


# =============================================================================
# Step 4: Build the Graph
# =============================================================================
# GRAPH VISUALIZATION:
#
#   START ──> generate_subtopics ──> [Send] ──> research_worker (×N) ──> aggregate ──> END
#                                      │              │
#                                      │   (parallel)  │
#                                      └──> worker 1 ──┤
#                                      └──> worker 2 ──┤
#                                      └──> worker 3 ──┘

graph_builder = StateGraph(MapReduceState)

# Add nodes
graph_builder.add_node("generate_subtopics", generate_subtopics)
graph_builder.add_node("research_worker", research_worker)
graph_builder.add_node("aggregate", aggregate_results)

# Entry
graph_builder.add_edge(START, "generate_subtopics")

# After generating subtopics, dispatch workers in parallel
# add_conditional_edges with a function that returns Send objects
# triggers parallel execution.
graph_builder.add_conditional_edges("generate_subtopics", dispatch_workers)

# All workers feed into aggregate
graph_builder.add_edge("research_worker", "aggregate")

# Aggregate leads to END
graph_builder.add_edge("aggregate", END)

graph = graph_builder.compile()

print("=== Map-Reduce Graph ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 5: Run It
# =============================================================================
if __name__ == "__main__":
    print("=== Map-Reduce Parallel Execution ===\n")

    start_time = time.time()

    result = graph.invoke({
        "topic": "Key concepts in distributed systems",
        "subtopics": [],
        "section_results": [],
        "final_report": "",
    })

    elapsed = time.time() - start_time

    print(f"\n=== Final Report ===")
    print(result["final_report"])

    print(f"\n=== Execution Stats ===")
    print(f"  Subtopics processed : {len(result['subtopics'])}")
    print(f"  Sections generated  : {len(result['section_results'])}")
    print(f"  Total time          : {elapsed:.2f}s")

    # NOTE ON PARALLELISM:
    # Whether the workers truly run in parallel depends on the LangGraph
    # executor. By default, LangGraph runs Send targets concurrently.
    # If each worker takes ~2s and you have 3 workers:
    #   Sequential: ~6s
    #   Parallel:   ~2s
    # The actual speedup depends on the LLM server's concurrency support.
