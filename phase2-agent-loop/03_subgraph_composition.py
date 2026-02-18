"""
Phase 2 - File 03: Subgraph Composition
=========================================
CONCEPT:  Build small, reusable graphs and compose them into larger
          systems. Each subgraph is an independent unit with its own
          state, nodes, and edges.

WHAT YOU'LL LEARN:
  - Creating self-contained subgraphs
  - Using a compiled graph as a node in a parent graph
  - State mapping between parent and child graphs
  - When to use subgraphs vs. regular nodes

BUILDS ON: 01_react_agent.py (graph structure)

RUN: python phase2-agent-loop/03_subgraph_composition.py

ARCHITECTURE:
  Parent graph:
    START ──> research_subgraph ──> writer_subgraph ──> END

  Research subgraph (internal):
    START ──> generate_queries ──> gather_findings ──> END

  Writer subgraph (internal):
    START ──> write_draft ──> polish ──> END
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from config import get_llm


llm = get_llm()


# =============================================================================
# Step 1: Define State Schemas
# =============================================================================
# Each subgraph can have its OWN state schema. The parent graph has a
# schema that encompasses data flowing between subgraphs.
#
# IMPORTANT: When a subgraph is used as a node, LangGraph automatically
# maps overlapping field names between parent and child states.
# Fields with the SAME NAME are passed through; others are isolated.
#
# DESIGN CHOICE:
#   - Same field names = data flows automatically between parent and child
#   - Different field names = you need explicit state mapping
#   - Here we use overlapping names for simplicity

# --- Parent Graph State ---
class PipelineState(TypedDict):
    topic: str            # Input: what to research and write about
    queries: str          # Output of research: the search queries generated
    findings: str         # Output of research: the gathered findings
    draft: str            # Output of writer: the first draft
    final_report: str     # Output of writer: the polished report


# --- Research Subgraph State ---
# Shares 'topic', 'queries', and 'findings' with parent
class ResearchState(TypedDict):
    topic: str
    queries: str
    findings: str


# --- Writer Subgraph State ---
# Shares 'findings', 'draft', and 'final_report' with parent
class WriterState(TypedDict):
    findings: str
    draft: str
    final_report: str


# =============================================================================
# Step 2: Build the Research Subgraph
# =============================================================================
# This subgraph handles the "research" phase:
#   generate_queries → gather_findings
#
# It takes a topic and produces findings.

def generate_queries(state: ResearchState) -> dict:
    """Generate search queries based on the topic."""
    response = llm.invoke(
        f"Generate 3 concise search queries to research this topic: '{state['topic']}'. "
        f"Return just the queries, one per line."
    )
    print(f"  [research/generate_queries] Generated queries")
    return {"queries": response.content}


def gather_findings(state: ResearchState) -> dict:
    """Simulate gathering research findings based on the queries."""
    response = llm.invoke(
        f"Based on these search queries:\n{state['queries']}\n\n"
        f"Write 3-4 key findings about '{state['topic']}'. Be factual and concise."
    )
    print(f"  [research/gather_findings] Gathered findings")
    return {"findings": response.content}


# Build and compile the research subgraph
research_builder = StateGraph(ResearchState)
research_builder.add_node("generate_queries", generate_queries)
research_builder.add_node("gather_findings", gather_findings)
research_builder.add_edge(START, "generate_queries")
research_builder.add_edge("generate_queries", "gather_findings")
research_builder.add_edge("gather_findings", END)
research_subgraph = research_builder.compile()


# =============================================================================
# Step 3: Build the Writer Subgraph
# =============================================================================
# This subgraph handles the "writing" phase:
#   write_draft → polish
#
# It takes findings and produces a final report.

def write_draft(state: WriterState) -> dict:
    """Write a first draft based on the research findings."""
    response = llm.invoke(
        f"Write a short report (3-4 paragraphs) based on these findings:\n"
        f"{state['findings']}"
    )
    print(f"  [writer/write_draft] Draft written")
    return {"draft": response.content}


def polish(state: WriterState) -> dict:
    """Polish the draft into a final, well-structured report."""
    response = llm.invoke(
        f"Polish and improve this draft. Make it clear, concise, and well-structured. "
        f"Add a title.\n\nDraft:\n{state['draft']}"
    )
    print(f"  [writer/polish] Report finalized")
    return {"final_report": response.content}


# Build and compile the writer subgraph
writer_builder = StateGraph(WriterState)
writer_builder.add_node("write_draft", write_draft)
writer_builder.add_node("polish", polish)
writer_builder.add_edge(START, "write_draft")
writer_builder.add_edge("write_draft", "polish")
writer_builder.add_edge("polish", END)
writer_subgraph = writer_builder.compile()


# =============================================================================
# Step 4: Compose into the Parent Graph
# =============================================================================
# Now we plug both subgraphs into a parent graph as nodes.
# When you pass a compiled graph as a node, LangGraph:
#   1. Maps parent state fields → child state fields (by name)
#   2. Runs the entire child graph
#   3. Maps child output fields → parent state fields (by name)
#
# ALTERNATIVE APPROACHES:
#   1. Regular functions — simpler but no internal structure/reusability
#   2. Subgraphs — modular, reusable, independently testable
#   3. Agent-as-tool — wrap a graph as a tool (covered in Phase 5)
#
# USE SUBGRAPHS WHEN:
#   - You want modularity (test each piece independently)
#   - You need to reuse the same subgraph in multiple parent graphs
#   - The sub-workflow is complex enough to warrant its own graph
#
# USE REGULAR FUNCTIONS WHEN:
#   - The logic is simple (1-2 steps)
#   - You don't need to reuse it
#   - You don't need the subgraph to have its own streaming/debugging

pipeline_builder = StateGraph(PipelineState)

# Add compiled subgraphs as nodes — they act like any other node
pipeline_builder.add_node("research", research_subgraph)
pipeline_builder.add_node("writer", writer_subgraph)

# Wire them together
pipeline_builder.add_edge(START, "research")
pipeline_builder.add_edge("research", "writer")
pipeline_builder.add_edge("writer", END)

pipeline = pipeline_builder.compile()

print("=== Parent Pipeline Graph ===")
pipeline.get_graph().print_ascii()
print()

# You can also visualize the subgraphs individually:
print("=== Research Subgraph ===")
research_subgraph.get_graph().print_ascii()
print()

print("=== Writer Subgraph ===")
writer_subgraph.get_graph().print_ascii()
print()


# =============================================================================
# Step 5: Run the Composed Pipeline
# =============================================================================
if __name__ == "__main__":
    print("=== Running Composed Pipeline ===\n")

    result = pipeline.invoke({
        "topic": "How WebSockets work and their use cases",
        "queries": "",
        "findings": "",
        "draft": "",
        "final_report": "",
    })

    print(f"\n=== Final Report ===")
    print(result["final_report"])

    print(f"\n=== Pipeline Summary ===")
    print(f"  Topic    : {result['topic']}")
    print(f"  Queries  : {result['queries'][:100]}...")
    print(f"  Findings : {result['findings'][:100]}...")
    print(f"  Draft    : {result['draft'][:100]}...")
    print(f"  Report   : {result['final_report'][:100]}...")
