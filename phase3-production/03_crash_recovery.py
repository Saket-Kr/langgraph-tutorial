"""
Phase 3 - File 03: Crash Recovery
===================================
CONCEPT:  If the process dies mid-execution, resume from the last
          checkpoint as if nothing happened.

WHAT YOU'LL LEARN:
  - How checkpoints enable crash recovery
  - Resuming a graph from an incomplete run
  - Detecting incomplete executions
  - Idempotency considerations for nodes
  - Using SqliteSaver for persistent checkpoints that survive restarts

BUILDS ON: 01_checkpointing.py

RUN: python phase3-production/03_crash_recovery.py

HOW IT WORKS:
  1. Graph starts executing: Node A → Node B → Node C → END
  2. Process crashes during Node B
  3. Checkpoint saved after Node A is still in the database
  4. On restart, invoke with the same thread_id
  5. LangGraph loads the checkpoint after Node A
  6. Execution resumes from Node B (Node A is NOT re-run)

  This is possible because checkpoints are saved AFTER each node,
  not just at the end. So you always have a recent save point.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import time
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm


llm = get_llm()

# Track which nodes have actually run (for demonstration)
execution_log = []


# =============================================================================
# Step 1: State and Nodes
# =============================================================================
# A 4-step pipeline where we'll simulate a crash midway.

class PipelineState(TypedDict):
    input_data: str
    step1_result: str
    step2_result: str
    step3_result: str
    final_result: str


def step_1_fetch(state: PipelineState) -> dict:
    """Step 1: Fetch and preprocess data."""
    execution_log.append("step_1_fetch")
    print(f"  [step_1] Fetching data for: '{state['input_data']}'")
    time.sleep(0.5)  # Simulate work
    return {"step1_result": f"Preprocessed: {state['input_data']}"}


def step_2_analyze(state: PipelineState) -> dict:
    """Step 2: Analyze the data (this is where we'll simulate a crash)."""
    execution_log.append("step_2_analyze")
    print(f"  [step_2] Analyzing: '{state['step1_result']}'")
    time.sleep(0.5)

    response = llm.invoke(
        f"Briefly analyze this topic in 1 sentence: {state['step1_result']}"
    )
    return {"step2_result": response.content}


def step_3_summarize(state: PipelineState) -> dict:
    """Step 3: Summarize the analysis."""
    execution_log.append("step_3_summarize")
    print(f"  [step_3] Summarizing analysis")
    time.sleep(0.5)

    response = llm.invoke(
        f"Summarize this in one line: {state['step2_result']}"
    )
    return {"step3_result": response.content}


def step_4_finalize(state: PipelineState) -> dict:
    """Step 4: Produce final output."""
    execution_log.append("step_4_finalize")
    print(f"  [step_4] Finalizing")
    return {"final_result": f"COMPLETE: {state['step3_result']}"}


# =============================================================================
# Step 2: Build the Graph
# =============================================================================

graph_builder = StateGraph(PipelineState)
graph_builder.add_node("step_1", step_1_fetch)
graph_builder.add_node("step_2", step_2_analyze)
graph_builder.add_node("step_3", step_3_summarize)
graph_builder.add_node("step_4", step_4_finalize)
graph_builder.add_edge(START, "step_1")
graph_builder.add_edge("step_1", "step_2")
graph_builder.add_edge("step_2", "step_3")
graph_builder.add_edge("step_3", "step_4")
graph_builder.add_edge("step_4", END)

checkpointer = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)


# =============================================================================
# Step 3: Simulate a Crash and Recovery
# =============================================================================
# We simulate a crash by using interrupt_before to pause execution
# midway, then resuming as if we're recovering from a crash.
#
# In a real scenario:
#   - You'd use SqliteSaver (persistent) instead of MemorySaver
#   - The process would actually crash (OOM, network failure, deployment)
#   - On restart, you'd detect incomplete threads and resume them
#
# NOTE ON IDEMPOTENCY:
# When a node re-runs after a crash, it should produce the same result
# (or at least not cause harm). This is called "idempotency".
#   - LLM calls are NOT idempotent (different response each time)
#   - But that's usually fine — you just get a slightly different answer
#   - Side effects (sending emails, writing to DB) need more care
#   - Consider: check if the action was already done before doing it again

def demo_crash_recovery():
    """Simulate a crash after step 2 and recover."""
    print("=== Crash Recovery Simulation ===\n")

    config = {"configurable": {"thread_id": "crash-demo"}}

    # --- Build a "crashable" version that stops after step_2 ---
    crash_graph = graph_builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["step_2"],  # Simulate crash after step 2
    )

    # Run until "crash" (interrupt)
    execution_log.clear()
    print("Phase 1: Running until crash point...")
    crash_graph.invoke(
        {
            "input_data": "distributed systems",
            "step1_result": "",
            "step2_result": "",
            "step3_result": "",
            "final_result": "",
        },
        config=config,
    )

    # Check what ran
    print(f"  Nodes that executed: {execution_log}")
    state = crash_graph.get_state(config)
    print(f"  Graph paused. Next node(s): {state.next}")
    print(f"  step1_result: {state.values.get('step1_result', 'N/A')[:80]}")
    print(f"  step2_result: {state.values.get('step2_result', 'N/A')[:80]}")
    print(f"  step3_result: {state.values.get('step3_result', 'N/A')}")
    print(f"  final_result: {state.values.get('final_result', 'N/A')}")

    # --- Simulate process restart ---
    print(f"\n  === SIMULATED CRASH / RESTART ===\n")

    # On restart, we detect the incomplete thread and resume
    execution_log.clear()
    print("Phase 2: Recovering from crash...")

    # Use the full graph (no interrupt) to resume
    # invoke(None, config) loads the checkpoint and continues
    result = graph.invoke(None, config=config)

    print(f"\n  Nodes that re-executed: {execution_log}")
    print(f"  (step_1 and step_2 were NOT re-run — loaded from checkpoint)")
    print(f"\n  Final result: {result['final_result']}")
    print()


# =============================================================================
# Step 4: Detecting Incomplete Executions
# =============================================================================
# In production, you might have a startup routine that checks for
# incomplete threads and resumes them.

def demo_detect_incomplete():
    """Show how to detect and resume incomplete executions."""
    print("=== Detecting Incomplete Executions ===\n")

    # Create an incomplete execution
    crash_graph = graph_builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["step_1"],
    )
    incomplete_config = {"configurable": {"thread_id": "incomplete-demo"}}
    crash_graph.invoke(
        {
            "input_data": "machine learning",
            "step1_result": "",
            "step2_result": "",
            "step3_result": "",
            "final_result": "",
        },
        config=incomplete_config,
    )

    # Check if a thread is incomplete
    state = graph.get_state(incomplete_config)

    if state.next:
        # state.next is non-empty → execution is incomplete
        print(f"  Thread 'incomplete-demo' is INCOMPLETE")
        print(f"  Paused before node(s): {state.next}")
        print(f"  Last completed state keys with values: "
              f"{[k for k, v in state.values.items() if v]}")

        # Resume it
        print(f"\n  Resuming incomplete execution...")
        execution_log.clear()
        result = graph.invoke(None, config=incomplete_config)
        print(f"  Nodes executed on resume: {execution_log}")
        print(f"  Final result: {result['final_result']}")
    else:
        print(f"  Thread is complete — nothing to recover")

    print()


# =============================================================================
# Run Demos
# =============================================================================
if __name__ == "__main__":
    demo_crash_recovery()
    print("=" * 60)
    demo_detect_incomplete()
