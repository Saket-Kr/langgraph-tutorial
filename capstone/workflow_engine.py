"""
Capstone: Workflow Execution Engine
======================================
CONCEPT:  A complete workflow engine that takes a user prompt, generates
          an execution plan, runs each step with tools, handles errors,
          and produces a final report — all orchestrated by LangGraph.

WHAT IT COMBINES:
  - StateGraph, nodes, edges, conditional routing (Phase 1)
  - ReAct tool loop with error handling (Phase 2)
  - Checkpointing for persistence & crash recovery (Phase 3)
  - Streaming for real-time progress updates (Phase 1 & 4)
  - Structured output for plan generation (Phase 1)

RUN: python capstone/workflow_engine.py

ARCHITECTURE:
  START ──> plan ──> execute_step ──> check_progress ──┬──> execute_step (loop)
                                                       ├──> recover (on error)
                                                       └──> summarize ──> END
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import operator
import time
from typing import Annotated, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm, fix_messages
from capstone.prompts import PLANNER_PROMPT, EXECUTOR_PROMPT, RECOVERY_PROMPT, SUMMARY_PROMPT
from capstone.tools import ALL_TOOLS


llm = get_llm()


# =============================================================================
# Step 1: Define the State
# =============================================================================
# The state tracks the full lifecycle of a workflow execution:
#   - The original request
#   - The generated plan (list of steps)
#   - Current step index
#   - Results from each step
#   - Error log
#   - Final output

class StepResult(TypedDict):
    step_number: int
    description: str
    status: str         # "success", "failed", "skipped"
    output: str


class WorkflowState(TypedDict):
    request: str                                                # Original user request
    plan: list[str]                                             # Generated plan steps
    current_step: int                                           # Index of current step
    step_results: Annotated[list[StepResult], operator.add]     # Accumulated results
    error_count: Annotated[int, operator.add]                   # Total errors encountered
    final_output: str                                           # Final summarized output


MAX_ERRORS = 3   # Max errors before aborting
MAX_STEPS = 10   # Max steps in a plan (safety limit)


# =============================================================================
# Step 2: Planning Node
# =============================================================================
# The planner uses structured output to generate a list of concrete steps.

class Plan(BaseModel):
    """An execution plan with a list of steps."""
    steps: list[str] = Field(
        description="List of 2-5 steps to execute. Each step should be a clear, "
                    "actionable description of what to do and which tool to use."
    )


def plan_node(state: WorkflowState) -> dict:
    """
    Generate an execution plan from the user's request.

    Uses structured output to get a clean list of steps.
    """
    print(f"\n  [PLAN] Generating plan for: '{state['request']}'")

    # Use method="function_calling" for better compatibility with
    # OpenAI-compatible servers (the default "json_schema" method
    # requires native structured output support).
    structured_llm = llm.with_structured_output(Plan, method="function_calling")
    plan = structured_llm.invoke(
        PLANNER_PROMPT.format(request=state["request"])
    )

    # Safety: cap the number of steps
    steps = plan.steps[:MAX_STEPS]

    print(f"  [PLAN] Generated {len(steps)} steps:")
    for i, step in enumerate(steps):
        print(f"    {i+1}. {step}")

    return {
        "plan": steps,
        "current_step": 0,
    }


# =============================================================================
# Step 3: Execution Node
# =============================================================================
# Executes the current step using the ReAct pattern: call LLM with tools,
# execute any tool calls, return the result.

# Bind tools to the LLM for execution
executor_llm = llm.bind_tools(ALL_TOOLS)
tool_map = {t.name: t for t in ALL_TOOLS}


def execute_step_node(state: WorkflowState) -> dict:
    """
    Execute the current step in the plan using tools.

    This is a simplified single-pass execution. For each step:
    1. Build the context (plan, current step, previous results)
    2. Call the LLM with tools
    3. Execute any tool calls
    4. Return the result
    """
    step_idx = state["current_step"]
    plan = state["plan"]

    if step_idx >= len(plan):
        return {}

    current_step = plan[step_idx]
    print(f"\n  [EXECUTE] Step {step_idx + 1}/{len(plan)}: {current_step}")

    # Build context for the executor
    previous_results = "\n".join(
        f"  Step {r['step_number']}: [{r['status']}] {r['output'][:100]}"
        for r in state.get("step_results", [])
    ) or "  (none yet)"

    prompt = EXECUTOR_PROMPT.format(
        plan="\n".join(f"  {i+1}. {s}" for i, s in enumerate(plan)),
        current_step=f"Step {step_idx + 1}: {current_step}",
        previous_results=previous_results,
    )

    try:
        # Call LLM — it may decide to use a tool
        response = executor_llm.invoke(fix_messages([
            SystemMessage(content=prompt),
            HumanMessage(content=f"Execute step {step_idx + 1}: {current_step}"),
        ]))

        # If the LLM wants to use tools, execute them
        output = response.content or ""
        if response.tool_calls:
            tool_outputs = []
            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]
                print(f"    [TOOL] {tool_name}({tool_args})")

                if tool_name in tool_map:
                    try:
                        result = tool_map[tool_name].invoke(tool_args)
                        tool_outputs.append(f"[{tool_name}]: {result}")
                    except Exception as e:
                        tool_outputs.append(f"[{tool_name}] ERROR: {e}")
                        return {
                            "step_results": [StepResult(
                                step_number=step_idx + 1,
                                description=current_step,
                                status="failed",
                                output=f"Tool error: {e}",
                            )],
                            "current_step": step_idx + 1,
                            "error_count": 1,
                        }

            output = "\n".join(tool_outputs)

        print(f"    [RESULT] {output[:120]}...")

        return {
            "step_results": [StepResult(
                step_number=step_idx + 1,
                description=current_step,
                status="success",
                output=output,
            )],
            "current_step": step_idx + 1,
        }

    except Exception as e:
        print(f"    [ERROR] Step failed: {e}")
        return {
            "step_results": [StepResult(
                step_number=step_idx + 1,
                description=current_step,
                status="failed",
                output=f"Execution error: {str(e)}",
            )],
            "current_step": step_idx + 1,
            "error_count": 1,
        }


# =============================================================================
# Step 4: Progress Check Router
# =============================================================================
# After each step, decide what to do next:
#   - More steps to execute → loop back to execute_step
#   - Too many errors → go to summarize (graceful degradation)
#   - All steps done → go to summarize

def check_progress(state: WorkflowState) -> str:
    """Route based on execution progress."""
    step_idx = state["current_step"]
    total_steps = len(state["plan"])
    errors = state.get("error_count", 0)

    if errors >= MAX_ERRORS:
        print(f"\n  [PROGRESS] Too many errors ({errors}), moving to summary")
        return "summarize"

    if step_idx >= total_steps:
        print(f"\n  [PROGRESS] All {total_steps} steps completed, moving to summary")
        return "summarize"

    print(f"  [PROGRESS] Step {step_idx}/{total_steps} done, continuing...")
    return "execute_step"


# =============================================================================
# Step 5: Summary Node
# =============================================================================
# Produces the final output from all step results.

def summarize_node(state: WorkflowState) -> dict:
    """Produce a final report from all step results."""
    print(f"\n  [SUMMARY] Generating final output...")

    all_results = "\n".join(
        f"Step {r['step_number']} ({r['status']}): {r['description']}\n  Output: {r['output']}"
        for r in state.get("step_results", [])
    )

    response = llm.invoke(
        SUMMARY_PROMPT.format(
            request=state["request"],
            all_results=all_results,
        )
    )

    return {"final_output": response.content}


# =============================================================================
# Step 6: Assemble the Graph
# =============================================================================
# START ──> plan ──> execute_step ──> check_progress ──┬──> execute_step (loop)
#                                                      └──> summarize ──> END

graph_builder = StateGraph(WorkflowState)

graph_builder.add_node("plan", plan_node)
graph_builder.add_node("execute_step", execute_step_node)
graph_builder.add_node("summarize", summarize_node)

graph_builder.add_edge(START, "plan")
graph_builder.add_edge("plan", "execute_step")
graph_builder.add_conditional_edges(
    "execute_step",
    check_progress,
    {"execute_step": "execute_step", "summarize": "summarize"},
)
graph_builder.add_edge("summarize", END)

# Compile with checkpointing for persistence & crash recovery
checkpointer = MemorySaver()
workflow_engine = graph_builder.compile(checkpointer=checkpointer)

print("=== Workflow Execution Engine ===")
# Note: print_ascii() can fail on graphs with self-loops (execute_step → execute_step)
# due to a bug in grandalf's layout engine. We catch and print the graph structure instead.
try:
    workflow_engine.get_graph().print_ascii()
except (ValueError, Exception):
    print("  START → plan → execute_step → check_progress ──┬──→ execute_step (loop)")
    print("                                                  └──→ summarize → END")
print()


# =============================================================================
# Step 7: Run the Engine
# =============================================================================
def run_workflow(request: str, thread_id: str = "workflow-1") -> dict:
    """
    Execute a complete workflow from a user request.

    Args:
        request: What the user wants to accomplish
        thread_id: Session ID for checkpointing

    Returns:
        The final state including the output report
    """
    config = {"configurable": {"thread_id": thread_id}}

    start_time = time.time()

    # Stream execution so we see progress in real-time
    final_state = None
    for event in workflow_engine.stream(
        {
            "request": request,
            "plan": [],
            "current_step": 0,
            "step_results": [],
            "error_count": 0,
            "final_output": "",
        },
        config=config,
        stream_mode="values",
    ):
        final_state = event

    elapsed = time.time() - start_time
    print(f"\n  [ENGINE] Completed in {elapsed:.1f}s")

    return final_state


if __name__ == "__main__":
    # Example 1: Research task
    print("=" * 70)
    print("  WORKFLOW 1: Research Task")
    print("=" * 70)

    result = run_workflow(
        "Research what LangGraph is and create a bullet-point summary with key facts",
        thread_id="demo-research",
    )

    print(f"\n{'=' * 70}")
    print(f"  FINAL OUTPUT")
    print(f"{'=' * 70}")
    print(result["final_output"])

    # Example 2: Data processing task
    print(f"\n\n{'=' * 70}")
    print("  WORKFLOW 2: Calculation Task")
    print("=" * 70)

    result = run_workflow(
        "Calculate the factorial of 10 using code, then format the result as JSON",
        thread_id="demo-calculation",
    )

    print(f"\n{'=' * 70}")
    print(f"  FINAL OUTPUT")
    print(f"{'=' * 70}")
    print(result["final_output"])
