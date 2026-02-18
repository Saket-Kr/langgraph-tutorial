"""
Phase 3 - File 02: Human-in-the-Loop Approval
================================================
CONCEPT:  Pause graph execution at a critical point, show the user
          what's about to happen, get their approval, and then resume.

WHAT YOU'LL LEARN:
  - interrupt_before to pause BEFORE a node runs
  - The interrupt() function for dynamic interrupts inside a node
  - Command(resume=...) to resume execution after an interrupt
  - Approval / rejection / modification workflows
  - Real-world use cases (e.g. confirming an action before execution)

BUILDS ON: 01_checkpointing.py (checkpointing is REQUIRED for interrupts)

RUN: python phase3-production/02_human_approval.py

WHY THIS MATTERS:
  In production, you often don't want the agent to execute actions
  automatically. Examples:
    - Sending an email → "Are you sure you want to send this?"
    - Deleting data → "This will delete 42 records. Proceed?"
    - Making a purchase → "Confirm order for $99.99?"
    - Running code → "About to execute this script. Approve?"

  Interrupts let you inject human judgment at critical decision points.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from config import get_llm


llm = get_llm()


# =============================================================================
# DEMO 1: interrupt_before — Pause Before a Specific Node
# =============================================================================
# The simplest pattern: compile the graph with interrupt_before=["node_name"].
# Execution pauses RIGHT BEFORE that node runs, and you can inspect state,
# approve, or modify it before resuming.

class ActionState(TypedDict):
    request: str        # What the user asked
    proposed_action: str  # What the agent wants to do
    result: str         # What actually happened


def plan_action(state: ActionState) -> dict:
    """Analyze the request and propose an action."""
    response = llm.invoke(
        f"The user wants to: {state['request']}\n"
        f"Propose a specific action to take. Describe exactly what you would do. "
        f"Be specific and concise (1-2 sentences)."
    )
    print(f"  [plan_action] Proposed: {response.content}")
    return {"proposed_action": response.content}


def execute_action(state: ActionState) -> dict:
    """Execute the proposed action (this is the dangerous step)."""
    # In real life, this might send an email, delete records, etc.
    print(f"  [execute_action] EXECUTING: {state['proposed_action']}")
    return {"result": f"Successfully executed: {state['proposed_action']}"}


def report_result(state: ActionState) -> dict:
    """Report the result back to the user."""
    print(f"  [report_result] Done: {state['result']}")
    return {}


# Build graph with interrupt_before on the dangerous node
graph_builder = StateGraph(ActionState)
graph_builder.add_node("plan", plan_action)
graph_builder.add_node("execute", execute_action)
graph_builder.add_node("report", report_result)
graph_builder.add_edge(START, "plan")
graph_builder.add_edge("plan", "execute")
graph_builder.add_edge("execute", "report")
graph_builder.add_edge("report", END)

# INTERRUPT_BEFORE: execution pauses BEFORE "execute" runs.
# The graph will stop after "plan" completes, letting you inspect
# the proposed_action before deciding whether to proceed.
checkpointer = MemorySaver()
approval_graph = graph_builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["execute"],   # Pause here!
)

print("=== Approval Graph ===")
approval_graph.get_graph().print_ascii()
print()


def demo_interrupt_before():
    """Demonstrate the interrupt_before pattern."""
    print("=== Demo: interrupt_before ===\n")

    config = {"configurable": {"thread_id": "approval-demo-1"}}

    # Step 1: Invoke — this will run "plan" then STOP before "execute"
    print("Step 1: Running graph (will pause before execute)...")
    result = approval_graph.invoke(
        {"request": "Send a welcome email to new user john@example.com", "proposed_action": "", "result": ""},
        config=config,
    )

    # Step 2: Inspect the paused state
    state = approval_graph.get_state(config)
    print(f"\n  Graph is paused! Next node(s): {state.next}")
    print(f"  Proposed action: {state.values['proposed_action']}")

    # Step 3: Simulate human decision
    # In a real app, you'd show a UI and wait for user input.
    approved = True  # Change to False to test rejection

    if approved:
        print(f"\n  Human approved. Resuming execution...")
        # Resume by invoking with None — continues from the checkpoint
        result = approval_graph.invoke(None, config=config)
        print(f"  Result: {result['result']}")
    else:
        print(f"\n  Human rejected. Action not executed.")

    print()


# =============================================================================
# DEMO 2: interrupt() Function — Dynamic Interrupts Inside a Node
# =============================================================================
# The interrupt() function is more flexible: you call it INSIDE a node
# to pause execution dynamically. You can pass a value to show the user,
# and the user can send a value back when resuming.
#
# This is newer and more powerful than interrupt_before because:
#   1. You can interrupt conditionally (only if certain criteria are met)
#   2. You can pass data to the user at interrupt time
#   3. The user can send data back (not just approve/reject)

class ReviewState(TypedDict):
    document: str
    review_feedback: str
    final_document: str


def draft_document(state: ReviewState) -> dict:
    """Draft a document based on the topic."""
    response = llm.invoke(
        f"Write a short professional document (2-3 sentences) about: {state['document']}"
    )
    print(f"  [draft] Document drafted")

    # DYNAMIC INTERRUPT: Pause and show the draft to the user
    # The interrupt() call:
    #   1. Saves the current state
    #   2. Returns the value you pass to it (shown to the user)
    #   3. Pauses execution
    #   4. When resumed, returns the value the user sent back
    user_feedback = interrupt({
        "draft": response.content,
        "prompt": "Please review this draft. Reply with feedback or 'approved'.",
    })

    print(f"  [draft] User feedback: {user_feedback}")

    # If approved, keep the draft as-is; otherwise, store feedback
    if user_feedback.lower().strip() == "approved":
        return {
            "review_feedback": "Approved as-is",
            "final_document": response.content,
        }
    else:
        return {"review_feedback": user_feedback}


def revise_document(state: ReviewState) -> dict:
    """Revise the document based on feedback (only runs if not approved)."""
    if state.get("final_document"):
        # Already approved, skip revision
        return {}

    response = llm.invoke(
        f"Revise this document based on the feedback.\n"
        f"Original topic: {state['document']}\n"
        f"Feedback: {state['review_feedback']}\n"
        f"Write the revised version (2-3 sentences)."
    )
    print(f"  [revise] Document revised")
    return {"final_document": response.content}


review_builder = StateGraph(ReviewState)
review_builder.add_node("draft", draft_document)
review_builder.add_node("revise", revise_document)
review_builder.add_edge(START, "draft")
review_builder.add_edge("draft", "revise")
review_builder.add_edge("revise", END)

review_checkpointer = MemorySaver()
review_graph = review_builder.compile(checkpointer=review_checkpointer)


def demo_dynamic_interrupt():
    """Demonstrate the interrupt() function with user feedback."""
    print("=== Demo: Dynamic interrupt() ===\n")

    config = {"configurable": {"thread_id": "review-demo-1"}}

    # Step 1: Start the graph — it will pause at the interrupt() call
    print("Step 1: Starting document drafting (will pause for review)...")
    result = review_graph.invoke(
        {"document": "quarterly sales report", "review_feedback": "", "final_document": ""},
        config=config,
    )

    # Step 2: Check the interrupt
    state = review_graph.get_state(config)
    print(f"\n  Paused at node(s): {state.next}")
    # The interrupt value is available in the state's tasks
    print(f"  Review the draft and provide feedback.\n")

    # Step 3: Resume with feedback using Command
    # Command(resume=value) sends the value back to the interrupt() call
    print("Step 3: Resuming with feedback...")
    result = review_graph.invoke(
        Command(resume="Make it more concise and add specific numbers"),
        config=config,
    )

    print(f"\n  Final document: {result.get('final_document', 'N/A')}")
    print()


# =============================================================================
# Run Demos
# =============================================================================
if __name__ == "__main__":
    demo_interrupt_before()
    print("=" * 60)
    demo_dynamic_interrupt()
