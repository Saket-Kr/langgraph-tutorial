"""
Phase 5 - File 02: Swarm Pattern
===================================
CONCEPT:  Agents hand off control to each other peer-to-peer. There's
          no central supervisor — each agent decides when to transfer
          to another agent based on the conversation context.

WHAT YOU'LL LEARN:
  - Building handoff tools that transfer control between agents
  - Tracking the "active agent" in state
  - Peer-to-peer agent routing
  - When swarm beats supervisor (and vice versa)

BUILDS ON: 01_supervisor_pattern.py

RUN: python phase5-multi-agent/02_swarm_pattern.py

ARCHITECTURE:
  User ──> Triage Agent ──┬──> Billing Agent ──> (can hand back to Triage)
                          ├──> Tech Support   ──> (can hand back to Triage)
                          └──> (responds directly)

  Each agent can hand off to any other agent. The "active agent" is
  tracked in state so we know who's currently in control.

SWARM VS SUPERVISOR:
  Supervisor: Central control, predictable routing, easier to debug.
  Swarm:      Decentralized, more flexible, agents self-organize.

  Use swarm when agents need to dynamically transfer control based on
  conversation context (e.g., customer service routing).
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, AnyMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from config import get_llm, fix_messages


llm = get_llm()


# =============================================================================
# Step 1: State — Track Active Agent
# =============================================================================
# The key addition for swarm: an `active_agent` field that tells the
# graph which agent is currently in control.

class SwarmState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    active_agent: str  # "triage", "billing", or "tech_support"


# =============================================================================
# Step 2: Handoff Tools
# =============================================================================
# Handoff tools are special tools that transfer control to another agent.
# When an agent calls a handoff tool, the active_agent field is updated,
# and the next iteration routes to the new agent.
#
# The tool's docstring tells the agent WHEN to hand off. This is critical —
# the LLM decides based on the conversation whether a handoff is appropriate.

@tool
def transfer_to_billing() -> str:
    """Transfer the customer to the billing specialist.
    Use when the customer has questions about invoices, charges, payments,
    subscriptions, refunds, or pricing."""
    return "Transferring to billing specialist..."


@tool
def transfer_to_tech_support() -> str:
    """Transfer the customer to technical support.
    Use when the customer has technical issues, bugs, errors, setup problems,
    or needs help with product features."""
    return "Transferring to technical support..."


@tool
def transfer_to_triage() -> str:
    """Transfer back to the triage agent.
    Use when the customer's issue doesn't match your specialty,
    or when you've resolved your part and the customer has a new question."""
    return "Transferring back to triage..."


# --- Specialist-specific tools ---
@tool
def lookup_invoice(customer_id: str) -> str:
    """Look up invoice details for a customer."""
    return f"Invoice for {customer_id}: $99.99 charged on Feb 1, 2025. Status: Paid."


@tool
def process_refund(customer_id: str, amount: float) -> str:
    """Process a refund for a customer."""
    return f"Refund of ${amount:.2f} initiated for {customer_id}. Takes 3-5 business days."


@tool
def check_system_status(service: str) -> str:
    """Check the status of a system or service."""
    return f"System '{service}' status: Operational. No known issues. Uptime: 99.9%."


@tool
def create_ticket(description: str, priority: str = "medium") -> str:
    """Create a support ticket for an issue."""
    return f"Ticket created: #{hash(description) % 10000:04d} — Priority: {priority}. A technician will review shortly."


# =============================================================================
# Step 3: Build Agent Nodes
# =============================================================================
# Each agent:
#   1. Has its own system prompt and personality
#   2. Has access to handoff tools + its specialist tools
#   3. Can either respond, use a tool, or hand off

HANDOFF_TOOLS = {
    "transfer_to_billing": "billing",
    "transfer_to_tech_support": "tech_support",
    "transfer_to_triage": "triage",
}

# Define which tools each agent has
triage_tools = [transfer_to_billing, transfer_to_tech_support]
billing_tools = [transfer_to_triage, lookup_invoice, process_refund]
tech_tools = [transfer_to_triage, check_system_status, create_ticket]


def make_swarm_agent(name: str, tools: list, system_prompt: str):
    """
    Create a swarm agent node.

    The agent calls the LLM, and if a handoff tool is called,
    updates the active_agent. If a regular tool is called, executes it.
    """
    agent_llm = llm.bind_tools(tools)
    tool_executor = ToolNode(tools)
    prompt = SystemMessage(content=system_prompt)

    def agent_node(state: SwarmState) -> dict:
        messages = [prompt] + state["messages"]
        response = agent_llm.invoke(fix_messages(messages))

        if not response.tool_calls:
            print(f"  [{name}] Final response")
            return {"messages": [response]}

        # Check if any tool call is a handoff
        for tc in response.tool_calls:
            if tc["name"] in HANDOFF_TOOLS:
                new_agent = HANDOFF_TOOLS[tc["name"]]
                print(f"  [{name}] Handing off to: {new_agent}")
                return {
                    "messages": [AIMessage(content=f"[{name} → {new_agent}] Transferring you now.")],
                    "active_agent": new_agent,
                }

        # Execute non-handoff tools
        tool_results = tool_executor.invoke({"messages": [response]})
        tool_names = [tc["name"] for tc in response.tool_calls]
        print(f"  [{name}] Used tools: {tool_names}")

        # Call LLM again with tool results
        follow_up = agent_llm.invoke(
            fix_messages(messages + [response] + tool_results["messages"])
        )
        return {"messages": [response] + tool_results["messages"] + [follow_up]}

    return agent_node


triage_node = make_swarm_agent(
    "triage", triage_tools,
    "You are a customer service triage agent. Greet the customer warmly. "
    "Determine if they need billing help or technical support, and transfer "
    "them to the right specialist. If it's a simple question, answer directly."
)

billing_node = make_swarm_agent(
    "billing", billing_tools,
    "You are a billing specialist. Help customers with invoices, charges, "
    "payments, and refunds. Use your tools to look up information. "
    "If the question is not billing-related, transfer back to triage."
)

tech_support_node = make_swarm_agent(
    "tech_support", tech_tools,
    "You are a technical support specialist. Help customers with technical "
    "issues, bugs, and product features. Use tools to check systems and "
    "create tickets. If the question is not technical, transfer back to triage."
)


# =============================================================================
# Step 4: Router — Route to Active Agent
# =============================================================================

def route_to_active_agent(state: SwarmState) -> str:
    """Route to whichever agent is currently active."""
    agent = state.get("active_agent", "triage")
    return agent


def should_continue(state: SwarmState) -> str:
    """
    After an agent runs, check if we should continue or stop.

    Continue if: a handoff just happened (active_agent changed)
    Stop if: the agent gave a final response (no handoff)
    """
    last_msg = state["messages"][-1]
    # If the last message indicates a handoff, continue
    if isinstance(last_msg, AIMessage) and last_msg.content.startswith("["):
        return "continue"
    return "end"


# =============================================================================
# Step 5: Build the Swarm Graph
# =============================================================================

graph_builder = StateGraph(SwarmState)

# Add agent nodes
graph_builder.add_node("triage", triage_node)
graph_builder.add_node("billing", billing_node)
graph_builder.add_node("tech_support", tech_support_node)

# A router node that reads active_agent and forwards
graph_builder.add_node("router", lambda state: {})  # No-op, just for routing

# Entry: start at router which delegates to active agent
graph_builder.add_edge(START, "router")
graph_builder.add_conditional_edges("router", route_to_active_agent)

# After each agent, check if we should continue (handoff) or stop
for agent_name in ["triage", "billing", "tech_support"]:
    graph_builder.add_conditional_edges(
        agent_name,
        should_continue,
        {"continue": "router", "end": END},
    )

graph = graph_builder.compile(checkpointer=MemorySaver())

print("=== Swarm Graph ===")
graph.get_graph().print_ascii()
print()


# =============================================================================
# Step 6: Test It
# =============================================================================
if __name__ == "__main__":

    # Test 1: Billing question (triage → billing)
    print("=== Test 1: Billing Question ===")
    config = {"configurable": {"thread_id": "swarm-test-1"}}
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Hi, I need help with my invoice. My customer ID is CUST-42.")],
            "active_agent": "triage",
        },
        config=config,
    )
    final = [m for m in result["messages"] if isinstance(m, AIMessage) and not m.content.startswith("[")]
    if final:
        print(f"\n  Final: {final[-1].content[:200]}")
    print()

    # Test 2: Technical question (triage → tech support)
    print("=== Test 2: Technical Question ===")
    config = {"configurable": {"thread_id": "swarm-test-2"}}
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="My app keeps crashing with error 503. Is the API service down?")],
            "active_agent": "triage",
        },
        config=config,
    )
    final = [m for m in result["messages"] if isinstance(m, AIMessage) and not m.content.startswith("[")]
    if final:
        print(f"\n  Final: {final[-1].content[:200]}")
    print()

    # Test 3: Simple question (triage answers directly)
    print("=== Test 3: Simple Question ===")
    config = {"configurable": {"thread_id": "swarm-test-3"}}
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="What are your business hours?")],
            "active_agent": "triage",
        },
        config=config,
    )
    final = [m for m in result["messages"] if isinstance(m, AIMessage) and not m.content.startswith("[")]
    if final:
        print(f"\n  Final: {final[-1].content[:200]}")
    print()
