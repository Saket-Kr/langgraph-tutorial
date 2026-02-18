"""
Phase 5 - File 03: Agent-as-Tool
===================================
CONCEPT:  Wrap an entire LangGraph agent as a callable tool, so another
          agent can invoke it like any other function.

WHAT YOU'LL LEARN:
  - Building a standalone agent graph
  - Wrapping it as a @tool for another agent
  - Nested agent execution flow
  - When to use agent-as-tool vs. subgraph vs. supervisor
  - Managing state isolation between inner and outer agents

BUILDS ON: 01_supervisor_pattern.py, Phase 2/01 (ReAct agent)

RUN: python phase5-multi-agent/03_agent_as_tool.py

PATTERN COMPARISON:
  Subgraph:      Inner graph runs as a node, shares state with parent.
  Supervisor:    Central coordinator explicitly delegates to workers.
  Agent-as-Tool: Inner agent is a black box. Outer agent calls it like
                 any other tool. No shared state — input/output only.

  Agent-as-tool is best when:
    - The inner agent is complex and self-contained
    - You want strong encapsulation (the outer agent doesn't need to
      know how the inner agent works)
    - You want to reuse the same agent across multiple systems
    - The inner agent's internal state shouldn't leak to the outer agent
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from config import get_llm, fix_messages


llm = get_llm()


# =============================================================================
# Step 1: Build the Inner Agent — "Data Analyst"
# =============================================================================
# This is a standalone agent that specializes in data analysis.
# It has its own tools, its own system prompt, and runs independently.
# Later, we'll wrap it as a tool for the outer "Manager" agent.

@tool
def query_database(sql: str) -> str:
    """Execute a SQL query against the analytics database."""
    # Simulated database
    mock_data = {
        "users": "Total users: 15,234. Active (30d): 8,721. New this month: 1,203.",
        "revenue": "Monthly revenue: $142,500. YoY growth: +23%. Top product: Pro Plan ($89/mo).",
        "churn": "Churn rate: 4.2%. Top reason: Price (38%). Avg tenure before churn: 6.2 months.",
    }
    for keyword, data in mock_data.items():
        if keyword in sql.lower():
            return data
    return f"Query executed. Result: 0 rows returned for '{sql}'."


@tool
def create_chart(data_description: str, chart_type: str = "bar") -> str:
    """Create a chart/visualization from data. Returns a text description of the chart."""
    return f"[{chart_type.upper()} CHART] Visualization created for: {data_description}"


analyst_tools = [query_database, create_chart]
analyst_llm = llm.bind_tools(analyst_tools)

ANALYST_PROMPT = SystemMessage(content="""You are a data analyst agent. You have access to:
- query_database: Run SQL queries on the analytics database
- create_chart: Create visualizations

When asked a question:
1. Query relevant data using query_database
2. Analyze the results
3. Provide your insights as a final text response (do NOT call more tools after analyzing)

Keep responses concise. After getting tool results, provide your analysis directly.""")


def analyst_call_llm(state: MessagesState) -> dict:
    messages = [ANALYST_PROMPT] + state["messages"]
    response = analyst_llm.invoke(fix_messages(messages))
    return {"messages": [response]}


# Build the analyst as a full ReAct agent
analyst_builder = StateGraph(MessagesState)
analyst_builder.add_node("call_llm", analyst_call_llm)
analyst_builder.add_node("tools", ToolNode(analyst_tools))
analyst_builder.add_edge(START, "call_llm")
analyst_builder.add_conditional_edges("call_llm", tools_condition)
analyst_builder.add_edge("tools", "call_llm")
analyst_agent = analyst_builder.compile()

print("=== Data Analyst Agent (Inner) ===")
analyst_agent.get_graph().print_ascii()
print()


# =============================================================================
# Step 2: Wrap the Inner Agent as a Tool
# =============================================================================
# This is the key step: we wrap the analyst_agent.invoke() call inside
# a @tool function. The outer agent sees this as just another tool —
# it has no idea there's an entire agent graph running inside.
#
# IMPORTANT DESIGN DECISIONS:
#   1. We create a fresh conversation for each tool call (no shared state)
#   2. The tool's docstring tells the outer agent what the inner agent can do
#   3. The inner agent's full reasoning is condensed into the tool's return value

@tool
def data_analyst(question: str) -> str:
    """
    Invoke the Data Analyst agent to analyze data and produce insights.

    Use this tool when you need:
    - Database queries and data lookups
    - Statistical analysis
    - Data visualizations/charts
    - Trend analysis

    The analyst will query the database, analyze the results, and return
    a comprehensive analysis.

    Args:
        question: The analysis question to answer (be specific)
    """
    print(f"    [data_analyst tool] Starting inner agent for: '{question}'")

    # Run the analyst agent with the question
    # Each call starts a fresh conversation (no shared history)
    # Recursion limit prevents infinite tool-calling loops — the inner
    # agent gets at most a few LLM↔tool round-trips before stopping.
    try:
        result = analyst_agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            {"recursion_limit": 10},
        )
    except Exception as e:
        return f"Analysis failed: {e}"

    # Extract the final answer from the inner agent's messages
    final_messages = result["messages"]
    # Get the last AI message that has content (skip tool-call-only messages)
    for msg in reversed(final_messages):
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            print(f"    [data_analyst tool] Inner agent completed")
            return msg.content

    return "Analysis complete but no insights generated."


# =============================================================================
# Step 3: Build the Outer Agent — "Manager"
# =============================================================================
# The manager agent can:
#   1. Talk to the user directly
#   2. Invoke the data analyst (as a tool) for data questions
#   3. Use other tools for non-data tasks
#
# It doesn't know that data_analyst is actually an entire agent.
# To the manager, it's just a function that takes a question and returns analysis.

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a recipient."""
    return f"Email sent to {to} with subject '{subject}'."


@tool
def schedule_meeting(title: str, attendees: str, time: str) -> str:
    """Schedule a meeting with given attendees."""
    return f"Meeting '{title}' scheduled with {attendees} at {time}."


manager_tools = [data_analyst, send_email, schedule_meeting]
manager_llm = llm.bind_tools(manager_tools)

MANAGER_PROMPT = SystemMessage(content="""You are a Manager agent that coordinates business tasks.

You have access to:
- data_analyst: Delegate data analysis questions to a specialist analyst
- send_email: Send emails
- schedule_meeting: Schedule meetings

For any data-related questions, ALWAYS use the data_analyst tool.
You can chain actions: analyze data, then email the results, etc.""")


def manager_call_llm(state: MessagesState) -> dict:
    messages = [MANAGER_PROMPT] + state["messages"]
    response = manager_llm.invoke(fix_messages(messages))
    return {"messages": [response]}


# Build the manager as a full ReAct agent
manager_builder = StateGraph(MessagesState)
manager_builder.add_node("call_llm", manager_call_llm)
manager_builder.add_node("tools", ToolNode(manager_tools))
manager_builder.add_edge(START, "call_llm")
manager_builder.add_conditional_edges("call_llm", tools_condition)
manager_builder.add_edge("tools", "call_llm")
manager_agent = manager_builder.compile()

print("=== Manager Agent (Outer) ===")
manager_agent.get_graph().print_ascii()
print()


# =============================================================================
# Step 4: Test It
# =============================================================================
if __name__ == "__main__":

    # Test 1: Data question (manager → data_analyst agent)
    print("=== Test 1: Data Analysis (invokes inner agent) ===\n")
    result = manager_agent.invoke({
        "messages": [HumanMessage(
            content="How many active users do we have and what's our revenue?"
        )]
    })
    for msg in result["messages"]:
        role = msg.__class__.__name__
        if msg.content and not getattr(msg, "tool_calls", None):
            print(f"  [{role}] {msg.content[:200]}")
    print()

    # Test 2: Non-data task (manager handles directly)
    print("=== Test 2: Email (no inner agent) ===\n")
    result = manager_agent.invoke({
        "messages": [HumanMessage(
            content="Send an email to team@company.com about the weekly standup."
        )]
    })
    for msg in result["messages"]:
        if msg.content and not getattr(msg, "tool_calls", None):
            print(f"  [{msg.__class__.__name__}] {msg.content[:200]}")
    print()

    # Test 3: Chained task (analyze data → email results)
    print("=== Test 3: Analyze + Email (chain) ===\n")
    result = manager_agent.invoke({
        "messages": [HumanMessage(
            content="Analyze our churn rate and then email the results to ceo@company.com"
        )]
    })
    for msg in result["messages"]:
        if msg.content and not getattr(msg, "tool_calls", None):
            print(f"  [{msg.__class__.__name__}] {msg.content[:200]}")
    print()
