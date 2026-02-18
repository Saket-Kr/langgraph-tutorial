# Phase 5 — Multi-Agent Systems

Building systems where multiple specialized agents collaborate.

## Files

| # | File | What It Covers |
|---|------|----------------|
| 01 | `01_supervisor_pattern.py` | Supervisor agent delegates tasks to specialists |
| 02 | `02_swarm_pattern.py` | Agents hand off to each other peer-to-peer |
| 03 | `03_agent_as_tool.py` | Wrap an entire agent as a tool for another agent |

## How to Run

```bash
python phase5-multi-agent/01_supervisor_pattern.py
python phase5-multi-agent/02_swarm_pattern.py
python phase5-multi-agent/03_agent_as_tool.py
```

## Key Concepts

- **Supervisor Pattern**: A "boss" agent receives user requests and delegates to specialist agents (researcher, writer, coder, etc.). The supervisor decides who works on what.
- **Swarm Pattern**: Agents hand off to each other peer-to-peer using handoff tools. No central supervisor — each agent decides when to pass control.
- **Agent-as-Tool**: Wrap an entire agent graph as a callable tool. Another agent invokes it like any other tool. Good for encapsulating complex sub-tasks.

## When to Use Which

| Pattern | Best For | Trade-off |
|---------|----------|-----------|
| Supervisor | Clear task delegation, hierarchical workflows | Single point of failure (supervisor) |
| Swarm | Peer-to-peer collaboration, customer service routing | Harder to debug, less predictable |
| Agent-as-Tool | Reusing agents across different systems | Nested execution can be opaque |
