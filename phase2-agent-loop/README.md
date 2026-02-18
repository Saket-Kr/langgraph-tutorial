# Phase 2 — Manual Agent Construction

Build a ReAct-style agent from scratch, then extend it with error handling,
subgraphs, and parallel execution.

## Files

| # | File | What It Covers |
|---|------|----------------|
| 01 | `01_react_agent.py` | ReAct loop from scratch — LLM → tool decision → execute → loop |
| 02 | `02_tool_failure_retry.py` | Graceful tool failure handling, retry with backoff |
| 03 | `03_subgraph_composition.py` | Composing smaller graphs into larger ones |
| 04 | `04_map_reduce_parallel.py` | Fan-out/fan-in with `Send` API for parallel execution |

## How to Run

```bash
python phase2-agent-loop/01_react_agent.py
python phase2-agent-loop/02_tool_failure_retry.py
# ... and so on
```

## Key Concepts

- **ReAct Pattern**: Reason → Act → Observe → Repeat. The agent calls the LLM, decides whether to use a tool, executes it, feeds the result back, and repeats until done.
- **Controlled Looping**: Unlike chains, graphs can loop. A conditional edge decides whether to loop back or exit.
- **Subgraphs**: Compile a graph and use it as a node inside a parent graph. Great for modularity.
- **Send API**: Dispatch dynamic numbers of parallel tasks to worker nodes, then aggregate results.
