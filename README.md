# LangGraph Tutorial

A hands-on tutorial for building stateful, multi-step LLM applications with LangGraph — from basic graphs to production-grade multi-agent systems.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure your LLM in `config.py` (defaults to a locally hosted OpenAI-compatible model). Then verify connectivity:

```bash
python config.py
```

## Learning Path

| Phase | Topic | Files |
|-------|-------|-------|
| **1** | [Foundations](phase1-basics/) | Graphs, nodes, edges, state, streaming, MessagesState |
| **2** | [Agent Construction](phase2-agent-loop/) | ReAct agent, tool handling, subgraphs, parallel execution |
| **3** | [Production Concerns](phase3-production/) | Checkpointing, human-in-the-loop, crash recovery, message management |
| **4** | [Integration](phase4-integration/) | FastAPI, WebSocket streaming, Redis persistence, observability |
| **5** | [Multi-Agent](phase5-multi-agent/) | Supervisor, swarm, agent-as-tool patterns |
| **C** | [Capstone](capstone/) | Workflow execution engine combining everything |

Each file is self-contained and runnable:

```bash
python phase1-basics/01_simple_graph.py
python phase2-agent-loop/01_react_agent.py
# ... etc.
```

## Structure

```
├── config.py                          # Shared LLM configuration
├── requirements.txt                   # Dependencies
├── phase1-basics/                     # 5 files — core building blocks
├── phase2-agent-loop/                 # 4 files — ReAct, subgraphs, parallelism
├── phase3-production/                 # 4 files — persistence, recovery, HITL
├── phase4-integration/                # 4 files — FastAPI, WebSocket, Redis
├── phase5-multi-agent/                # 3 files — supervisor, swarm, agent-as-tool
└── capstone/                          # 3 files — workflow execution engine
```
# langgraph-tutorial
