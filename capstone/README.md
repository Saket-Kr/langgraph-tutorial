# Capstone — Workflow Execution Engine

A multi-step workflow engine that takes a user prompt, generates an execution plan,
runs each step with tools, handles errors, and streams progress.

## Files

| File | What It Does |
|------|-------------|
| `tools.py` | Tool library: web search, text summarization, code execution, data transform |
| `prompts.py` | Prompt templates for the planning and recovery nodes |
| `workflow_engine.py` | The full engine: plan → execute → recover → stream results |

## How to Run

```bash
# Run the workflow engine with a sample task
python capstone/workflow_engine.py
```

## Architecture

```
User Prompt
  │
  ▼
┌─────────────┐
│ Plan Node   │  ← generates a step-by-step execution plan
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Execute Node│  ← runs each step using tools (ReAct loop)
└──────┬──────┘
       │ (on error)
       ▼
┌─────────────┐
│ Recovery    │  ← re-plans failed steps
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Summarize   │  ← produces final output
└─────────────┘
```

## Concepts Used

This capstone pulls together everything from Phases 1-5:
- **StateGraph, nodes, edges** (Phase 1)
- **ReAct tool loop** (Phase 2)
- **Checkpointing & crash recovery** (Phase 3)
- **Streaming** (Phase 1 & 4)
- **Structured output** (Phase 1)
- **Error handling & retry** (Phase 2)
