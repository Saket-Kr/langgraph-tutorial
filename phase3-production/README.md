# Phase 3 — Production Concerns

Making agents resilient, persistent, and production-ready.

## Files

| # | File | What It Covers |
|---|------|----------------|
| 01 | `01_checkpointing.py` | SqliteSaver, thread_id, session persistence |
| 02 | `02_human_approval.py` | interrupt_before, interrupt(), human-in-the-loop |
| 03 | `03_crash_recovery.py` | Resume from checkpoint after simulated crash |
| 04 | `04_message_trimming.py` | trim_messages, summarization for long conversations |

## How to Run

```bash
python phase3-production/01_checkpointing.py
python phase3-production/02_human_approval.py
# ... and so on
```

## Key Concepts

- **Checkpointing**: Save graph state after each node so execution can be resumed. Like a save game.
- **thread_id**: Isolates different conversations/sessions. Each thread has its own checkpoint history.
- **Interrupts**: Pause graph execution at a specific node, wait for human input, then resume.
- **Message Trimming**: Keep conversation history manageable by removing old messages or summarizing them.
- **Crash Recovery**: If the process dies mid-execution, restart and resume from the last checkpoint.
