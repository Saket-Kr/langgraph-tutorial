"""
Shared LLM Configuration
========================
Central configuration for the locally hosted OpenAI-compatible LLM.
All tutorial files import from here so you only configure the model once.

Setup:
  1. Copy .env.example to .env
  2. Fill in your LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL
  3. All tutorial files will pick up the config automatically
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AnyMessage

# Load .env file from the project root
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ---------------------------------------------------------------------------
# Connection settings — loaded from .env file or environment variables
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")

if not LLM_BASE_URL or not LLM_API_KEY or not LLM_MODEL:
    raise RuntimeError(
        "Missing LLM configuration. Create a .env file with:\n"
        "  LLM_BASE_URL=http://your-server:port/v1\n"
        "  LLM_API_KEY=your-api-key-here\n"
        "  LLM_MODEL=your-model-name\n"
        "See .env.example for reference."
    )


def get_llm(temperature: float = 0.0, **kwargs) -> ChatOpenAI:
    """
    Returns a ChatOpenAI instance configured for the local model.

    Args:
        temperature: Controls randomness. 0.0 = deterministic, 1.0 = creative.
        **kwargs:    Any additional ChatOpenAI arguments (e.g. max_tokens).

    Returns:
        A ready-to-use ChatOpenAI instance.
    """
    return ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model=LLM_MODEL,
        temperature=temperature,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Compatibility fix for OpenAI-compatible servers
# ---------------------------------------------------------------------------
# Some self-hosted LLM servers (vLLM, llama.cpp, etc.) crash when an
# assistant message has empty content="" alongside tool_calls.
# This helper patches those messages before sending to the LLM.

def fix_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """
    Fix empty-content AI messages that have tool_calls.

    Some OpenAI-compatible servers can't handle content="" on assistant
    messages that also have tool_calls. This replaces empty content with
    a placeholder so the server doesn't crash.

    Use this in any node that passes message history to the LLM.
    """
    fixed = []
    for msg in messages:
        if (
            hasattr(msg, "tool_calls")
            and msg.tool_calls
            and (not msg.content or msg.content == "")
        ):
            msg = msg.model_copy(update={"content": "[Calling tools]"})
        fixed.append(msg)
    return fixed


# ---------------------------------------------------------------------------
# Quick connectivity test — run `python config.py` to verify
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"LLM Base URL : {LLM_BASE_URL}")
    print(f"Model        : {LLM_MODEL}")
    print("Testing connection...")

    llm = get_llm()
    response = llm.invoke("Say 'Hello, LangGraph!' and nothing else.")
    print(f"Response     : {response.content}")
    print("Connection successful!")
