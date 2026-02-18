"""
Shared LLM Configuration
========================
Central configuration for the locally hosted OpenAI-compatible LLM.
All tutorial files import from here so you only configure the model once.

To use a different model, either:
  1. Edit the defaults below, or
  2. Set environment variables: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
"""

import os
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# Connection settings — edit these or override via environment variables
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://51.143.59.183:8040/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "okagesamade")
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")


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
