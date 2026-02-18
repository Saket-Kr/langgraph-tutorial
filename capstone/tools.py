"""
Capstone - Tools Library
=========================
A collection of tools for the workflow execution engine.

Each tool:
  - Has a clear docstring so the LLM knows when/how to use it
  - Handles errors gracefully (returns error strings, never crashes)
  - Simulates real-world operations (search, code exec, etc.)

In production, these would connect to real APIs and services.
"""

import json
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """
    Search the web for information on a topic.

    Use when you need to find facts, research a topic, or gather
    information from external sources.

    Args:
        query: The search query string
    """
    # Simulated search results — in production, use a real search API
    # (SerpAPI, Tavily, Brave, etc.)
    simulated_results = {
        "python": "Python is a high-level programming language. Created by Guido van Rossum in 1991. Known for readability and versatility. Used in web dev, data science, AI, and automation.",
        "langgraph": "LangGraph is a framework for building stateful, multi-step LLM applications using graphs. It extends LangChain with graph-based orchestration.",
        "microservices": "Microservices architecture structures an application as a collection of loosely coupled services. Benefits: independent deployment, scalability, technology diversity.",
    }

    # Simple keyword matching for simulation
    query_lower = query.lower()
    for keyword, result in simulated_results.items():
        if keyword in query_lower:
            return f"Search results for '{query}':\n{result}"

    return f"Search results for '{query}':\nFound several relevant articles. The topic is well-documented with multiple authoritative sources available."


@tool
def text_summarize(text: str, max_sentences: int = 3) -> str:
    """
    Summarize a piece of text into a concise version.

    Use when you need to condense long text into key points.

    Args:
        text: The text to summarize
        max_sentences: Maximum number of sentences in the summary
    """
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from config import get_llm

    llm = get_llm()
    response = llm.invoke(
        f"Summarize the following in at most {max_sentences} sentences. "
        f"Be concise and factual:\n\n{text}"
    )
    return response.content


@tool
def code_execute(code: str) -> str:
    """
    Execute a Python code snippet in a sandboxed environment.

    Use for calculations, data transformations, or generating code output.
    Only basic Python is supported (no file I/O, no network, no imports beyond math/json).

    Args:
        code: Python code to execute
    """
    # Sandboxed execution — restricted built-ins for safety
    allowed_builtins = {
        "print": print,
        "len": len,
        "range": range,
        "int": int,
        "float": float,
        "str": str,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "sorted": sorted,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "True": True,
        "False": False,
        "None": None,
    }

    try:
        # Capture print output
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()
        exec_globals = {"__builtins__": allowed_builtins}

        with redirect_stdout(output):
            exec(code, exec_globals)

        result = output.getvalue()
        return result.strip() if result.strip() else "Code executed successfully (no output)."
    except Exception as e:
        return f"Execution error: {type(e).__name__}: {str(e)}"


@tool
def data_transform(data: str, operation: str) -> str:
    """
    Transform data using a specified operation.

    Supported operations:
    - 'to_json': Convert text to JSON format
    - 'to_bullets': Convert text to bullet points
    - 'to_table': Convert data to a text table
    - 'extract_numbers': Pull all numbers from text

    Args:
        data: The input data as a string
        operation: The transformation operation to apply
    """
    try:
        if operation == "to_json":
            # Try to parse as key-value pairs
            lines = [line.strip() for line in data.split("\n") if ":" in line]
            parsed = {}
            for line in lines:
                key, _, value = line.partition(":")
                parsed[key.strip()] = value.strip()
            return json.dumps(parsed, indent=2) if parsed else json.dumps({"text": data})

        elif operation == "to_bullets":
            lines = [line.strip() for line in data.split(".") if line.strip()]
            return "\n".join(f"- {line.strip()}" for line in lines)

        elif operation == "to_table":
            lines = [line.strip() for line in data.split("\n") if line.strip()]
            max_len = max(len(line) for line in lines) if lines else 20
            border = "+" + "-" * (max_len + 2) + "+"
            rows = [border] + [f"| {line:<{max_len}} |" for line in lines] + [border]
            return "\n".join(rows)

        elif operation == "extract_numbers":
            import re
            numbers = re.findall(r'-?\d+\.?\d*', data)
            return f"Found {len(numbers)} numbers: {', '.join(numbers)}"

        else:
            return f"Unknown operation '{operation}'. Supported: to_json, to_bullets, to_table, extract_numbers"

    except Exception as e:
        return f"Transform error: {str(e)}"


@tool
def file_write(filename: str, content: str) -> str:
    """
    Save content to a file (simulated).

    In production, this would write to disk or cloud storage.

    Args:
        filename: Name of the file to create
        content: Content to write
    """
    # Simulated — in production, actually write the file
    preview = content[:100] + "..." if len(content) > 100 else content
    return f"File '{filename}' saved ({len(content)} chars). Preview: {preview}"


# Collect all tools for easy import
ALL_TOOLS = [web_search, text_summarize, code_execute, data_transform, file_write]
