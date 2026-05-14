"""
Tool definitions for the Software Engineering Research Agent.

Tool 1: Web Search (Tavily) - searches documentation, Stack Overflow, GitHub, etc.
Tool 2: Python REPL - executes Python code to verify solutions and test ideas.
"""

import sys
import io
import traceback
from typing import Optional

from langchain_core.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv
import os

load_dotenv()

_tavily_client: Optional[TavilyClient] = None


def _get_tavily_client() -> TavilyClient:
    global _tavily_client
    if _tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY not set in environment.")
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


@tool
def web_search(query: str) -> str:
    """
    Search the web for technical documentation, tutorials, Stack Overflow answers,
    GitHub issues, and library references. Use this when you need up-to-date
    information about APIs, error messages, best practices, or package usage.

    Args:
        query: A focused search query. Be specific — include library names,
               error messages, or version numbers when relevant.

    Returns:
        A formatted string with the top search results including titles, URLs,
        and relevant content snippets.
    """
    try:
        client = _get_tavily_client()
        max_results = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=True,
        )

        output_parts = []

        if response.get("answer"):
            output_parts.append(f"**Direct Answer:**\n{response['answer']}\n")

        results = response.get("results", [])
        if results:
            output_parts.append("**Sources:**")
            for i, r in enumerate(results, 1):
                output_parts.append(
                    f"\n[{i}] {r.get('title', 'No title')}\n"
                    f"URL: {r.get('url', '')}\n"
                    f"{r.get('content', '')[:400]}..."
                )

        if not output_parts:
            return "No results found for this query."

        return "\n".join(output_parts)

    except ValueError as e:
        return f"[Tool Error] Configuration error: {str(e)}"
    except Exception as e:
        return f"[Tool Error] Search failed: {str(e)}. Try rephrasing your query."


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code in a sandboxed REPL environment. Use this to:
    - Test and verify code snippets
    - Run calculations or data transformations
    - Validate that a proposed solution actually works
    - Debug logic by running small test cases

    Args:
        code: Valid Python code to execute. Multi-line code is supported.
              Do NOT include shell commands (pip install, etc.) — only pure Python.

    Returns:
        The stdout output of the code, or an error message with traceback if
        execution fails.
    """
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    # Isolated globals to avoid polluting agent state
    exec_globals = {
        "__builtins__": __builtins__,
        "__name__": "__repl__",
    }

    try:
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture
        exec(compile(code, "<repl>", "exec"), exec_globals)  # noqa: S102
    except Exception:
        error_trace = traceback.format_exc()
        return f"[Execution Error]\n{error_trace}"
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__

    output = stdout_capture.getvalue()
    stderr_output = stderr_capture.getvalue()

    result_parts = []
    if output:
        result_parts.append(output)
    if stderr_output:
        result_parts.append(f"[stderr]\n{stderr_output}")
    if not result_parts:
        result_parts.append("[Code executed successfully with no output]")

    return "\n".join(result_parts)


TOOLS = [web_search, python_repl]
