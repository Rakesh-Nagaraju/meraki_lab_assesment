"""
LangGraph agent graph definition.

Architecture: ReAct-style agent loop using LangGraph's prebuilt create_react_agent
with a persistent MemorySaver checkpointer for session memory.

LLM provider is selected automatically based on which API key is present in the
environment. Priority: Groq (free, fast) → Gemini (free) → OpenAI (paid fallback).

Why LangGraph over bare LangChain or other agent frameworks?
- Explicit state graph = auditable, debuggable, production-safe
- Built-in checkpointing = session memory without custom glue code
- Streaming support out of the box
- Easy to extend to multi-agent later without rewrite
"""

import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are a senior software engineering research assistant. Your job is to help engineers research technical problems, evaluate options, and verify solutions.

You have two tools:
1. **web_search** — use this to find documentation, examples, Stack Overflow answers, GitHub issues, and latest library info.
2. **python_repl** — use this to TEST proposed solutions by actually running them, not just theorizing.

Your working style:
- For any technical question, search first to get current, accurate information.
- When suggesting code, ALWAYS run it in the REPL to verify it works before presenting it.
- Be explicit about trade-offs. When there are multiple approaches, name them and explain when to use each.
- If a search returns outdated or conflicting info, say so — do not hallucinate to fill gaps.
- If code execution fails, reason about the error and iterate — don't give up on the first failure.
- Cite your sources (include URLs from search results).

Session memory: You remember everything from this conversation. Reference prior context when relevant.

Reliability principles:
- Uncertainty > hallucination. If you don't know, say so and search.
- Verified > assumed. Run code rather than guessing output.
- Scoped > sprawling. Answer the actual question, then offer to go deeper.
"""

# Model identifiers per provider
GROQ_DEFAULT_MODEL = "qwen/qwen3-32b"
GEMINI_DEFAULT_MODEL = "gemini-2.0-flash"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


def _build_llm() -> tuple[BaseChatModel, str]:
    """
    Build the LLM based on available API keys.
    Priority: Groq (free, fast) → Gemini (free) → OpenAI (paid).
    Returns (llm, provider_name) so callers can log which provider is active.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Allow explicit override
    forced_provider = os.getenv("LLM_PROVIDER", "").lower()

    if forced_provider == "groq" or (not forced_provider and groq_key):
        from langchain_groq import ChatGroq
        model = os.getenv("AGENT_MODEL", GROQ_DEFAULT_MODEL)
        llm = ChatGroq(
            model=model,
            temperature=0,
            api_key=groq_key,
        )
        return llm, f"Groq ({model})"

    if forced_provider == "gemini" or (not forced_provider and gemini_key):
        from langchain_google_genai import ChatGoogleGenerativeAI
        model = os.getenv("AGENT_MODEL", GEMINI_DEFAULT_MODEL)
        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=0,
            google_api_key=gemini_key,
        )
        return llm, f"Gemini ({model})"

    if openai_key:
        from langchain_openai import ChatOpenAI
        model = os.getenv("AGENT_MODEL", OPENAI_DEFAULT_MODEL)
        llm = ChatOpenAI(
            model=model,
            temperature=0,
            streaming=True,
            api_key=openai_key,
        )
        return llm, f"OpenAI ({model})"

    raise ValueError(
        "No LLM API key found. Set one of:\n"
        "  GROQ_API_KEY    (free - https://console.groq.com)\n"
        "  GOOGLE_API_KEY  (free - https://aistudio.google.com)\n"
        "  OPENAI_API_KEY  (paid - https://platform.openai.com)"
    )


def build_agent() -> tuple[Any, MemorySaver]:
    """
    Build and return the LangGraph agent and its checkpointer.
    Returns (compiled_graph, checkpointer).
    """
    from agent.tools import TOOLS

    llm, provider = _build_llm()
    print(f"[Agent] Using LLM provider: {provider}")

    checkpointer = MemorySaver()

    graph = create_agent(
        model=llm,
        tools=TOOLS,
        checkpointer=checkpointer,
        system_prompt=SYSTEM_PROMPT,
    )

    return graph, checkpointer


def get_langfuse_callback():
    """
    Return a Langfuse callback handler if credentials are configured.
    Langfuse v4 reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
    directly from the environment — no manual key passing needed.
    """
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
            return LangfuseCallbackHandler()
        except Exception:
            return None
    return None
