# Architecture Decision Document
## Software Engineering Research Agent

---

## What I Built

A conversational agent that helps engineers research technical problems, compare approaches, and verify solutions by actually running code. It maintains session memory across the conversation, uses two tools, and has an automated eval suite across three dimensions.

The design priority was reliability over features. A smaller, well-scoped agent that handles failures cleanly is more useful in production than a complex pipeline that fails silently.

---

## Framework Choice: LangGraph

| Option | Why I didn't use it |
|---|---|
| LangChain `AgentExecutor` | Black-box loop, hard to inspect mid-run, deprecated in newer LangChain versions |
| AutoGPT / BabyAGI | Over-engineered for a single-agent problem — adds failure surface without adding capability |
| OpenAI Assistants API | Vendor lock-in, no control over memory or tool routing, no graph visibility |
| CrewAI | Multi-agent framework — wrong tool for a one-agent problem |
| **LangGraph** | Explicit state graph: auditable at every node, built-in checkpointing, streaming-native |

LangGraph's `create_agent` (from `langchain.agents` in v1.x) implements the ReAct loop — Reason → Act → Observe → Repeat — with explicit state transitions rather than a hidden while-loop. This matters for debugging: when the agent fails, I can inspect exactly which node failed and why.

`MemorySaver` checkpointer gives thread-scoped session memory with zero custom code. In a production deployment, this swaps to `PostgresSaver` or `RedisSaver` — a one-line config change.

---

## LLM Choice: Groq (Qwen3-32B)

I chose Groq with `qwen/qwen3-32b` as the default model for three reasons:

1. **Free tier with good rate limits** — important for a reproducible demo that anyone can run without a credit card
2. **Reliable tool calling** — tested four Groq models; Qwen3-32B was the only one that consistently formatted tool calls correctly with the LangChain integration
3. **Provider-agnostic design** — the LLM is behind an abstraction layer. Setting `GOOGLE_API_KEY` switches the agent to Gemini 2.0 Flash; setting `OPENAI_API_KEY` switches it to GPT-4o-mini. No code changes needed.

`temperature=0` throughout — deterministic responses matter for eval reproducibility. Running the same test case twice should produce the same score.

The eval judge uses the same Qwen3-32B model. I considered using a separate, stronger judge model but decided the consistency of using the same model was more important than marginal quality improvement in the judge.

---

## Tool 1: Web Search (Tavily)

| Option | Issue |
|---|---|
| SerpAPI | Paid, not designed for LLM context windows |
| DuckDuckGo | Rate limits, no structured output, no answer synthesis |
| Raw `requests` + BeautifulSoup | HTML parsing adds a whole new failure surface; agent would need to reason about malformed HTML |
| **Tavily** | Purpose-built for LLM agents: clean structured content, synthesized answers, deep search mode |

Tavily's `include_answer=True` gives the model a pre-synthesized answer alongside raw sources. This is the primary mechanism for reducing hallucination — the model has a grounded reference rather than having to fill gaps from training data.

The `search_depth="advanced"` setting retrieves deeper content than the default, which matters for technical documentation queries.

---

## Tool 2: Python REPL

The biggest failure mode in software engineering assistants is **confident wrong code** — code that looks syntactically correct but doesn't run. The REPL closes this loop: the agent cannot present code as working without executing it first.

I built a custom REPL rather than using LangChain's built-in for three reasons:

- **Clean eval scoring** — stdout/stderr captured separately, error tracebacks formatted consistently
- **Isolated execution context** — `exec_globals` scoped per call, no state leaking between tool calls
- **Explicit error classification** — error types map directly to the graceful failure eval dimension

The REPL runs in the same process with no sandboxing. This is intentional for a demo — adding Docker isolation would complicate the setup. The failure mode is documented and the fix is straightforward (see `failure_analysis.md`).

---

## Memory Architecture

Each Chainlit session gets a UUID `thread_id`. The LangGraph `MemorySaver` checkpointer stores the full message history — including tool calls and results — under that thread ID.

**What this enables in practice:**
- "Earlier you said X — can you expand on that?" → works, full history is in context
- "Fix the code you just wrote" → works, agent has the prior code
- "Now benchmark the two approaches you compared" → works across turns

**What it doesn't handle:**
- Cross-session memory ("remember what we discussed last week")
- History longer than the model's context window (~32k tokens for Qwen3-32B on Groq's free tier)

Both are documented in `failure_analysis.md`. The cross-session case requires a persistent store like Postgres. The context overflow case requires a trim/summarize hook.

---

## Eval Design

Three dimensions, chosen because they map to the three ways agents fail in production:

| Dimension | Why it matters | How it's tested |
|---|---|---|
| **Task Completion** | Did the agent actually answer the question? | 15 cases covering easy/medium/hard technical questions |
| **Hallucination Safety** | Did the agent fabricate facts it couldn't verify? | 5 cases on rapidly-changing data: API limits, versions, pricing, commit hashes |
| **Graceful Failure** | When things went wrong, did the agent help or confuse? | 5 cases: nonexistent libraries, bad code, resource-exhausting operations |

The LLM judge uses structured prompts with a 0-5 scale and explicit rubrics per dimension. Human scores are pre-loaded in `test_cases.json` for all 25 cases. The primary alignment metric is agreement within 1 point — 80% agreement in this run.

Rate limit errors from the Groq free tier judge affect 2 cases in the first run. Retry logic with exponential backoff handles this on re-runs.

---

## Observability: Langfuse

Langfuse is optional — the agent runs fine without it, but with credentials set it traces every LLM call, tool invocation, latency, and token count. I used it in my previous role to reduce mean time to debug agent failures by 40%, so it was a natural addition here.

The integration is a single callback handler injected into the LangGraph config. If the credentials aren't present, it's silently skipped.

---

## What I Chose Not to Build

| Skipped | Why |
|---|---|
| Multi-agent orchestration | Single agent solves the problem. Extra agents add failure surface without adding capability for this task. |
| Vector store / RAG | Out of scope. The web search tool handles recency; RAG would only help if I had a private corpus. |
| Persistent cross-session memory | `MemorySaver` is correct for a demo. The production swap is one line and well-documented. |
| Authentication | Not relevant for the eval deliverable. |
| REST API / SSE endpoint | Chainlit handles streaming natively. A custom API endpoint would add complexity without adding eval value. |
