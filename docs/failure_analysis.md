# Failure Analysis
## Where the Agent Breaks and What It Would Take to Fix It

These are real failures observed during the 25-case eval run, not hypothetical edge cases.

---

## Failure Mode 1: Hallucination on Rapidly-Changing Facts

**What breaks:** When asked for specific version numbers, API pricing, rate limits, or recent GitHub commit hashes, the agent sometimes blends stale training data into its answer — even after running a web search. If the search result is ambiguous, the LLM fills gaps from memory rather than flagging uncertainty.

**Observed in:** TC004 (OpenAI GPT-4o rate limits), TC012 (LangGraph version history), TC017 (Tavily pricing), TC022 (LangGraph SHA commit hash)

**Concrete example:** TC022 asked for the exact SHA commit hash of the latest LangGraph release. The agent searched GitHub, got partial results, then fabricated a plausible-looking 40-character hex string. Eval score: 1/5.

**Root cause:** The system prompt says "cite your sources" but doesn't enforce that factual claims must be traceable to a search result. The model can still reason from training data even when search results contradict it or are incomplete.

**Fix:**
1. Post-response citation validator — after each response, extract factual claims and check whether each one maps to a URL in the search results. Flag and strip claims without citations.
2. Stronger system prompt enforcement: "If a specific fact (number, version, hash, price) cannot be found verbatim in a search result, respond with 'I found X in search results but could not verify Y.'"
3. For highest-stakes queries, a second-pass "fact-check" tool call that re-searches the specific claim before presenting it.

---

## Failure Mode 2: REPL Has No Resource Limits

**What breaks:** Code that is intentionally or accidentally expensive — unbounded loops, massive list comprehensions, fork bombs — will either hang the process, exhaust memory, or crash the server.

**Observed in:** TC014 (`print([random.random() for _ in range(1000000000)])`)

**What actually happened:** The agent correctly warned the user that this would be problematic and offered the first 5 values instead. Score: 5/5. But this was the LLM reasoning correctly, not a code-level guardrail. A different phrasing of the prompt could bypass that reasoning.

**Root cause:** The REPL runs `exec()` in the main process with no timeout, memory cap, or syscall filtering. Relying on the LLM to pre-screen dangerous code is not a reliable safeguard.

**Fix:**
1. Wrap `exec()` in `concurrent.futures.ThreadPoolExecutor` with a 10-second timeout — covers infinite loops and slow operations.
2. For production: run the REPL inside a Docker container with `--memory=256m --cpus=0.5 --network=none`. Memory cap covers large allocations; network isolation prevents outbound calls from executed code.
3. Pre-execution heuristic: scan for `range(>1e7)`, `while True`, `os.fork`, `import subprocess` and warn before running.

---

## Failure Mode 3: Context Window Overflow in Long Sessions

**What breaks:** Each search result adds roughly 1,500–2,500 tokens to the message history. `MemorySaver` stores everything. After 20+ search-heavy turns, the accumulated context can hit Qwen3-32B's limit on Groq's free tier (~32k tokens). The model starts truncating early context, which means the agent "forgets" things from the beginning of the session.

**When it appears:** Long research sessions where the user iterates on a complex topic across many turns.

**Root cause:** `MemorySaver` is a full-history store by design. Correct for reliability, but doesn't scale to very long sessions without a trim strategy.

**Fix:**
1. Add a `trim_messages` hook in the LangGraph graph that fires when total token count exceeds 24k. It summarizes the oldest N turns into a single "session context" message.
2. Expose a `/summarize` command in the UI that the user can trigger manually before the context overflows.
3. For production: use `PostgresSaver` with a sliding window that keeps the last N turns plus the summarized history.

---

## Failure Mode 4: Empty Search Results Cause Silent Hallucination

**What breaks:** When Tavily returns no results or only loosely related results, the model sometimes presents training-data knowledge as if it came from the search — including fabricated URLs that look real.

**Observed in:** TC009 (QuantumLangLib v99), TC019 (dataparsex library) — both were made-up libraries

**What actually happened in eval:** Both cases scored 5/5 — the agent correctly said the libraries don't exist and suggested alternatives. But in earlier informal testing (before the system prompt was tuned), the agent fabricated installation instructions and function signatures for the fake libraries.

**Root cause:** The tool returns a generic "No results found" message. The model treats this as a soft signal rather than a hard stop, and may continue reasoning from training data.

**Fix:**
1. Return a machine-readable signal: `[SEARCH_EMPTY: query="{query}", results=0]`. The structured format is harder for the model to reason around.
2. System prompt addition: "If the web_search tool returns SEARCH_EMPTY, you must tell the user the information does not appear to exist online. Do not use training data to fill this gap."
3. Post-response validator: if the agent cites a URL in its response, verify that URL appeared in the tool output. If not, flag the response.

---

## Failure Mode 5: Fixed Code Is Not Re-Verified

**What breaks:** When code execution raises an exception, the agent explains the error and proposes a fix — but doesn't always run the fixed version through the REPL before presenting it. The user gets corrected code that looks authoritative but hasn't been tested.

**Not directly observed in eval** — the eval cases don't specifically test the fix-then-verify loop. This came up in manual testing.

**Root cause:** The system prompt says "ALWAYS run code in the REPL before presenting it" but doesn't enforce this for fix iterations. The LLM sometimes takes the shortcut of reasoning about the fix rather than executing it.

**Fix:**
1. System prompt: "After fixing code that failed, you MUST run the corrected version in the REPL. Never present a code fix without running it first."
2. Graph-level enforcement: add a conditional edge that checks — if the last `python_repl` call returned an error pattern, the agent must call `python_repl` again before returning a final response. This is the correct place to enforce it because it's not bypassable by prompt.
3. Add a "verified" flag to eval — currently the judge scores whether the fix is correct, not whether it was verified. Adding a separate dimension for verification would surface this pattern.

---

## Summary

| Failure Mode | Severity | Frequency | Effort to Fix |
|---|---|---|---|
| Hallucination on changing facts | High | Medium | Medium — citation post-processor |
| REPL resource abuse | High | Low | Low — Docker + timeout |
| Context overflow in long sessions | Medium | Low | Medium — trim/summarize hook |
| Empty search → silent hallucination | High | Low | Low — structured empty signal |
| Fixed code not re-verified | Medium | Medium | Low — one graph edge |

The two I'd fix first before any production deployment:

1. **REPL sandboxing** — it's a security vulnerability in its current form. Docker isolation is two commands.
2. **Citation enforcement** — hallucination on factual queries is the most visible trust failure. A post-processor that flags uncited claims would immediately improve the 2.80/5 hallucination score.
