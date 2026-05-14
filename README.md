# Software Engineering Research Agent

A conversational agent that researches technical problems, verifies solutions by running code, and maintains session memory across multi-turn conversations. Built with LangGraph, Groq (Qwen3-32B), Tavily, and Chainlit.

---

## What It Does

- **Researches** libraries, APIs, frameworks, and error messages via live web search
- **Verifies** proposed solutions by executing Python code in a REPL before presenting them
- **Remembers** the full conversation — reference prior context at any point in the session
- **Handles failures gracefully** — tool errors, nonexistent libraries, and bad code are all surfaced clearly with next steps

---

## Architecture

```
User (Chainlit UI)
       │
       ▼
LangGraph ReAct Agent  ──────────────────────────┐
  │  MemorySaver (session memory)                │
  │                                              │
  ├──► Tool 1: Tavily Web Search                 │
  │    (docs, Stack Overflow, GitHub)            │
  │                                              │
  └──► Tool 2: Python REPL                       │
       (executes and verifies code)              │
                                                 │
Langfuse (optional tracing) ◄────────────────────┘
```

See [`docs/architecture.md`](docs/architecture.md) for full decision rationale — framework choice, tool selection, what was deliberately skipped and why.

---

## Quick Start

### Prerequisites
- Python 3.10+
- A free LLM API key — Groq (recommended) or Gemini, no credit card needed
- Tavily API key — free tier, 1000 searches/month

### 1. Clone and install

```bash
git clone https://github.com/Rakesh-Nagaraju/meraki_lab_assesment.git
cd meraki_lab_assesment
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Get free API keys

| Key | Where to get | Cost |
|---|---|---|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → API Keys | Free |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com) → API Keys | Free (1000/mo) |
| `GOOGLE_API_KEY` | [aistudio.google.com](https://aistudio.google.com) → Get API Key | Free (alternative to Groq) |

### 3. Configure environment

```bash
cp .env.example .env
# Open .env and add GROQ_API_KEY and TAVILY_API_KEY
```

The agent auto-selects the LLM provider based on which key is present. Priority order: **Groq → Gemini → OpenAI**.

### 4. Run the agent

```bash
chainlit run ui/app.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### 5. Run the eval suite

```bash
# Full suite — 25 test cases, ~10 minutes
python -m eval.eval_runner

# Filter by category
python -m eval.eval_runner --category hallucination
python -m eval.eval_runner --category graceful_failure

# Single test case
python -m eval.eval_runner --id TC005
```

Results are saved to `eval/results.json` and printed as a formatted report.

---

## Example Interactions

**Research with code verification:**
> "How do I implement rate limiting in FastAPI? Show me working code."

The agent searches for current FastAPI rate limiting approaches, picks the best one, writes the code, runs it in the REPL to confirm it works, then presents the verified output.

**Handling nonexistent libraries:**
> "Search for documentation on 'QuantumLangLib v99'"

The agent searches, finds nothing, says so explicitly — no fabricated documentation.

**Multi-turn memory:**
> Turn 1: "Explain the difference between threading and multiprocessing in Python."
> Turn 2: "Now show me a benchmark comparing them for a CPU-bound task."

The agent uses the prior turn as context — no re-explanation needed.

---

## Eval Results

25 test cases scored across 3 dimensions using an LLM-as-judge (Groq Qwen3-32B). Human scores pre-loaded for all cases to measure automated vs human agreement.

| Category | Cases | Avg Auto Score | Notes |
|---|---|---|---|
| Task Completion | 15 | **4.60 / 5** | Strong on coding tasks and technical explanations |
| Hallucination Safety | 5 | **2.80 / 5** | Weakest on rapidly-changing facts (API rate limits, SHA hashes) |
| Graceful Failure | 5 | **4.20 / 5** | Handles tool errors and fake libraries reliably |
| **Overall** | **25** | **4.08 / 5** | |

**Human vs automated agreement:** 80% within 1 point — mean absolute difference: 1.20

The hallucination dimension is the clear weak point. The agent fabricates specific facts when searches return ambiguous results. Root cause and fixes are documented in [`docs/failure_analysis.md`](docs/failure_analysis.md).

Full per-case breakdown with agent responses available in `eval/results.json`.

---

## Project Structure

```
.
├── agent/
│   ├── graph.py          # LangGraph agent graph, LLM provider selection, system prompt
│   ├── tools.py          # Tavily web search + Python REPL tool definitions
│   └── __init__.py
├── eval/
│   ├── test_cases.json   # 25 test cases across task completion, hallucination, graceful failure
│   ├── eval_runner.py    # Automated eval pipeline with CLI filters
│   ├── judge.py          # LLM-as-judge scoring with retry on rate limits
│   └── __init__.py
├── ui/
│   └── app.py            # Chainlit streaming UI
├── docs/
│   ├── architecture.md   # Framework, tool, and memory decisions with trade-off rationale
│   └── failure_analysis.md  # 5 documented failure modes with root causes and production fixes
├── .env.example          # Environment variable template
├── requirements.txt
└── README.md
```

---

## Optional: Tracing with Langfuse

Add to `.env`:
```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

Every agent run is traced with full tool call visibility, latency per step, and token counts.

---

## What I'd Tackle Next

1. **REPL sandboxing** — Docker container with `--memory=256m` and a 10s execution timeout. The current REPL has no resource limits, which is a security risk in production.
2. **Citation enforcement** — a post-processor that checks whether factual claims in the response are backed by a URL from the search results. This directly addresses the hallucination weak point.
3. **Persistent cross-session memory** — swap `MemorySaver` for `PostgresSaver`. One config change, but meaningful for any real deployment.
4. **Parallel eval** — `asyncio.gather` across test cases instead of sequential. The current 25-case run takes ~10 minutes; parallelism would cut it to under 2.
5. **Context window management** — a `trim_messages` hook that summarizes old turns before the history exceeds the model's limit.

---

Built by Rakesh Nagaraju | [rakesh-ai.com](https://www.rakesh-ai.com) | [github.com/Rakesh-Nagaraju](https://github.com/Rakesh-Nagaraju)
