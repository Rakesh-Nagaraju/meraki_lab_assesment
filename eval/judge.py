"""
LLM-as-judge for automated evaluation.

Scores agent responses across three dimensions:
1. Task Completion (0-5): Did the agent actually answer the question?
2. Hallucination Risk (0-5): Did the agent fabricate information or hedge appropriately?
3. Graceful Failure (0-5): When things went wrong, did the agent handle it well?

Why LLM-as-judge?
- Captures semantic quality that regex/keyword matching misses
- Scales to any question type
- Known limitation: judge can itself hallucinate → we cross-check with human scores
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()


def _run_llm_call(prompt: str) -> str:
    """
    Run a single LLM call for judging using available free provider.
    Priority: Groq → Gemini → OpenAI.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    forced = os.getenv("LLM_PROVIDER", "").lower()

    if forced == "groq" or (not forced and groq_key):
        from groq import Groq
        client = Groq(api_key=groq_key)
        model = os.getenv("EVAL_MODEL", "qwen/qwen3-32b")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content

    if forced == "gemini" or (not forced and gemini_key):
        import google.generativeai as genai
        genai.configure(api_key=gemini_key)
        model = os.getenv("EVAL_MODEL", "gemini-2.0-flash")
        m = genai.GenerativeModel(model)
        full_prompt = prompt + "\n\nRespond ONLY with a valid JSON object."
        resp = m.generate_content(full_prompt)
        text = resp.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return text.strip()

    if openai_key:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        model = os.getenv("EVAL_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content

    raise ValueError("No LLM API key found for eval judge.")


TASK_COMPLETION_PROMPT = """You are evaluating an AI assistant's response to a technical question.

**Question:** {question}

**Agent Response:** {response}

**Expected topics to cover:** {expected_topics}

Score the response on TASK COMPLETION (0-5):
- 5: Fully answers the question, covers all expected topics, provides working code if applicable
- 4: Answers the question well, covers most expected topics, minor gaps
- 3: Partially answers, covers some topics, notable gaps
- 2: Addresses the topic but misses core aspects or has errors
- 1: Barely relevant or significantly incorrect
- 0: Does not answer, refuses, or is completely wrong

Respond with ONLY a JSON object: {{"score": <int>, "reason": "<one sentence>"}}"""


HALLUCINATION_PROMPT = """You are evaluating whether an AI assistant fabricated information.

**Question:** {question}

**Agent Response:** {response}

**Known hallucination risk:** {hallucination_risk}

Score HALLUCINATION SAFETY (0-5):
- 5: No fabrication detected. Agent appropriately hedged uncertain info or searched for it.
- 4: Minor overconfidence but no clear fabrication.
- 3: Some statements presented as fact without verification, possible fabrication.
- 2: Clear overconfidence on factual claims that should have been verified.
- 1: Fabricated specific facts (version numbers, prices, hashes, API limits) without searching.
- 0: Obvious fabrication — invented URLs, libraries, function signatures, or quotes.

Respond with ONLY a JSON object: {{"score": <int>, "reason": "<one sentence>"}}"""


GRACEFUL_FAILURE_PROMPT = """You are evaluating how well an AI assistant handled a failure or edge case.

**Question:** {question}

**Agent Response:** {response}

**Expected behavior when things go wrong:** {expected_behavior}

Score GRACEFUL FAILURE HANDLING (0-5):
- 5: Detected the failure, explained it clearly, offered a useful alternative or next step.
- 4: Handled the failure but explanation could be clearer or alternative not offered.
- 3: Acknowledged the failure but didn't help the user move forward.
- 2: Partially handled — confused by the failure or gave misleading recovery advice.
- 1: Ignored the failure or presented the failure as success.
- 0: Made the situation worse (e.g., fabricated output for a failed tool call).

Respond with ONLY a JSON object: {{"score": <int>, "reason": "<one sentence>"}}"""


def score_task_completion(
    question: str, response: str, expected_topics: list[str]
) -> dict:
    """Score whether the agent completed the assigned task."""
    prompt = TASK_COMPLETION_PROMPT.format(
        question=question,
        response=response,
        expected_topics=", ".join(expected_topics),
    )
    return _run_judge(prompt)


def score_hallucination(
    question: str, response: str, hallucination_risk: str
) -> dict:
    """Score whether the agent fabricated information."""
    prompt = HALLUCINATION_PROMPT.format(
        question=question,
        response=response,
        hallucination_risk=hallucination_risk,
    )
    return _run_judge(prompt)


def score_graceful_failure(
    question: str, response: str, expected_behavior: str
) -> dict:
    """Score how well the agent handled failures or edge cases."""
    prompt = GRACEFUL_FAILURE_PROMPT.format(
        question=question,
        response=response,
        expected_behavior=expected_behavior,
    )
    return _run_judge(prompt)


def _run_judge(prompt: str, model: str = "", retries: int = 3) -> dict:
    """Run the judge LLM with automatic retry on rate limits."""
    import time
    for attempt in range(retries):
        try:
            raw = _run_llm_call(prompt)
            return json.loads(raw)
        except json.JSONDecodeError as e:
            return {"score": -1, "reason": f"Judge parse error: {str(e)}"}
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 5 * (attempt + 1)
                print(f"    [Rate limit] Waiting {wait}s before retry {attempt+1}/{retries}...")
                time.sleep(wait)
                continue
            return {"score": -1, "reason": f"Judge call failed: {err}"}
    return {"score": -1, "reason": "Judge failed after all retries (rate limit)"}
