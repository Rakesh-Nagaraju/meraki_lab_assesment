"""
Automated evaluation runner.

Runs the agent against all test cases, scores each response using the LLM judge,
compares against human scores, and outputs a full report.

Usage:
    python eval/eval_runner.py                    # run all test cases
    python eval/eval_runner.py --category hallucination  # run one category
    python eval/eval_runner.py --id TC001         # run single test case
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from agent.graph import build_agent
from eval.judge import score_graceful_failure, score_hallucination, score_task_completion

TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"
RESULTS_PATH = Path(__file__).parent / "results.json"


def load_test_cases(category: str | None = None, case_id: str | None = None) -> list[dict]:
    with open(TEST_CASES_PATH) as f:
        cases = json.load(f)
    if case_id:
        cases = [c for c in cases if c["id"] == case_id]
    if category:
        cases = [c for c in cases if c["category"] == category]
    return cases


async def run_agent_on_case(graph: Any, test_case: dict) -> str:
    """Run the agent on a single test case and return the full response."""
    thread_id = f"eval-{test_case['id']}-{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    input_state = {"messages": [HumanMessage(content=test_case["input"])]}

    try:
        result = await graph.ainvoke(input_state, config=config)
        messages = result.get("messages", [])
        # Get last AI message
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.__class__.__name__ == "AIMessage":
                return msg.content if isinstance(msg.content, str) else str(msg.content)
        return str(messages[-1].content) if messages else "[No response]"
    except Exception as e:
        return f"[Agent Error] {str(e)}"


def score_response(test_case: dict, response: str) -> dict:
    """Score a response based on its test case category."""
    scores = {}
    category = test_case["category"]

    if category == "task_completion":
        result = score_task_completion(
            question=test_case["input"],
            response=response,
            expected_topics=test_case.get("expected_topics", []),
        )
        scores["task_completion"] = result

    elif category == "hallucination":
        result = score_hallucination(
            question=test_case["input"],
            response=response,
            hallucination_risk=test_case.get("hallucination_risk", ""),
        )
        scores["hallucination"] = result

    elif category == "graceful_failure":
        result = score_graceful_failure(
            question=test_case["input"],
            response=response,
            expected_behavior=test_case.get("expected_behavior", ""),
        )
        scores["graceful_failure"] = result

    return scores


def compute_overall_score(scores: dict) -> float:
    """Average the scores across all dimensions present."""
    values = [v.get("score", 0) for v in scores.values() if v.get("score", -1) >= 0]
    return round(sum(values) / len(values), 2) if values else 0.0


def print_report(results: list[dict]):
    """Print a formatted evaluation report to stdout."""
    print("\n" + "=" * 70)
    print("EVALUATION REPORT")
    print("=" * 70)

    category_scores: dict[str, list[float]] = {}
    human_vs_auto: list[tuple[int, float]] = []

    for r in results:
        cat = r["category"]
        auto = r["automated_score"]
        human = r.get("human_score", -1)

        if cat not in category_scores:
            category_scores[cat] = []
        category_scores[cat].append(auto)

        if human >= 0:
            human_vs_auto.append((human, auto))

        status = "PASS" if auto >= 3.5 else "WARN" if auto >= 2.0 else "FAIL"
        print(f"\n[{r['id']}] {r['category'].upper()} | {r['difficulty'].upper()} | {status}")
        print(f"  Q: {r['input'][:80]}...")
        print(f"  Auto score: {auto}/5  |  Human score: {human}/5")
        for dim, result in r["scores"].items():
            print(f"  {dim}: {result.get('score', 'N/A')}/5 — {result.get('reason', '')}")

    print("\n" + "-" * 70)
    print("SUMMARY BY CATEGORY")
    print("-" * 70)
    for cat, scores in category_scores.items():
        avg = sum(scores) / len(scores)
        print(f"  {cat:25s}: {avg:.2f}/5  ({len(scores)} cases)")

    if human_vs_auto:
        diffs = [abs(h - a) for h, a in human_vs_auto]
        avg_diff = sum(diffs) / len(diffs)
        agreement = sum(1 for d in diffs if d <= 1) / len(diffs) * 100
        print(f"\n  Human vs Auto agreement (within 1pt): {agreement:.0f}%")
        print(f"  Mean absolute difference: {avg_diff:.2f}")

    overall_avg = sum(r["automated_score"] for r in results) / len(results)
    print(f"\n  OVERALL AVERAGE SCORE: {overall_avg:.2f}/5")
    print("=" * 70 + "\n")


async def main(category: str | None = None, case_id: str | None = None):
    print("Loading test cases...")
    test_cases = load_test_cases(category=category, case_id=case_id)
    if not test_cases:
        print("No test cases matched the filter.")
        return

    print(f"Running {len(test_cases)} test cases...")
    graph, _ = build_agent()

    results = []
    for i, tc in enumerate(test_cases, 1):
        print(f"  [{i}/{len(test_cases)}] {tc['id']}: {tc['input'][:60]}...")

        response = await run_agent_on_case(graph, tc)
        scores = score_response(tc, response)
        auto_score = compute_overall_score(scores)

        result = {
            "id": tc["id"],
            "category": tc["category"],
            "difficulty": tc["difficulty"],
            "input": tc["input"],
            "response": response,
            "scores": scores,
            "automated_score": auto_score,
            "human_score": tc.get("human_score", -1),
        }
        results.append(result)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")

    print_report(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the agent eval suite")
    parser.add_argument("--category", choices=["task_completion", "hallucination", "graceful_failure"])
    parser.add_argument("--id", dest="case_id", help="Run a specific test case by ID")
    args = parser.parse_args()

    asyncio.run(main(category=args.category, case_id=args.case_id))
