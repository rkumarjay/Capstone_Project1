#!/usr/bin/env python
"""Run the QAEvalChain evaluation and write reports/evaluation.md.

Requires ANTHROPIC_API_KEY: this is the one part of the project that needs a
live model, because it grades the assistant's real answers.
"""
from __future__ import annotations

import argparse
import sys

from insightforge.analyzer import SalesAnalyzer
from insightforge.config import LLM_MODEL, REPORTS_DIR, has_api_key
from insightforge.data_loader import load_sales_data
from insightforge.evaluation import (
    build_eval_set,
    run_evaluation,
    run_negative_control,
    summarize,
)
from insightforge.knowledge_base import KnowledgeBase
from insightforge.rag_chain import InsightForgeAssistant


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="grade only the first N questions")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--negative-control", action="store_true",
                    help="also grade known-bad answers to prove the harness can fail")
    args = ap.parse_args()

    if not has_api_key():
        print("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add "
              "your key, then re-run.", file=sys.stderr)
        return 1

    # Preflight: a valid key with an unfunded account fails on every question,
    # so check once with a 1-token call rather than 24 times with a traceback.
    try:
        from insightforge.rag_chain import build_llm
        build_llm(max_tokens=1).invoke("hi")
    except Exception as exc:
        msg = str(exc)
        if "credit balance" in msg.lower():
            print("Your API key is valid but the account has no credits.\n"
                  "Add credits at console.anthropic.com -> Plans & Billing, "
                  "then re-run.", file=sys.stderr)
        elif "authentication" in msg.lower() or "401" in msg:
            print("ANTHROPIC_API_KEY was rejected. Check the value in .env.",
                  file=sys.stderr)
        else:
            print(f"Could not reach the Anthropic API: {msg}", file=sys.stderr)
        return 1

    df = load_sales_data()
    analyzer = SalesAnalyzer(df)
    kb = KnowledgeBase.from_analyzer(analyzer, use_embeddings=not args.no_embeddings)
    # Recommendations are off here: evaluation grades the analytical answer only.
    assistant = InsightForgeAssistant(analyzer, kb, recommend=False)

    examples = build_eval_set(analyzer)
    total = args.limit or len(examples)
    print(f"Grading {total} questions with {LLM_MODEL} ...")

    results = run_evaluation(assistant, examples, limit=args.limit)
    stats = summarize(results)
    print(stats)

    L = ["# InsightForge - model evaluation\n",
         f"Grader: `QAEvalChain` on `{LLM_MODEL}`. "
         "Ground truth is computed with pandas by `build_eval_set`, so it cannot "
         "drift from the data.\n",
         "## Summary\n",
         f"- Questions graded: **{stats['questions']}**",
         f"- QAEvalChain accuracy: **{stats['qa_eval_accuracy']:.1%}** "
         f"({stats['qa_eval_correct']}/{stats['questions']})",
         f"- Deterministic numeric match: **{stats['numeric_match_accuracy']:.1%}** "
         f"({stats['numeric_match_count']}/{stats['questions']})\n",
         "The numeric check is independent of the grader model: it asserts every "
         "figure in the ground truth appears in the answer at the stated "
         "precision. A gap between the two columns points at wording the grader "
         "accepted but the figures do not support (or vice versa).\n",
         "## Per-question results\n",
         "| # | Question | Grade | Numeric | Expected |",
         "|---|---|---|---|---|"]
    for i, row in enumerate(results.itertuples(index=False), 1):
        mark = "PASS" if row.qa_eval_grade == "CORRECT" else "FAIL"
        num = "yes" if row.numeric_match else "no"
        L.append(f"| {i} | {row.question} | {mark} | {num} | {row.expected} |")

    if args.negative_control:
        print("Running negative control ...")
        control = run_negative_control(assistant.llm)
        L += ["\n## Harness validation (negative control)\n",
              "A perfect score only means something if the harness can fail. These "
              "are deliberately wrong answers fed to the same grader.\n",
              "| Proves | Submitted answer | QAEvalChain | Numeric |",
              "|---|---|---|---|"]
        for row in control.itertuples(index=False):
            L.append(f"| {row.proves} | {row.submitted} | {row.qa_eval_grade} | "
                     f"{'yes' if row.numeric_match else 'no'} |")
        L.append("\nRow 2 is the reason both metrics exist: it quotes a correct "
                 "figure against the wrong product, so the deterministic numeric "
                 "check passes while QAEvalChain rejects it.\n")

    failures = results[(results["qa_eval_grade"] != "CORRECT") | (~results["numeric_match"])]
    if not failures.empty:
        L.append("\n## Failures in detail\n")
        for row in failures.itertuples(index=False):
            L.append(f"**{row.question}**\n")
            L.append(f"- Expected: {row.expected}")
            L.append(f"- Predicted: {row.predicted}")
            L.append(f"- Grader note: {row.grader_note}\n")

    out = REPORTS_DIR / "evaluation.md"
    out.write_text("\n".join(L))
    results.to_csv(REPORTS_DIR / "evaluation_results.csv", index=False)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
