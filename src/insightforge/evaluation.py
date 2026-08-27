"""Step 7 (part 1) - Model evaluation with QAEvalChain.

The ground-truth answers are computed from the same pandas analysis that feeds
the knowledge base, so the eval set can never drift from the data. Alongside the
LLM grade we record a deterministic numeric check, which gives a second, cheap
signal that does not depend on a grader model's judgement.
"""
from __future__ import annotations

import re

import pandas as pd
# QAEvalChain lives in langchain.evaluation on LangChain 0.3.x and moved to
# langchain_classic in 1.x. Support both so the project runs on either stack.
try:
    from langchain.evaluation.qa import QAEvalChain
except ImportError:  # LangChain >= 1.0
    from langchain_classic.evaluation.qa import QAEvalChain

from langchain_core.prompts import PromptTemplate

from .analyzer import SalesAnalyzer
from .config import money
from .prompts import EVAL_PROMPT_TEMPLATE
from .rag_chain import InsightForgeAssistant

EVAL_PROMPT = PromptTemplate(
    input_variables=["query", "answer", "result"], template=EVAL_PROMPT_TEMPLATE
)


def build_eval_set(analyzer: SalesAnalyzer) -> list[dict]:
    """Generate question/ground-truth pairs directly from the analysis."""
    o = analyzer.overall_summary()
    r = analyzer.rankings()
    prod = analyzer.product_performance().set_index("Product")
    reg = analyzer.regional_performance().set_index("Region")
    years = analyzer.sales_by_year().set_index("Year")
    quarters = analyzer.sales_by_quarter().set_index("Quarter")
    ages = analyzer.demographics_by_age().set_index("AgeGroup")
    genders = analyzer.demographics_by_gender().set_index("Customer_Gender")
    pr = analyzer.product_by_region().set_index(["Product", "Region"])
    sat = analyzer.satisfaction_by_product()

    y0 = int(years.index.min()) + 1          # a fully-covered year
    q0 = str(quarters.index[4])              # a fully-covered quarter
    p0, r0 = "Widget A", "West"

    examples = [
        ("What were total sales across the whole dataset?",
         f"Total sales were {money(o['total_sales'])}."),
        ("What is the median sale value?",
         f"The median sale value is {money(o['median_sales'])}."),
        ("What is the standard deviation of sales?",
         f"The standard deviation of sales is {money(o['std_sales'])}."),
        ("What is the mean sale value?",
         f"The mean sale value is {money(o['mean_sales'])}."),
        ("How many sales records are in the dataset?",
         f"There are {o['records']} records."),
        ("What date range does the data cover?",
         f"The data covers {o['date_min']} to {o['date_max']}."),
        ("Which product sold the most overall?",
         f"{r['best_product']} sold the most, with "
         f"{money(prod.loc[r['best_product'], 'total_sales'])} in total sales."),
        ("Which product sold the least overall?",
         f"{r['worst_product']} sold the least, with "
         f"{money(prod.loc[r['worst_product'], 'total_sales'])} in total sales."),
        ("Which region generated the most revenue?",
         f"The {r['best_region']} region generated the most, with "
         f"{money(reg.loc[r['best_region'], 'total_sales'])}."),
        ("Which region generated the least revenue?",
         f"The {r['worst_region']} region generated the least, with "
         f"{money(reg.loc[r['worst_region'], 'total_sales'])}."),
        (f"What were total sales in {y0}?",
         f"Total sales in {y0} were {money(years.loc[y0, 'total_sales'])}."),
        (f"How many orders were there in {y0}?",
         f"There were {int(years.loc[y0, 'orders'])} orders in {y0}."),
        (f"What were total sales in {q0}?",
         f"Total sales in {q0} were {money(quarters.loc[q0, 'total_sales'])}."),
        (f"What were total sales for {p0}?",
         f"{p0} had total sales of {money(prod.loc[p0, 'total_sales'])}."),
        (f"What is the average sale value for {p0}?",
         f"The mean sale value for {p0} is {money(prod.loc[p0, 'mean_sales'])}."),
        (f"What were total sales in the {r0} region?",
         f"The {r0} region had total sales of {money(reg.loc[r0, 'total_sales'])}."),
        (f"How did {p0} perform in the {r0} region?",
         f"{p0} in the {r0} region had total sales of "
         f"{money(pr.loc[(p0, r0), 'total_sales'])} across "
         f"{int(pr.loc[(p0, r0), 'orders'])} orders."),
        ("What is the average customer age?",
         f"The mean customer age is {o['mean_age']:.1f}."),
        ("What is the average customer satisfaction score?",
         f"Mean customer satisfaction is {o['mean_satisfaction']:.2f} out of 5."),
        ("Which customer segment generates the most revenue?",
         f"The {r['best_segment']} segment generates the most revenue."),
        ("How much revenue came from female customers?",
         f"Female customers accounted for "
         f"{money(genders.loc['Female', 'total_sales'])}."),
        ("Which age group spends the most in total?",
         f"The {ages['total_sales'].idxmax()} age group spends the most, at "
         f"{money(ages['total_sales'].max())}."),
        ("Which product has the highest average customer satisfaction?",
         f"{sat.iloc[0]['Product']} has the highest mean satisfaction at "
         f"{sat.iloc[0]['mean_satisfaction']:.2f}."),
        ("What was the single largest individual sale?",
         f"The largest individual sale was {money(o['max_sales'])}."),
    ]
    return [{"query": q, "answer": a} for q, a in examples]


NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[tuple[float, int]]:
    """Extract numbers as (value, decimal places as written)."""
    out = []
    for raw in NUMBER_RE.findall(text or ""):
        cleaned = raw.replace(",", "")
        try:
            value = float(cleaned)
        except ValueError:
            continue
        decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
        out.append((value, decimals))
    return out


def numeric_match(expected: str, actual: str) -> bool:
    """True when every figure in the ground truth appears in the prediction.

    Two numbers agree if they are equal once both are rounded to the *lesser*
    precision of the pair. That absorbs legitimate rounding ($553.29 quoted as
    $553.3) without letting a genuinely different figure through - a relative
    tolerance would wave past a $1,383,221 answer to a $1,383,220 question.
    """
    want, got = _numbers(expected), _numbers(actual)
    if not want:
        return True
    for w_val, w_dec in want:
        if not any(
            round(w_val, min(w_dec, g_dec)) == round(g_val, min(w_dec, g_dec))
            for g_val, g_dec in got
        ):
            return False
    return True


def run_evaluation(
    assistant: InsightForgeAssistant,
    examples: list[dict] | None = None,
    *,
    limit: int | None = None,
    grader_llm=None,
) -> pd.DataFrame:
    """Answer every eval question, then grade with QAEvalChain."""
    examples = examples or build_eval_set(assistant.analyzer)
    if limit:
        examples = examples[:limit]

    predictions = []
    for ex in examples:
        # Memory is bypassed so each question is graded independently.
        result = assistant.ask(ex["query"], use_memory=False)
        predictions.append({"result": result["answer"]})

    eval_chain = QAEvalChain.from_llm(
        llm=grader_llm or assistant.llm, prompt=EVAL_PROMPT
    )
    graded = eval_chain.evaluate(
        examples, predictions,
        question_key="query", answer_key="answer", prediction_key="result",
    )

    rows = []
    for ex, pred, grade in zip(examples, predictions, graded):
        raw = grade.get("results") or grade.get("text") or ""
        verdict = "CORRECT" if "INCORRECT" not in raw.upper() and "CORRECT" in raw.upper() else "INCORRECT"
        rows.append({
            "question": ex["query"],
            "expected": ex["answer"],
            "predicted": pred["result"],
            "qa_eval_grade": verdict,
            "numeric_match": numeric_match(ex["answer"], pred["result"]),
            "grader_note": " ".join(raw.split())[:300],
        })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> dict:
    n = len(results)
    if not n:
        return {"questions": 0}
    correct = int((results["qa_eval_grade"] == "CORRECT").sum())
    numeric = int(results["numeric_match"].sum())
    return {
        "questions": n,
        "qa_eval_correct": correct,
        "qa_eval_accuracy": round(correct / n, 4),
        "numeric_match_count": numeric,
        "numeric_match_accuracy": round(numeric / n, 4),
    }


# --------------------------------------------------------------- negative control
NEGATIVE_CONTROLS = [
    # (ground truth, deliberately wrong answer, what it proves)
    ("Total sales were $1,383,220.00.",
     "Total sales were $2,900,000.00.",
     "a wrong figure is rejected"),
    ("Widget A sold the most, with $375,235.00 in total sales.",
     "Widget D sold the most, with $375,235.00 in total sales.",
     "a right figure attached to the wrong entity is rejected"),
    ("The median sale value is $552.50.",
     "The median sale value is $552.50.",
     "a correct answer still passes"),
]


def run_negative_control(llm) -> pd.DataFrame:
    """Feed the grader known-bad answers to prove the harness discriminates.

    A 100% score is only meaningful if the harness can fail. This also shows why
    both metrics are needed: case 2 quotes a correct figure against the wrong
    product, so the deterministic numeric check passes while QAEvalChain
    correctly rejects it.
    """
    examples = [{"query": "control", "answer": truth} for truth, _, _ in NEGATIVE_CONTROLS]
    predictions = [{"result": wrong} for _, wrong, _ in NEGATIVE_CONTROLS]
    graded = QAEvalChain.from_llm(llm=llm, prompt=EVAL_PROMPT).evaluate(
        examples, predictions,
        question_key="query", answer_key="answer", prediction_key="result",
    )
    rows = []
    for (truth, wrong, purpose), grade in zip(NEGATIVE_CONTROLS, graded):
        raw = grade.get("results") or grade.get("text") or ""
        verdict = ("CORRECT" if "INCORRECT" not in raw.upper() and "CORRECT" in raw.upper()
                   else "INCORRECT")
        rows.append({
            "proves": purpose,
            "expected": truth,
            "submitted": wrong,
            "qa_eval_grade": verdict,
            "numeric_match": numeric_match(truth, wrong),
        })
    return pd.DataFrame(rows)
