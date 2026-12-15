"""Pin the analysis layer against independently computed pandas ground truth.

If these pass, every figure the LLM can quote is correct by construction.
"""
from __future__ import annotations

import pandas as pd
import pytest

from insightforge.analyzer import SalesAnalyzer, drop_partial_periods
from insightforge.data_loader import (
    DataValidationError,
    load_sales_data,
    dataset_profile,
)
from insightforge.evaluation import numeric_match
from insightforge.knowledge_base import KnowledgeBase
from insightforge.retriever import InsightForgeRetriever


@pytest.fixture(scope="module")
def df():
    return load_sales_data()


@pytest.fixture(scope="module")
def analyzer(df):
    return SalesAnalyzer(df)


@pytest.fixture(scope="module")
def kb(analyzer):
    return KnowledgeBase.from_analyzer(analyzer, use_embeddings=False)


# ------------------------------------------------------------------ loading
def test_schema_and_derived_columns(df):
    for col in ("Year", "Quarter", "YearMonth", "AgeGroup", "SatisfactionBand"):
        assert col in df.columns
    assert df["Date"].is_monotonic_increasing
    assert df[["Sales", "Customer_Age"]].isna().sum().sum() == 0


def test_profile_matches_frame(df):
    p = dataset_profile(df)
    assert p["rows"] == len(df)
    assert p["missing_values"] == 0
    assert p["date_min"] <= p["date_max"]


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_sales_data("does/not/exist.csv")


def test_bad_schema_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Product\n2022-01-01,Widget A\n")
    with pytest.raises(DataValidationError):
        load_sales_data(bad)


# ----------------------------------------------------------------- analysis
def test_overall_summary_matches_pandas(df, analyzer):
    o = analyzer.overall_summary()
    assert o["total_sales"] == pytest.approx(df["Sales"].sum())
    assert o["median_sales"] == pytest.approx(df["Sales"].median())
    assert o["std_sales"] == pytest.approx(df["Sales"].std())
    assert o["mean_age"] == pytest.approx(df["Customer_Age"].mean())


def test_group_totals_reconcile_to_grand_total(df, analyzer):
    """Every partition of the data must sum back to the same grand total."""
    grand = df["Sales"].sum()
    for frame, col in (
        (analyzer.product_performance(), "Product"),
        (analyzer.regional_performance(), "Region"),
        (analyzer.demographics_by_age(), "AgeGroup"),
        (analyzer.demographics_by_gender(), "Customer_Gender"),
        (analyzer.sales_by_year(), "Year"),
    ):
        assert frame["total_sales"].sum() == pytest.approx(grand), col
        assert frame["orders"].sum() == len(df), col


def test_rankings_agree_with_sorted_tables(analyzer):
    r = analyzer.rankings()
    assert r["best_product"] == analyzer.product_performance().iloc[0]["Product"]
    assert r["best_region"] == analyzer.regional_performance().iloc[0]["Region"]


def test_rankings_exclude_partial_months(analyzer):
    """A 4-day trailing month must not be reported as the worst month."""
    months = analyzer.sales_by_month()
    partial = months[months["orders"] < months["orders"].max() * 0.7]["YearMonth"]
    assert analyzer.rankings()["worst_month"] not in set(partial)


def test_drop_partial_periods_keeps_frame_when_all_partial():
    frame = pd.DataFrame({"orders": [1, 1, 1], "total_sales": [1.0, 2.0, 3.0]})
    assert len(drop_partial_periods(frame)) == 3


def test_product_region_matrix_totals(df, analyzer):
    assert analyzer.product_region_matrix().values.sum() == pytest.approx(df["Sales"].sum())


# ------------------------------------------------------------ knowledge base
def test_documents_are_self_describing(kb):
    assert len(kb.documents) > 100
    for doc in kb.documents:
        assert doc.metadata.get("topic")
        assert len(doc.page_content) > 40
    topics = {d.metadata["topic"] for d in kb.documents}
    for required in ("product", "region", "year", "age_group", "segment"):
        assert required in topics


def test_overview_document_carries_grand_total(df, kb):
    overview = kb.by_metadata(scope="overview")[0].page_content
    assert f"{df['Sales'].sum():,.2f}" in overview


# ---------------------------------------------------------------- retriever
def test_retriever_always_includes_overview(kb):
    docs = InsightForgeRetriever(kb=kb).invoke("something entirely unrelated")
    assert any(d.metadata.get("scope") == "overview" for d in docs)


def test_retriever_routes_named_entities(kb):
    r = InsightForgeRetriever(kb=kb)
    docs = r.invoke("How did Widget A do in the West region?")
    keys = {d.metadata.get("key") for d in docs}
    assert "Widget A" in keys and "West" in keys
    assert "Widget A|West" in keys


def test_retriever_ranks_within_a_named_region(kb):
    # A follow-up resolved by memory often names only one side of the matrix.
    keys = {d.metadata.get("key")
            for d in InsightForgeRetriever(kb=kb).invoke(
                "Which product sold best in the West region?")}
    assert {f"Widget {w}|West" for w in "ABCD"} <= keys


def test_retriever_compares_a_named_product_across_regions(kb):
    keys = {d.metadata.get("key")
            for d in InsightForgeRetriever(kb=kb).invoke(
                "Which region is strongest for Widget C?")}
    assert {f"Widget C|{r}" for r in ("East", "North", "South", "West")} <= keys


def test_assistant_keeps_a_caller_supplied_empty_memory(analyzer, kb):
    from insightforge.rag_chain import ConversationMemory, InsightForgeAssistant

    memory = ConversationMemory()  # empty, so falsy via __len__
    assistant = InsightForgeAssistant(analyzer, kb, llm=object(), memory=memory)
    assert assistant.memory is memory


def test_retriever_routes_time_periods(kb):
    r = InsightForgeRetriever(kb=kb)
    assert "2023" in {d.metadata.get("key") for d in r.invoke("total sales in 2023")}
    assert "2023-Q2" in {d.metadata.get("key") for d in r.invoke("how about 2023-Q2?")}


def test_retriever_respects_max_docs(kb):
    r = InsightForgeRetriever(kb=kb, max_docs=5)
    assert len(r.invoke("compare every product and every region")) <= 5


# --------------------------------------------------------------- evaluation
@pytest.mark.parametrize(
    "expected,actual,ok",
    [
        ("Total sales were $1,383,220.00.", "Total sales: $1,383,220", True),
        ("Total sales were $1,383,220.00.", "Total sales: $1,383,221", False),
        ("The mean is $553.29.", "About $553.3 on average", True),
        ("Widget A sold the most.", "Widget A led the way.", True),
    ],
)
def test_numeric_match(expected, actual, ok):
    assert numeric_match(expected, actual) is ok
