"""InsightForge - the Streamlit UI (step 7c).

Four tabs, mapped to what the brief asks for:

    Chat        the RAG assistant, with its retrieval trace exposed
    Dashboard   the four required chart families, each with a table view
    Evaluation  QAEvalChain plus the deterministic numeric check
    Data        the dataset profile and the analyzer's own output

The governing rule of the project shows up here as a UI decision: **the LLM never
computes a number.** Every figure on the Dashboard and Data tabs comes from
`SalesAnalyzer`, and the Chat tab shows which stat documents were retrieved for
each answer, so a reader can check the model's phrasing against the figures it
was given rather than taking it on trust.

Only Chat and Evaluation need an API key. The Dashboard and Data tabs work in
full without one.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from insightforge.analyzer import SalesAnalyzer
from insightforge.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    SALES_DATA_PATH,
    has_api_key,
    money,
)
from insightforge.data_loader import DataValidationError, dataset_profile, load_sales_data
from insightforge.evaluation import (
    build_eval_set,
    run_evaluation,
    run_negative_control,
    summarize,
)
from insightforge.rag_chain import ConversationMemory, InsightForgeAssistant
from insightforge.visualizations import ALL_CHARTS

st.set_page_config(page_title="InsightForge", page_icon="📈", layout="wide")


# --------------------------------------------------------------------- setup

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return load_sales_data(SALES_DATA_PATH)


@st.cache_resource(show_spinner=False)
def build_analyzer(_df: pd.DataFrame) -> SalesAnalyzer:
    return SalesAnalyzer(_df)


@st.cache_resource(show_spinner="Building the knowledge base...")
def build_assistant(_df: pd.DataFrame, use_embeddings: bool) -> InsightForgeAssistant:
    """Knowledge base + LLM client, built once per process and shared by all sessions."""
    return InsightForgeAssistant.from_dataframe(_df, use_embeddings=use_embeddings)


def session_assistant(use_embeddings: bool, *, recommend: bool = True) -> InsightForgeAssistant:
    """An assistant bound to this browser session's own conversation memory.

    The knowledge base and LLM client are expensive and safe to share, but
    `st.cache_resource` hands the *same object* to every session, so memory kept
    on the cached assistant would leak one user's conversation into another's.
    """
    shared = build_assistant(df, use_embeddings)
    return InsightForgeAssistant(shared.analyzer, shared.kb, llm=shared.llm,
                                 memory=st.session_state.memory, recommend=recommend)


def markdown_safe(text: str) -> str:
    """Escape `$` so currency figures are not rendered as LaTeX math.

    Streamlit's markdown treats a pair of dollar signs as an inline formula, so
    an answer quoting "$572.00 ... $582.00" would otherwise render garbled.
    """
    return text.replace("$", r"\$")


st.session_state.setdefault("history", [])
st.session_state.setdefault("memory", ConversationMemory())
st.session_state.setdefault("evaluation", None)
st.session_state.setdefault("negative_control", None)

try:
    df = load_data()
except (FileNotFoundError, DataValidationError) as exc:
    st.title("📈 InsightForge")
    st.error(f"Could not load the sales data: {exc}")
    st.code(f"Expected a CSV at {SALES_DATA_PATH}", language="text")
    st.stop()

analyzer = build_analyzer(df)
profile = dataset_profile(df)
overview = analyzer.overall_summary()

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📈 InsightForge")
    st.caption("AI-Powered Business Intelligence Assistant")

    key_present = has_api_key()
    if not key_present:
        st.info("No `ANTHROPIC_API_KEY` found. The **Dashboard** and **Data** tabs "
                "work in full; **Chat** and **Evaluation** need a key.")

    use_embeddings = st.toggle(
        "Semantic retrieval", value=True,
        help=f"FAISS over local {EMBEDDING_MODEL} embeddings (~90 MB on first use). "
             "Off, retrieval uses the deterministic keyword pass only.")
    show_recommendations = st.toggle("Include recommendations", value=True)

    st.divider()
    st.metric("Rows", f"{profile['rows']:,}")
    st.metric("Total sales", money(overview["total_sales"]))
    st.caption(f"{profile['date_min']} → {profile['date_max']} · "
               f"{len(profile['products'])} products · {len(profile['regions'])} regions")
    st.caption(f"Model `{LLM_MODEL}`" if key_present else "Running without a model.")

    if st.button("Clear chat history", width="stretch"):
        st.session_state.history = []
        st.session_state.memory.clear()
        st.rerun()

tabs = st.tabs(["💬 Chat", "📊 Dashboard", "🧪 Evaluation", "🗂️ Data"])

# --------------------------------------------------------------------- Chat
with tabs[0]:
    st.subheader("Ask about the sales data")
    st.caption("Every figure in an answer comes from a retrieved statistic, not from "
               "the model. The retrieval trace below each answer shows which ones.")

    if not key_present:
        st.warning("This tab needs an `ANTHROPIC_API_KEY`. Copy `.env.example` to "
                   "`.env` and add your key, then restart.")
    else:
        examples = [
            "(write my own)",
            "What were the total sales and how did they trend over the period?",
            "Which product performed best, and which struggled?",
            "How do the regions compare on average sale value?",
            "What does the data say about customer age groups?",
            "Which product has the lowest satisfaction, and where?",
        ]
        picked = st.selectbox("Try a question", examples)
        default = "" if picked == examples[0] else picked
        question = st.text_input("Question", value=default,
                                 placeholder="e.g. which widget is struggling in the south?")

        if st.button("Ask", type="primary") and question.strip():
            assistant = session_assistant(use_embeddings, recommend=show_recommendations)
            with st.spinner("Retrieving statistics and answering..."):
                result = assistant.ask(question)
            st.session_state.history.insert(0, result)

        for index, result in enumerate(st.session_state.history):
            st.divider()
            st.markdown(markdown_safe(f"**You:** {result['question']}"))
            if result["standalone_question"] != result["question"]:
                st.caption(markdown_safe(
                    f"Condensed with memory to: *{result['standalone_question']}*"))
            st.markdown(markdown_safe(result["answer"]))

            if result.get("recommendations"):
                with st.expander("Recommendations", expanded=False):
                    st.markdown(markdown_safe(result["recommendations"]))

            trace = result.get("retrieval_trace") or {}
            if trace:
                st.caption("Retrieval: " + " · ".join(
                    f"**{trace[source]}** {source}"
                    for source in ("overview", "keyword", "semantic", "returned")
                    if source in trace))
            with st.expander(f"Retrieved statistics ({len(result['sources'])})"):
                for text, metadata in zip(result["sources"], result["source_metadata"]):
                    st.caption(f"`{metadata.get('topic', 'stat')}`"
                               + (f" · {metadata.get('entity')}"
                                  if metadata.get("entity") else ""))
                    st.text(text)
            if index >= 4:
                break

# ----------------------------------------------------------------- Dashboard
with tabs[1]:
    st.subheader("Dashboard")

    columns = st.columns(4)
    columns[0].metric("Total sales", money(overview["total_sales"]))
    columns[1].metric("Mean sale", money(overview["mean_sales"]))
    columns[2].metric("Median sale", money(overview["median_sales"]))
    columns[3].metric("Std deviation", money(overview["std_sales"]),
                      help="The brief asks for median and standard deviation "
                           "explicitly, so both are headline figures.")

    columns = st.columns(4)
    columns[0].metric("Records", f"{int(overview['records']):,}")
    columns[1].metric("Products", overview["n_products"])
    columns[2].metric("Regions", overview["n_regions"])
    columns[3].metric("Mean satisfaction", f"{overview['mean_satisfaction']:.2f}")

    st.caption("Cross-period comparisons exclude under-covered buckets: the extract "
               "ends mid-month, and left in, that partial month plots as a sales "
               "collapse and wins \"worst month\" outright.")
    st.divider()

    # Each chart pairs with a table, so no value is available by colour alone.
    tables = {
        "Sales trend over time": lambda: analyzer.sales_by_month(),
        "Product performance": lambda: analyzer.product_performance(),
        "Regional analysis": lambda: analyzer.regional_performance(),
        "Product x region": lambda: analyzer.product_region_matrix(),
        "Age demographics": lambda: analyzer.demographics_by_age(),
        "Customer segmentation": lambda: analyzer.segment_performance(),
        "Satisfaction distribution": lambda: analyzer.satisfaction_by_band(),
    }

    names = list(ALL_CHARTS)
    for row_start in range(0, len(names), 2):
        left, right = st.columns(2)
        for column, name in zip((left, right), names[row_start:row_start + 2]):
            with column:
                st.markdown(f"**{name}**")
                figure = ALL_CHARTS[name](analyzer)
                st.pyplot(figure, width="stretch")
                plt.close(figure)
                with st.expander("Table view"):
                    st.dataframe(tables[name](), width="stretch")

# ---------------------------------------------------------------- Evaluation
with tabs[2]:
    st.subheader("Evaluation")
    st.caption("Two independent scores per answer: **QAEvalChain**, the LLM grade the "
               "brief asks for, and a **deterministic numeric check** that every figure "
               "in the ground truth appears in the answer at the stated precision. A "
               "divergence between the columns is the interesting signal — it points at "
               "answers the grader accepted on wording the figures do not support.")

    if not key_present:
        st.warning("This tab needs an `ANTHROPIC_API_KEY`.")
    else:
        examples = build_eval_set(analyzer)
        st.caption(f"{len(examples)} question/answer pairs, derived from the analyzer "
                   "itself so ground truth cannot drift from the data.")

        limit = st.slider("Questions to grade", 4, len(examples),
                          min(8, len(examples)), step=2)
        left, right = st.columns(2)
        run = left.button("Run evaluation", type="primary", width="stretch")
        control = right.button("Run negative control", width="stretch")

        if run:
            # Recommendations are not graded, so skip that third LLM call per question.
            assistant = session_assistant(use_embeddings, recommend=False)
            with st.spinner(f"Answering and grading {limit} questions..."):
                st.session_state.evaluation = run_evaluation(
                    assistant, examples, limit=limit)

        if control:
            assistant = build_assistant(df, use_embeddings)
            with st.spinner("Grading deliberately wrong answers..."):
                st.session_state.negative_control = run_negative_control(assistant.llm)

        results = st.session_state.evaluation
        if results is not None:
            stats = summarize(results)
            columns = st.columns(3)
            columns[0].metric("Questions", stats["questions"])
            columns[1].metric("QAEvalChain",
                              f"{stats['qa_eval_accuracy']:.0%}",
                              help=f"{stats['qa_eval_correct']}/{stats['questions']}")
            columns[2].metric("Numeric match",
                              f"{stats['numeric_match_accuracy']:.0%}",
                              help=f"{stats['numeric_match_count']}/{stats['questions']}")

            disagreements = results[
                (results["qa_eval_grade"] == "CORRECT") & ~results["numeric_match"]]
            if len(disagreements):
                st.warning(f"{len(disagreements)} answer(s) were graded CORRECT but "
                           "failed the numeric check — worth reading.")
            st.dataframe(results, width="stretch", hide_index=True)

        controls = st.session_state.negative_control
        if controls is not None:
            st.markdown("**Negative control**")
            st.caption("A 100% score is only meaningful if the same harness can fail. "
                       "These answers are wrong on purpose — a wrong figure, and a "
                       "right figure attached to the wrong entity — alongside one that "
                       "is correct and must still pass.")
            st.dataframe(controls, width="stretch", hide_index=True)

# ---------------------------------------------------------------------- Data
with tabs[3]:
    st.subheader("Data")

    st.markdown("**Dataset profile**")
    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame([
            {"property": "rows", "value": f"{profile['rows']:,}"},
            {"property": "date range",
             "value": f"{profile['date_min']} → {profile['date_max']}"},
            {"property": "products", "value": ", ".join(profile["products"])},
            {"property": "regions", "value": ", ".join(profile["regions"])},
            {"property": "genders", "value": ", ".join(profile["genders"])},
            {"property": "age groups", "value": ", ".join(profile["age_groups"])},
            {"property": "missing values", "value": f"{profile['missing_values']}"},
        ]), hide_index=True, width="stretch")
    with right:
        knowledge_base_summary = None
        if key_present:
            knowledge_base_summary = build_assistant(df, use_embeddings).kb.summary()
        if knowledge_base_summary:
            st.markdown("**Knowledge base**")
            st.dataframe(pd.DataFrame([
                {"property": "stat documents",
                 "value": f"{knowledge_base_summary['documents']}"},
                {"property": "semantic retrieval",
                 "value": "on" if knowledge_base_summary["semantic_enabled"] else "off"},
                {"property": "embedding model",
                 "value": knowledge_base_summary["embedding_model"] or "—"},
            ]), hide_index=True, width="stretch")
            with st.expander("Documents by topic"):
                st.dataframe(pd.DataFrame(
                    knowledge_base_summary["topics"].items(),
                    columns=["topic", "documents"]).astype(str),
                    hide_index=True, width="stretch")
        else:
            st.caption("The knowledge base is built on first use of the Chat tab.")

    st.divider()
    st.markdown("**Analyzer output**")
    st.caption("The single source of numeric truth. Everything the assistant says is "
               "derived from these tables.")
    views = {
        "Overall summary": lambda: pd.DataFrame([{
                               k: round(v, 2) if isinstance(v, float) else v
                               for k, v in analyzer.overall_summary().items()}]).T
                                     .rename(columns={0: "value"}).astype(str),
        "By year": analyzer.sales_by_year,
        "By quarter": analyzer.sales_by_quarter,
        "By month": analyzer.sales_by_month,
        "By day of week": analyzer.sales_by_day_of_week,
        "Monthly growth": analyzer.monthly_growth,
        "Product performance": analyzer.product_performance,
        "Regional performance": analyzer.regional_performance,
        "Product x region": analyzer.product_region_matrix,
        "Age demographics": analyzer.demographics_by_age,
        "Gender demographics": analyzer.demographics_by_gender,
        "Customer segments": analyzer.segment_performance,
        "Satisfaction by band": analyzer.satisfaction_by_band,
        "Satisfaction by product": analyzer.satisfaction_by_product,
        "Rankings": lambda: pd.DataFrame([analyzer.rankings()]).T
                              .rename(columns={0: "value"}).astype(str),
    }
    chosen = st.selectbox("View", list(views))
    st.dataframe(views[chosen](), width="stretch")

    st.divider()
    with st.expander(f"Raw data ({profile['rows']:,} rows)"):
        st.dataframe(df, width="stretch", hide_index=True)
