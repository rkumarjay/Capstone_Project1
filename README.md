# InsightForge — AI-Powered Business Intelligence Assistant

Capstone implementation of *Enabling AI-Powered Business Intelligence for
Organizations*. InsightForge answers natural-language questions about a sales
dataset by retrieving **pre-computed pandas statistics** and grounding a Claude
model on them, then presents the same analysis as a Streamlit dashboard.

The core design decision: **the LLM never computes a number.** Every figure is
calculated by `SalesAnalyzer`, rendered into narrative "stat documents", and
retrieved. The model's job is interpretation and phrasing only, which is what
makes the answers reproducible and the evaluation meaningful.

---

## Requirement → implementation map

The brief lists seven numbered steps. Each maps to one module:

| # | Requirement (from the brief) | Implemented in |
|---|---|---|
| 1 | Data preparation — analyse pre-prepared data, not cleaning | [`data_loader.py`](src/insightforge/data_loader.py) |
| 2 | Knowledge base creation — load, explore, structure for retrieval | [`knowledge_base.py`](src/insightforge/knowledge_base.py) |
| 3a | Advanced data summary — time period, product, region, demographics, median & std dev | [`analyzer.py`](src/insightforge/analyzer.py) |
| 3b | RAG integration — pandas, **custom retriever**, prompt engineering | [`retriever.py`](src/insightforge/retriever.py), [`prompts.py`](src/insightforge/prompts.py) |
| 4 | Chain prompts — coherent, contextually relevant responses | [`prompts.py`](src/insightforge/prompts.py) (condense → answer → recommend) |
| 5 | RAG system setup — detailed, accurate answers from retrieved data | [`rag_chain.py`](src/insightforge/rag_chain.py) |
| 6 | Memory integration — retain context across interactions | [`rag_chain.py`](src/insightforge/rag_chain.py) (`ConversationMemory`) |
| 7a | Model evaluation — **QAEvalChain** | [`evaluation.py`](src/insightforge/evaluation.py) |
| 7b | Data visualization — 4 required chart families | [`visualizations.py`](src/insightforge/visualizations.py) |
| 7c | **Streamlit UI** | [`app.py`](app.py) |

---

> **Visual overview:** [`docs/overview.html`](docs/overview.html) is a standalone
> page explaining the architecture, tech stack and setup with diagrams. Open it in
> a browser.

## Install and run locally

Nothing needs to be installed first — not even Python. `uv` downloads its own
interpreter, so your system Python is never touched. Allow ~10 minutes and 2 GB.

```bash
# 1. Install uv  (Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex")
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env          # or just open a new terminal
uv --version                         # confirm it's on PATH

# 2. From the project folder, create the environment and install everything
cd path/to/Capstone_Project1
uv venv --python 3.12
uv pip install -e ".[dev]"

# 3. Add your API key  (optional — only Chat and Evaluation need it)
cp .env.example .env                 # then set ANTHROPIC_API_KEY=sk-ant-...

# 4. Run
.venv/bin/streamlit run app.py       # opens http://localhost:8501
```

**Without an API key** the Dashboard and Data tabs still work in full, as do all
23 tests — only Chat and Evaluation need one.

> **A Claude.ai subscription does not include API access.** Create a key at
> console.anthropic.com → Settings → API Keys, *and* purchase credits under
> Plans & Billing. They are separate steps.

### Troubleshooting

| What you see | What it means |
|---|---|
| `uv: command not found` | The installer finished but your shell hasn't picked it up. Run `source $HOME/.local/bin/env`, or open a new terminal. |
| `permission denied: ./.venv/bin/activate` | Nothing is broken — `activate` must be *sourced*, not executed: `source .venv/bin/activate`. Or skip activation and call `.venv/bin/python` directly, as every command here does. |
| `Your credit balance is too low` | The key is valid but the account has no funds. Add credits under Plans & Billing. |
| First launch hangs for a minute | Downloading the local embedding model (~90 MB), once only. To skip it, turn off **Semantic retrieval** in the sidebar or pass `--no-embeddings`. |
| `Port 8501 is already in use` | Another Streamlit instance is running. Use `--server.port 8502`. |
| Chat tab says no API key | `.env` is missing or misspelled — it must read `ANTHROPIC_API_KEY=` exactly, no quotes or spaces around `=`. |

### Generate the reports

```bash
.venv/bin/python scripts/run_part1.py          # → reports/part1_analysis.md + figures
.venv/bin/python scripts/run_eval.py           # → reports/evaluation.md (needs a key)
.venv/bin/python -m pytest                     # 23 tests, no key needed
```

Add `--no-embeddings` to either script to skip the sentence-transformers
download and use deterministic keyword retrieval only.

---

## How it works

```
sales_data.csv
      │
      ▼
 data_loader ──► analyzer ──► 171 narrative "stat documents"
                    │                    │
                    │                    ├──► FAISS index (local embeddings)
                    │                    │
                    │                    ▼
                    │            InsightForgeRetriever  ◄── the custom retriever
                    │            ├─ always inject overview stats
                    │            ├─ keyword pass: named entities → exact docs
                    │            └─ semantic pass: free-form phrasing
                    │                    │
                    ▼                    ▼
             visualizations      condense → answer → recommend  ◄── chained prompts
                    │                    │         ▲
                    │                    │         └── ConversationMemory
                    ▼                    ▼
              Streamlit dashboard   Streamlit chat
```

### The custom retriever

The brief asks for *"a custom retriever to extract relevant statistics"*, so
retrieval is hybrid rather than purely semantic:

1. **Overview injection** — headline totals are always in context, so the model
   can never invent a grand total.
2. **Deterministic keyword pass** — products, regions, years (`2023`), quarters
   (`2023-Q2`), months (`2023-04`, `April 2023`), genders and age bands are
   parsed out of the question and their stat documents pulled by *exact metadata
   match*, not similarity.
3. **Semantic pass** — FAISS over local `all-MiniLM-L6-v2` embeddings catches
   phrasing the keyword pass misses ("which widget is struggling in the south?").

Every call records a trace (`{'keyword': 3, 'semantic': 5, 'overview': 2}`),
surfaced in the UI so retrieval behaviour is inspectable rather than opaque.

If the embedding model cannot load, the system logs a warning and continues on
the keyword path — a grader running the project cold never hits a hard failure.

### Evaluation

`build_eval_set` derives 24 question/answer pairs **from the analyzer itself**,
so ground truth cannot drift from the data. Each answer gets two independent
scores:

- **QAEvalChain** — the LLM grade the brief asks for.
- **Numeric match** — a deterministic check that every figure in the ground
  truth appears in the answer at the stated precision. Two numbers agree only
  when equal after rounding both to the *lesser* precision of the pair, so
  `$553.29` vs `$553.3` passes while `$1,383,221` vs `$1,383,220` fails.

A divergence between the two columns is the interesting signal: it points at
answers the grader accepted on wording that the figures don't actually support.

---

## Analytical notes

Two properties of this dataset shape the results, and both are handled
explicitly rather than silently:

- **Partial periods.** The extract ends 2028-11-04, so its final month holds
  4 days. Left in, it plots as a <abbr title="roughly 85%">catastrophic</abbr>
  sales collapse and wins "worst month" outright. `drop_partial_periods()`
  excludes under-covered buckets from every cross-period comparison, and the
  trend chart states how many it dropped.
- **Unequal age bands.** The `55+` band spans 15 years where the others span 10,
  which is why it leads on *total* revenue. Compare `mean_sales` across bands,
  not totals.

The data is synthetic and its dates run into 2028; the prompts instruct the model
to describe it in the past tense and never present any period as a forecast.

## Chart design

Colour is assigned by the job it does, not by row order:

- Products and regions are **nominal, single-series** → every bar takes one
  colour. Giving each bar its own hue would double-encode bar length.
- Age bands and satisfaction bands are **ordered** → ordinal blue ramp.
- Gender is the only genuine 2-series split → categorical slots 1–2, with the
  only legend in the dashboard.
- Product × region magnitude → single-hue sequential heatmap.

Every chart pairs with a "Table view" expander, so no value is available by
colour alone.

## Project layout

```
app.py                      Streamlit UI (Chat | Dashboard | Evaluation | Data)
src/insightforge/
  config.py                 paths, model ids, credential detection
  data_loader.py            schema validation + derived columns
  analyzer.py               all pandas analysis; single source of numeric truth
  knowledge_base.py         stat documents → FAISS
  retriever.py              the custom hybrid retriever
  prompts.py                the three chained prompts + the eval rubric
  rag_chain.py              assistant, memory, pipeline
  visualizations.py         the four required chart families
  evaluation.py             QAEvalChain + deterministic numeric check
scripts/run_part1.py        writes reports/part1_analysis.md
scripts/run_eval.py         writes reports/evaluation.md
tests/                      23 tests pinning the analysis layer
```

## Stack

Claude (`claude-opus-5`) via `langchain-anthropic` · LangChain · FAISS with local
`sentence-transformers` embeddings · pandas · matplotlib · Streamlit.

The brief names only LangChain, pandas, QAEvalChain and Streamlit; the model and
vector store are free choices. `config.py` centralises both — set
`INSIGHTFORGE_MODEL` to retarget the LLM without touching application code.
