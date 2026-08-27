"""Step 7 (part 2) - Data visualization.

Covers the four chart families the brief names: sales trends over time, product
performance comparisons, regional analysis, and customer demographics and
segmentation.

Colour policy (kept deliberately narrow):
  * Products and regions are NOMINAL and each chart shows ONE series, so every
    bar takes categorical slot 1. Giving each bar its own hue would double-encode
    bar length and waste the only free channel.
  * Age bands and satisfaction bands ARE ordered, so they use the ordinal blue
    ramp, starting no lighter than step 250 to hold contrast on a light surface.
  * Gender is the only true 2-series categorical split, so it uses slots 1-2 and
    is the only chart carrying a legend.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from .analyzer import SalesAnalyzer, drop_partial_periods

# --- design tokens (reference palette, light surface) -----------------------
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e4df"
SERIES_1 = "#2a78d6"   # blue
SERIES_2 = "#eb6834"   # orange

# ordinal blue ramp (steps 250-650); light end stays >= 2:1 on this surface
ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUE_CMAP = LinearSegmentedColormap.from_list("insightforge_blue", SEQUENTIAL)

FIGSIZE = (9.0, 4.6)


def _money_fmt(value, _pos=None) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.0f}K"
    return f"${value:.0f}"


def _new_axes(title: str, subtitle: str = "", figsize=FIGSIZE):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=13, fontweight="bold",
                 loc="left", pad=18 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY,
                fontsize=9.5, va="bottom")
    return fig, ax


def _style(ax, *, ygrid: bool = True, xgrid: bool = False) -> None:
    """Hairline solid grid, two spines removed, recessive ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y" if ygrid else "x", visible=ygrid or xgrid,
            color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5, length=0)


def _finish(fig):
    fig.tight_layout()
    return fig


# ------------------------------------------------- 1. sales trends over time
def plot_sales_trend(analyzer: SalesAnalyzer, freq: str = "month"):
    """Single-series line. No legend (the title names the series); only the
    extremes and the endpoint are direct-labelled."""
    if freq == "month":
        data, xcol, label = analyzer.sales_by_month(), "YearMonth", "Monthly"
    elif freq == "quarter":
        data, xcol, label = analyzer.sales_by_quarter(), "Quarter", "Quarterly"
    else:
        data, xcol, label = analyzer.sales_by_year(), "Year", "Annual"

    # A partly-covered first/last period plots as a cliff that is an artifact of
    # the extract window, not a business trend.
    full = drop_partial_periods(data)
    omitted = len(data) - len(full)
    data = full.sort_values(xcol).reset_index(drop=True)
    x = range(len(data))
    y = data["total_sales"].tolist()

    note = f"  ·  {omitted} partial {freq}(s) excluded" if omitted else ""
    fig, ax = _new_axes(
        f"{label} sales over time",
        f"Total sales per {freq}, {data[xcol].iloc[0]} to {data[xcol].iloc[-1]}{note}",
    )
    ax.plot(x, y, color=SERIES_1, linewidth=2.0, solid_capstyle="round")

    hi, lo = int(data["total_sales"].idxmax()), int(data["total_sales"].idxmin())
    for idx, va in ((hi, "bottom"), (lo, "top")):
        ax.plot(idx, y[idx], "o", markersize=8, color=SERIES_1,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{data[xcol].iloc[idx]}\n{_money_fmt(y[idx])}",
                    (idx, y[idx]), textcoords="offset points",
                    xytext=(0, 10 if va == "bottom" else -10),
                    ha="center", va=va, fontsize=9, color=TEXT_SECONDARY)

    step = max(len(data) // 10, 1)
    ax.set_xticks(list(x)[::step])
    ax.set_xticklabels(data[xcol].astype(str).tolist()[::step], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(FuncFormatter(_money_fmt))
    ax.set_ylim(bottom=0)
    _style(ax)
    return _finish(fig)


# ------------------------------------------ 2. product performance comparison
def plot_product_performance(analyzer: SalesAnalyzer, metric: str = "total_sales"):
    """Nominal categories, one series -> one colour for every bar."""
    data = analyzer.product_performance().sort_values(metric, ascending=True)
    titles = {
        "total_sales": ("Product performance", "Total sales by product"),
        "mean_sales": ("Average sale by product", "Mean transaction value"),
        "mean_satisfaction": ("Satisfaction by product", "Mean rating out of 5"),
    }
    title, subtitle = titles.get(metric, ("Product performance", metric))
    fig, ax = _new_axes(title, subtitle)

    bars = ax.barh(data["Product"], data[metric], height=0.62, color=SERIES_1)
    is_money = metric.endswith("sales")
    for bar, value in zip(bars, data[metric]):
        ax.annotate(_money_fmt(value) if is_money else f"{value:.2f}",
                    (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=TEXT_SECONDARY)
    if is_money:
        ax.xaxis.set_major_formatter(FuncFormatter(_money_fmt))
    ax.set_xlim(right=float(data[metric].max()) * 1.16)
    _style(ax, ygrid=False, xgrid=True)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-")
    return _finish(fig)


# --------------------------------------------------- 3. regional analysis
def plot_regional_performance(analyzer: SalesAnalyzer):
    data = analyzer.regional_performance().sort_values("total_sales", ascending=False)
    fig, ax = _new_axes("Regional analysis", "Total sales by region")
    bars = ax.bar(data["Region"], data["total_sales"], width=0.62, color=SERIES_1)
    for bar, value in zip(bars, data["total_sales"]):
        ax.annotate(_money_fmt(value),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9.5, color=TEXT_SECONDARY)
    ax.yaxis.set_major_formatter(FuncFormatter(_money_fmt))
    ax.set_ylim(top=float(data["total_sales"].max()) * 1.14)
    _style(ax)
    return _finish(fig)


def plot_product_region_heatmap(analyzer: SalesAnalyzer):
    """Sequential magnitude -> one hue, light to dark, with a scale legend."""
    matrix = analyzer.product_region_matrix()
    fig, ax = plt.subplots(figsize=(7.4, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(matrix.values, cmap=BLUE_CMAP, aspect="auto")

    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title("Product performance by region", color=TEXT_PRIMARY, fontsize=13,
                 fontweight="bold", loc="left", pad=10)
    vmax = matrix.values.max()
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.values[i, j]
            ax.text(j, i, _money_fmt(value), ha="center", va="center", fontsize=9,
                    color="#ffffff" if value > vmax * 0.62 else TEXT_PRIMARY)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5, length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    cbar.outline.set_visible(False)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(_money_fmt))
    return _finish(fig)


# ------------------------------ 4. customer demographics and segmentation
def plot_age_demographics(analyzer: SalesAnalyzer):
    """Age bands are ORDERED, so this uses the ordinal ramp, not categorical hues."""
    data = analyzer.demographics_by_age()
    fig, ax = _new_axes("Customer demographics by age",
                        "Total sales per age band (ordered)")
    colors = [ORDINAL[i % len(ORDINAL)] for i in range(len(data))]
    bars = ax.bar(data["AgeGroup"], data["total_sales"], width=0.62, color=colors)
    for bar, value in zip(bars, data["total_sales"]):
        ax.annotate(_money_fmt(value),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9.5, color=TEXT_SECONDARY)
    ax.yaxis.set_major_formatter(FuncFormatter(_money_fmt))
    ax.set_ylim(top=float(data["total_sales"].max()) * 1.14)
    _style(ax)
    return _finish(fig)


def plot_segment_performance(analyzer: SalesAnalyzer):
    """The one genuine 2-series categorical split -> slots 1-2, legend present."""
    data = analyzer.segment_performance()
    pivot = data.pivot(index="AgeGroup", columns="Customer_Gender",
                       values="total_sales").fillna(0.0).sort_index()
    genders = list(pivot.columns)
    fig, ax = _new_axes("Customer segmentation",
                        "Total sales by age band and gender")

    n = len(genders)
    width = 0.72 / n
    xs = range(len(pivot.index))
    palette = [SERIES_1, SERIES_2]
    for i, gender in enumerate(genders):
        offset = (i - (n - 1) / 2) * width
        ax.bar([x + offset for x in xs], pivot[gender], width=width * 0.92,
               label=gender, color=palette[i % len(palette)])
    ax.set_xticks(list(xs), pivot.index.tolist())
    ax.yaxis.set_major_formatter(FuncFormatter(_money_fmt))
    legend = ax.legend(frameon=False, loc="upper left", fontsize=9.5,
                       ncol=n, bbox_to_anchor=(0, 1.0))
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)
    ax.set_ylim(top=float(pivot.values.max()) * 1.2)
    _style(ax)
    return _finish(fig)


def plot_satisfaction(analyzer: SalesAnalyzer):
    """Satisfaction bands are ORDERED -> ordinal ramp."""
    data = analyzer.satisfaction_by_band()
    order = ["Low (<2.5)", "Medium (2.5-3.5)", "High (>3.5)"]
    data = (data.set_index("SatisfactionBand")
                .reindex([b for b in order if b in set(data["SatisfactionBand"])])
                .reset_index())
    fig, ax = _new_axes("Customer satisfaction distribution",
                        "Orders per satisfaction band")
    colors = [ORDINAL[0], ORDINAL[2], ORDINAL[4]][: len(data)]
    bars = ax.bar(data["SatisfactionBand"], data["orders"], width=0.62, color=colors)
    for bar, value in zip(bars, data["orders"]):
        ax.annotate(f"{int(value):,}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_ylim(top=float(data["orders"].max()) * 1.14)
    _style(ax)
    return _finish(fig)


ALL_CHARTS = {
    "Sales trend over time": lambda a: plot_sales_trend(a, "month"),
    "Product performance": plot_product_performance,
    "Regional analysis": plot_regional_performance,
    "Product x region": plot_product_region_heatmap,
    "Age demographics": plot_age_demographics,
    "Customer segmentation": plot_segment_performance,
    "Satisfaction distribution": plot_satisfaction,
}


def save_all(analyzer: SalesAnalyzer, out_dir) -> list:
    """Render every chart to PNG; returns the written paths."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in ALL_CHARTS.items():
        fig = fn(analyzer)
        path = out_dir / (name.lower().replace(" ", "_").replace("x_", "by_") + ".png")
        fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written
