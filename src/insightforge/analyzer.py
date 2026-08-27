"""Step 3 (part 1) - Advanced data summary.

SalesAnalyzer is the single source of numerical truth in InsightForge. Every
statistic shown in the UI, written into the knowledge base, or graded by
QAEvalChain comes from here, so the LLM never has to compute anything itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import money

AGG = {
    "total_sales": ("Sales", "sum"),
    "orders": ("Sales", "count"),
    "mean_sales": ("Sales", "mean"),
    "median_sales": ("Sales", "median"),
    "std_sales": ("Sales", "std"),
    "min_sales": ("Sales", "min"),
    "max_sales": ("Sales", "max"),
    "mean_satisfaction": ("Customer_Satisfaction", "mean"),
    "mean_age": ("Customer_Age", "mean"),
}


def drop_partial_periods(data, count_col: str = "orders", threshold: float = 0.7):
    """Drop time buckets that are only partly covered by the data.

    The first and last calendar period in a series almost always holds fewer
    days than the rest. Left in, they read as a crash or a spike in both
    rankings and trend lines, so any comparison across periods must exclude
    them. Returns the frame unchanged if that would empty it.
    """
    if data.empty or count_col not in data:
        return data
    full = data[data[count_col] >= data[count_col].max() * threshold]
    return full if not full.empty else data


@dataclass
class SalesAnalyzer:
    """Deterministic pandas analysis over the prepared sales frame."""

    df: pd.DataFrame

    # ---------------------------------------------------------------- helpers
    def _grouped(self, by: str | list[str]) -> pd.DataFrame:
        out = self.df.groupby(by, observed=True).agg(**AGG).reset_index()
        out["std_sales"] = out["std_sales"].fillna(0.0)
        return out

    # --------------------------------------------------------------- overview
    def overall_summary(self) -> dict:
        s = self.df["Sales"]
        return {
            "records": int(len(self.df)),
            "date_min": self.df["Date"].min().date().isoformat(),
            "date_max": self.df["Date"].max().date().isoformat(),
            "total_sales": float(s.sum()),
            "mean_sales": float(s.mean()),
            "median_sales": float(s.median()),
            "std_sales": float(s.std()),
            "min_sales": float(s.min()),
            "max_sales": float(s.max()),
            "mean_age": float(self.df["Customer_Age"].mean()),
            "median_age": float(self.df["Customer_Age"].median()),
            "mean_satisfaction": float(self.df["Customer_Satisfaction"].mean()),
            "median_satisfaction": float(self.df["Customer_Satisfaction"].median()),
            "std_satisfaction": float(self.df["Customer_Satisfaction"].std()),
            "n_products": int(self.df["Product"].nunique()),
            "n_regions": int(self.df["Region"].nunique()),
        }

    # ----------------------------------------------- 1. sales by time period
    def sales_by_year(self) -> pd.DataFrame:
        return self._grouped("Year")

    def sales_by_quarter(self) -> pd.DataFrame:
        return self._grouped("Quarter")

    def sales_by_month(self) -> pd.DataFrame:
        return self._grouped("YearMonth")

    def sales_by_day_of_week(self) -> pd.DataFrame:
        order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
        out = self._grouped("DayOfWeek")
        out["DayOfWeek"] = pd.Categorical(out["DayOfWeek"], categories=order, ordered=True)
        return out.sort_values("DayOfWeek").reset_index(drop=True)

    def monthly_growth(self) -> pd.DataFrame:
        out = self.sales_by_month().sort_values("YearMonth").reset_index(drop=True)
        out["pct_change"] = out["total_sales"].pct_change() * 100
        return out

    def yearly_growth(self) -> pd.DataFrame:
        out = self.sales_by_year().sort_values("Year").reset_index(drop=True)
        out["pct_change"] = out["total_sales"].pct_change() * 100
        return out

    # -------------------------------------------- 2. product & region analysis
    def product_performance(self) -> pd.DataFrame:
        return self._grouped("Product").sort_values("total_sales", ascending=False)

    def regional_performance(self) -> pd.DataFrame:
        return self._grouped("Region").sort_values("total_sales", ascending=False)

    def product_region_matrix(self) -> pd.DataFrame:
        return self.df.pivot_table(
            index="Product", columns="Region", values="Sales", aggfunc="sum"
        ).fillna(0.0)

    def product_by_region(self) -> pd.DataFrame:
        return self._grouped(["Product", "Region"])

    # ------------------------------------ 3. customer segmentation/demographics
    def demographics_by_age(self) -> pd.DataFrame:
        return self._grouped("AgeGroup").sort_values("AgeGroup")

    def demographics_by_gender(self) -> pd.DataFrame:
        return self._grouped("Customer_Gender")

    def segment_performance(self) -> pd.DataFrame:
        return self._grouped(["AgeGroup", "Customer_Gender"]).sort_values(
            "total_sales", ascending=False
        )

    def satisfaction_by_band(self) -> pd.DataFrame:
        return self._grouped("SatisfactionBand")

    def satisfaction_by_product(self) -> pd.DataFrame:
        return self._grouped("Product").sort_values("mean_satisfaction", ascending=False)

    # ------------------------------------------------------------- rankings
    def rankings(self) -> dict:
        prod = self.product_performance()
        reg = self.regional_performance()
        seg = self.segment_performance()
        months = drop_partial_periods(self.sales_by_month()).sort_values(
            "total_sales", ascending=False
        )
        return {
            "best_product": prod.iloc[0]["Product"],
            "worst_product": prod.iloc[-1]["Product"],
            "best_region": reg.iloc[0]["Region"],
            "worst_region": reg.iloc[-1]["Region"],
            "best_segment": f"{seg.iloc[0]['AgeGroup']} {seg.iloc[0]['Customer_Gender']}",
            "best_month": months.iloc[0]["YearMonth"],
            "worst_month": months.iloc[-1]["YearMonth"],
        }

    # ---------------------------------------------------- knowledge documents
    def to_documents(self) -> list[dict]:
        """Render every analysis slice as a narrative 'stat document'.

        These strings are what the retriever returns and the LLM reads, which is
        why each one repeats its own labels - a chunk must be self-describing
        when it arrives out of context.
        """
        docs: list[dict] = []

        def add(text: str, **meta) -> None:
            docs.append({"text": " ".join(text.split()), "metadata": meta})

        o = self.overall_summary()
        add(
            f"""Overall business overview. The dataset covers {o['records']} daily sales
            records from {o['date_min']} to {o['date_max']} across {o['n_products']}
            products and {o['n_regions']} regions. Total sales are {money(o['total_sales'])}.
            Mean sale is {money(o['mean_sales'])}, median sale {money(o['median_sales'])},
            standard deviation {money(o['std_sales'])}, minimum {money(o['min_sales'])},
            maximum {money(o['max_sales'])}. Mean customer age is {o['mean_age']:.1f}
            (median {o['median_age']:.0f}). Mean customer satisfaction is
            {o['mean_satisfaction']:.2f} out of 5 (median {o['median_satisfaction']:.2f},
            standard deviation {o['std_satisfaction']:.2f}).""",
            scope="overview", topic="overview",
        )

        r = self.rankings()
        add(
            f"""Headline rankings. Best-selling product by total sales: {r['best_product']}.
            Lowest-selling product: {r['worst_product']}. Highest-revenue region:
            {r['best_region']}. Lowest-revenue region: {r['worst_region']}.
            Highest-revenue customer segment: {r['best_segment']}. Strongest month:
            {r['best_month']}. Weakest month: {r['worst_month']}.""",
            scope="overview", topic="rankings",
        )

        for _, row in self.yearly_growth().iterrows():
            growth = (
                "no prior year for comparison" if pd.isna(row["pct_change"])
                else f"a {row['pct_change']:+.1f}% change versus the previous year"
            )
            add(
                f"""Yearly sales for {int(row['Year'])}. Total sales
                {money(row['total_sales'])} across {int(row['orders'])} orders, with
                {growth}. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}, standard deviation {money(row['std_sales'])}.
                Mean satisfaction {row['mean_satisfaction']:.2f}.""",
                scope="time", topic="year", key=str(int(row["Year"])),
            )

        for _, row in self.sales_by_quarter().iterrows():
            add(
                f"""Quarterly sales for {row['Quarter']}. Total sales
                {money(row['total_sales'])} across {int(row['orders'])} orders. Mean sale
                {money(row['mean_sales'])}, median {money(row['median_sales'])}, standard
                deviation {money(row['std_sales'])}. Mean satisfaction
                {row['mean_satisfaction']:.2f}.""",
                scope="time", topic="quarter", key=row["Quarter"],
            )

        for _, row in self.monthly_growth().iterrows():
            growth = (
                "no prior month for comparison" if pd.isna(row["pct_change"])
                else f"a {row['pct_change']:+.1f}% change versus the previous month"
            )
            add(
                f"""Monthly sales for {row['YearMonth']}. Total sales
                {money(row['total_sales'])} across {int(row['orders'])} orders, with
                {growth}. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}.""",
                scope="time", topic="month", key=row["YearMonth"],
            )

        for _, row in self.sales_by_day_of_week().iterrows():
            add(
                f"""Day-of-week pattern for {row['DayOfWeek']}. Total sales
                {money(row['total_sales'])} across {int(row['orders'])} orders, mean sale
                {money(row['mean_sales'])}, median {money(row['median_sales'])}.""",
                scope="time", topic="day_of_week", key=str(row["DayOfWeek"]),
            )

        total = o["total_sales"]
        for _, row in self.product_performance().iterrows():
            share = row["total_sales"] / total * 100
            add(
                f"""Product performance for {row['Product']}. Total sales
                {money(row['total_sales'])} ({share:.1f}% of all revenue) across
                {int(row['orders'])} orders. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}, standard deviation {money(row['std_sales'])},
                range {money(row['min_sales'])} to {money(row['max_sales'])}. Mean customer
                satisfaction {row['mean_satisfaction']:.2f} and mean customer age
                {row['mean_age']:.1f}.""",
                scope="product", topic="product", key=row["Product"],
            )

        for _, row in self.regional_performance().iterrows():
            share = row["total_sales"] / total * 100
            add(
                f"""Regional performance for the {row['Region']} region. Total sales
                {money(row['total_sales'])} ({share:.1f}% of all revenue) across
                {int(row['orders'])} orders. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}, standard deviation {money(row['std_sales'])}.
                Mean customer satisfaction {row['mean_satisfaction']:.2f} and mean customer
                age {row['mean_age']:.1f}.""",
                scope="region", topic="region", key=row["Region"],
            )

        for _, row in self.product_by_region().iterrows():
            add(
                f"""Product-by-region detail: {row['Product']} in the {row['Region']}
                region. Total sales {money(row['total_sales'])} across
                {int(row['orders'])} orders, mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}, mean satisfaction
                {row['mean_satisfaction']:.2f}.""",
                scope="product_region", topic="product_region",
                key=f"{row['Product']}|{row['Region']}",
            )

        for _, row in self.demographics_by_age().iterrows():
            share = row["total_sales"] / total * 100
            add(
                f"""Customer demographics for the {row['AgeGroup']} age group. Total sales
                {money(row['total_sales'])} ({share:.1f}% of revenue) across
                {int(row['orders'])} orders. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}. Mean satisfaction
                {row['mean_satisfaction']:.2f}, mean age {row['mean_age']:.1f}.""",
                scope="demographics", topic="age_group", key=row["AgeGroup"],
            )

        for _, row in self.demographics_by_gender().iterrows():
            share = row["total_sales"] / total * 100
            add(
                f"""Customer demographics for {row['Customer_Gender']} customers. Total
                sales {money(row['total_sales'])} ({share:.1f}% of revenue) across
                {int(row['orders'])} orders. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}. Mean satisfaction
                {row['mean_satisfaction']:.2f}, mean age {row['mean_age']:.1f}.""",
                scope="demographics", topic="gender", key=row["Customer_Gender"],
            )

        for _, row in self.segment_performance().iterrows():
            seg = f"{row['AgeGroup']} {row['Customer_Gender']}"
            add(
                f"""Customer segment {seg}. Total sales {money(row['total_sales'])} across
                {int(row['orders'])} orders. Mean sale {money(row['mean_sales'])}, median
                {money(row['median_sales'])}, standard deviation {money(row['std_sales'])}.
                Mean satisfaction {row['mean_satisfaction']:.2f}.""",
                scope="demographics", topic="segment", key=seg,
            )

        for _, row in self.satisfaction_by_band().iterrows():
            add(
                f"""Satisfaction band {row['SatisfactionBand']}. Total sales
                {money(row['total_sales'])} across {int(row['orders'])} orders, mean sale
                {money(row['mean_sales'])}, mean customer age {row['mean_age']:.1f}.""",
                scope="satisfaction", topic="satisfaction_band",
                key=str(row["SatisfactionBand"]),
            )

        return docs
