# InsightForge - model evaluation

Grader: `QAEvalChain` on `claude-opus-5`. Ground truth is computed with pandas by `build_eval_set`, so it cannot drift from the data.

## Summary

- Questions graded: **24**
- QAEvalChain accuracy: **100.0%** (24/24)
- Deterministic numeric match: **100.0%** (24/24)

The numeric check is independent of the grader model: it asserts every figure in the ground truth appears in the answer at the stated precision. A gap between the two columns points at wording the grader accepted but the figures do not support (or vice versa).

## Per-question results

| # | Question | Grade | Numeric | Expected |
|---|---|---|---|---|
| 1 | What were total sales across the whole dataset? | PASS | yes | Total sales were $1,383,220.00. |
| 2 | What is the median sale value? | PASS | yes | The median sale value is $552.50. |
| 3 | What is the standard deviation of sales? | PASS | yes | The standard deviation of sales is $260.10. |
| 4 | What is the mean sale value? | PASS | yes | The mean sale value is $553.29. |
| 5 | How many sales records are in the dataset? | PASS | yes | There are 2500 records. |
| 6 | What date range does the data cover? | PASS | yes | The data covers 2022-01-01 to 2028-11-04. |
| 7 | Which product sold the most overall? | PASS | yes | Widget A sold the most, with $375,235.00 in total sales. |
| 8 | Which product sold the least overall? | PASS | yes | Widget D sold the least, with $326,854.00 in total sales. |
| 9 | Which region generated the most revenue? | PASS | yes | The West region generated the most, with $361,383.00. |
| 10 | Which region generated the least revenue? | PASS | yes | The East region generated the least, with $320,296.00. |
| 11 | What were total sales in 2023? | PASS | yes | Total sales in 2023 were $202,259.00. |
| 12 | How many orders were there in 2023? | PASS | yes | There were 365 orders in 2023. |
| 13 | What were total sales in 2023-Q1? | PASS | yes | Total sales in 2023-Q1 were $46,086.00. |
| 14 | What were total sales for Widget A? | PASS | yes | Widget A had total sales of $375,235.00. |
| 15 | What is the average sale value for Widget A? | PASS | yes | The mean sale value for Widget A is $572.00. |
| 16 | What were total sales in the West region? | PASS | yes | The West region had total sales of $361,383.00. |
| 17 | How did Widget A perform in the West region? | PASS | yes | Widget A in the West region had total sales of $95,375.00 across 157 orders. |
| 18 | What is the average customer age? | PASS | yes | The mean customer age is 43.3. |
| 19 | What is the average customer satisfaction score? | PASS | yes | Mean customer satisfaction is 3.03 out of 5. |
| 20 | Which customer segment generates the most revenue? | PASS | yes | The 55+ Female segment generates the most revenue. |
| 21 | How much revenue came from female customers? | PASS | yes | Female customers accounted for $702,051.00. |
| 22 | Which age group spends the most in total? | PASS | yes | The 55+ age group spends the most, at $392,488.00. |
| 23 | Which product has the highest average customer satisfaction? | PASS | yes | Widget D has the highest mean satisfaction at 3.07. |
| 24 | What was the single largest individual sale? | PASS | yes | The largest individual sale was $999.00. |

## Harness validation (negative control)

A perfect score only means something if the harness can fail. These are deliberately wrong answers fed to the same grader.

| Proves | Submitted answer | QAEvalChain | Numeric |
|---|---|---|---|
| a wrong figure is rejected | Total sales were $2,900,000.00. | INCORRECT | no |
| a right figure attached to the wrong entity is rejected | Widget D sold the most, with $375,235.00 in total sales. | INCORRECT | yes |
| a correct answer still passes | The median sale value is $552.50. | CORRECT | yes |

Row 2 is the reason both metrics exist: it quotes a correct figure against the wrong product, so the deterministic numeric check passes while QAEvalChain rejects it.
