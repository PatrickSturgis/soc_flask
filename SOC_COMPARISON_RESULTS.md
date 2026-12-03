# WAS SOC Classification Comparison using SOCbot: GPT vs Qwen

## Overview

This analysis compares SOC 2020 classifications for fathers from WAS 2018-20 from two language models: ChatGPT (via OpenAI API) and Qwen2.5-7B-Instruct (run locally on Winston cluster). Both models classified father's job titles from survey data using a RAG approach with ChromaDB vector retrieval.
WAS also has a question on mother's occupation but here we only look at fathers.

## Data

The comparison dataset contains 13,549 respondents with valid job title classifications from both models. The original ChatGPT dataset had 38,930 rows, but 25,379 were filtered out as "Don't know" responses for this comparison. It is not clear from the file structure alone what these 'missing cases' actually represent. It seems unlikely to be respondents who said 'don't know' the father occupation question.
The Qwen classification script also filtered out "Don't know" responses before processing, resulting in 13,549 classifications.

Respondents were matched on survey ID (pidno). 

## SOC Agreement

Agreement between the two models was measured at two levels:

- 4-digit SOC codes (unit groups): 33.5% agreement (4,540/13,549)
- 3-digit SOC codes (minor groups): 49.1% agreement (6,653/13,549)

Both models successfully classified nearly all cases (99.3% for Qwen, 95.8% for GPT could be mapped to NS-SEC). As part of the classification task, each model was required to assign a confidence score (0-100) to its SOC code assignment, reflecting the model's certainty about the classification. These confidence scores varied considerably across cases. Agreement rates improved substantially with higher confidence levels. For cases where Qwen reported 95-100% confidence (18% of cases), agreement with GPT reached 78.5%. In contrast, cases with confidence below 70% (10% of cases) showed only 6.4% agreement. The majority of classifications (71%) fell in the 70-85% confidence range with 26.4% agreement, suggesting both models produce classifications across the full range but are less reliable for ambiguous job titles.

## NS-SEC Classification

SOC codes were mapped to the 7-class analytical NS-SEC scheme using the ONS lookup table (Table 12 from tables912v6.xlsx). NS-SEC agreement was 50.3% (6,820/13,549), substantially higher than the 4-digit SOC agreement.

### NS-SEC Distributions

```
NS-SEC | Label                           |   GPT n |   GPT % | Qwen n  |  Qwen %
-------|----------------------------------|---------|---------|---------|--------
   1   | Higher managerial/professional   |   2,611 |  19.27% |   2,718 |  20.06%
   2   | Lower managerial/professional    |   1,917 |  14.15% |   2,769 |  20.44%
   3   | Intermediate                     |   1,067 |   7.88% |   1,587 |  11.71%
   4   | Small employers/own account      |   2,282 |  16.84% |     863 |   6.37%
   5   | Lower supervisory/technical      |   1,792 |  13.23% |   1,699 |  12.54%
   6   | Semi-routine                     |   1,309 |   9.66% |   1,610 |  11.88%
   7   | Routine                          |   1,999 |  14.75% |   2,214 |  16.34%
-------|----------------------------------|---------|---------|---------|--------
   -   | Missing                          |     572 |   4.22% |      89 |   0.66%
-------|----------------------------------|---------|---------|---------|--------
 TOTAL |                                  |  13,549 | 100.00% |  13,549 | 100.00%
```

The most substantial difference is in NS-SEC 4 (Small employers/own account), where GPT assigns 16.84% compared to Qwen's 6.37%, a difference of 10.47 percentage points. Conversely, Qwen assigns more cases to NS-SEC 2 (Lower managerial/professional) at 20.44% versus GPT's 14.15%, a difference of 6.29 percentage points.

### NS-SEC Crosstab: Where Classifications Differ

The crosstab below shows where GPT classifications (rows) map to Qwen classifications (columns), with row percentages showing the distribution:

```
Row percentages - GPT (rows) → Qwen (columns):

nssec_Qwen    1      2      3      4      5      6      7
nssec_GPT
1           62.2%  30.4%   4.0%   0.4%   1.4%   0.7%   0.3%
2           17.4%  60.6%   9.1%   2.2%   3.1%   5.1%   1.9%
3           12.7%  12.7%  62.7%   1.2%   3.5%   2.4%   3.7%
4           11.7%   7.8%   1.4%  30.7%  17.4%   9.6%  20.6%
5            3.7%   8.6%  22.8%   0.4%  50.1%   5.5%   8.6%
6            2.3%   7.4%   6.1%   3.7%   7.3%  50.1%  22.1%
7            6.9%   5.8%   2.6%   0.9%   6.0%  21.6%  55.7%
```

Key observations:
- Classes 1, 2, 3 show strong diagonal agreement (62%, 61%, 63%)
- Class 4 (Small employers) shows only 31% agreement - GPT's NS-SEC 4 cases scatter to Qwen's classes 5 (17%) and 7 (21%)
- Class 5 shows 50% agreement, with 23% going to Qwen's class 3
- Classes 6 and 7 show moderate agreement (50%, 56%) with cross-classification between them

An important pattern is that misclassifications tend to concentrate in adjacent classes. For example, when GPT classifies as NS-SEC 1, the majority of Qwen disagreements go to NS-SEC 2 (30%), the adjacent managerial/professional category. Similarly, NS-SEC 6 and 7 (semi-routine and routine) show substantial cross-classification with each other (22% each way), suggesting the models make similar but slightly different boundary judgments for manual occupations. This clustering of disagreements near the diagonal indicates that when the models disagree, they typically produce classifications that are 'close' rather than fundamentally different, reflecting similar interpretations of occupational skill and authority levels.

## Data Quality

Qwen achieved better SOC-to-NS-SEC mapping coverage (99.3%) compared to GPT (95.8%), with only 89 unmappable cases versus 572 for GPT. This suggests Qwen's SOC classifications more consistently map to valid codes in the lookup table.

## Interpretation

The 50% NS-SEC agreement indicates moderate concordance between models at the individual level. but the aggregate distributions are quite close and will likely be closer when we also have employment status.
The large discrepancy in NS-SEC 4 suggests the models differ systematically in how they interpret employment relationships from job titles alone. Without additional employment status information (employee vs self-employed), job titles like "builder", "accountant", or "consultant" are ambiguous. GPT appears more likely to infer self-employment, while Qwen tends toward employee classifications.

The higher agreement at broader classification levels (3-digit SOC: 49%, NS-SEC: 50%) compared to detailed SOC codes (4-digit: 34%) indicates that disagreements are often within occupational families rather than across fundamentally different occupation types.

We can also try different LLMs and tweaks to the prompt. But overall it looks positive for a grant application. We do need to establish what those missing data responses are adn what % of the eligible sample we have SOC and NS-SEC for.
