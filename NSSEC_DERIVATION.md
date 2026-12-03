# NS-SEC Derivation from Parent Occupation

## What was done

1. **SOC coding** -- Free-text parent job titles from WAS Round 7 were classified into 4-digit SOC 2020 codes using a RAG + LLM pipeline (Qwen2.5-7B) running on the Winston HPC cluster.

2. **NS-SEC derivation** -- 7-class analytical NS-SEC was derived from SOC codes using the ONS reduced derivation table (Table 12, `tables912v6.xlsx`), incorporating employment status (`fthecstr7`/`mthecstr7`) from the survey:
   - Employee (1) --> `emp_r` column
   - Self-employed (2) --> `seno_r` column (no employees assumed)
   - Unpaid family worker (3) --> `emp_r` column
   - Not working / missing --> `ssec` column (simplified, SOC-only)

3. **Parent NS-SEC** -- Derived using the dominance approach: the higher class (lower NS-SEC number) of father and mother. Where only one parent is available, that parent is used.

4. **5-class mapping** -- 7-class mapped to 5-class (1,2-->1; 3-->2; 4,5-->3; 6-->4; 7-->5) for comparison with respondent's own `nssec5r7`.

## Data

The source data (`r7_parent_vars.csv`) contains 38,930 individuals from the WAS panel. The parent status questions are asked once per respondent (on first entry to the survey, if aged 25+), covering family situation, parental education, employment status, and occupation when the respondent was a teenager (~age 14). As a longitudinal design, respondents who answered these questions in a previous wave are not asked again.

## Missing data breakdown

The questionnaire routes on age (25+), new person status, household composition at age 14, and parent's economic activity. The tables below show the full breakdown of missing job titles. The "asked before" category uses the cohort flag as a proxy for new person status (respondents entering in waves 1-6 with empty job titles are assumed to have been asked in an earlier wave).

### Father's job title

| Code | Category | n | % |
|---|---|---|---|
| 0 | Non-missing | 13,554 | 34.8 |
| 1 | Empty rows | 146 | 0.4 |
| 2 | Don't know (in text) | 10,122 | 26.0 |
| 3 | NA: respondent younger than 25 | 9,334 | 24.0 |
| 4 | NA: asked before (waves 1-6) | 3,774 | 9.7 |
| 5 | NA: lone mother/foster/collective/other/refusal | 1,089 | 2.8 |
| 6 | Unemployed | 225 | 0.6 |
| 7 | Retired | 123 | 0.3 |
| 8 | Looking after home or family | 55 | 0.1 |
| 9 | Long-term sick or disabled | 223 | 0.6 |
| 10 | Other/don't know (employment status) | 285 | 0.7 |
| | **Total** | **38,930** | **100** |

### Mother's job title

| Code | Category | n | % |
|---|---|---|---|
| 0 | Non-missing | 4,835 | 12.4 |
| 1 | Empty rows | 146 | 0.4 |
| 2 | Don't know (in text) | 11,035 | 28.4 |
| 3 | NA: respondent younger than 25 | 9,334 | 24.0 |
| 4 | NA: asked before (waves 1-6) | 2,128 | 5.5 |
| 5 | NA: lone father/foster/collective/other/refusal | 420 | 1.1 |
| 6 | Unemployed | 252 | 0.6 |
| 7 | Retired | 41 | 0.1 |
| 8 | Looking after home or family | 10,144 | 26.1 |
| 9 | Long-term sick or disabled | 211 | 0.5 |
| 10 | Other/don't know (employment status) | 384 | 1.0 |
| | **Total** | **38,930** | **100** |

Key observations:
- Among those actually asked, the DK rate is 42.5% for fathers (10,122 / 23,822) and 68.9% for mothers (11,035 / 16,016).
- The large mother missing rate is partly driven by 10,144 (26%) whose mothers were looking after home/family and so were never asked the job question.
- **3,774 father and 2,128 mother "asked before" cases may be recoverable** from earlier wave data (waves 1-6).

## Coverage (current)

| | Usable job title | SOC classified | NS-SEC derived |
|---|---|---|---|
| Father | 13,554 | 13,549 | 13,462 |
| Mother | 4,835 | 4,833 | 4,628 |
| **Parent (dominance)** | | | **14,233** |

14,233 individuals (36.6%) have a derived parent NS-SEC. Of these, 13,679 also have a valid respondent NS-SEC (`nssec5r7`), enabling a mobility analysis. 148 mother and 87 father cases returned no valid SOC code from the classifier.

## Parent NS-SEC dominance source

| Source | n |
|---|---|
| Father only | 9,605 |
| Father dominant | 2,790 |
| Mother dominant | 1,067 |
| Mother only | 771 |

## NS-SEC distributions (7-class)

| NS-SEC | Father | Mother | Parent |
|---|---|---|---|
| 1 - Higher managerial | 2,070 | 148 | 2,171 |
| 2 - Lower managerial/professional | 3,096 | 1,281 | 3,743 |
| 3 - Intermediate | 1,534 | 773 | 1,754 |
| 4 - Small employers/own account | 1,621 | 302 | 1,541 |
| 5 - Lower supervisory/technical | 1,569 | 283 | 1,566 |
| 6 - Semi-routine | 1,442 | 738 | 1,522 |
| 7 - Routine | 2,130 | 1,103 | 1,936 |

## Mobility table (5-class, n=13,679, row %)

|  | R: 1 | R: 2 | R: 3 | R: 4 | R: 5 |
|---|---|---|---|---|---|
| **P: 1 - Managerial/professional** | 55.7 | 13.7 | 9.5 | 5.1 | 15.9 |
| **P: 2 - Intermediate** | 48.3 | 15.3 | 9.4 | 5.9 | 21.0 |
| **P: 3 - Small employers/supervisory** | 36.6 | 14.5 | 14.3 | 7.0 | 27.5 |
| **P: 4 - Semi-routine** | 33.0 | 15.1 | 11.0 | 7.7 | 33.1 |
| **P: 5 - Routine** | 31.8 | 14.6 | 9.8 | 8.3 | 35.5 |

P = parent origin (dominance), R = respondent destination (`nssec5r7`). Rows sum to 100%.

## Mobility summary

| Direction | n | % |
|---|---|---|
| Upward (respondent in higher class than parent) | 4,396 | 32.1 |
| Immobile (same class) | 4,635 | 33.9 |
| Downward (respondent in lower class than parent) | 4,648 | 34.0 |

## Next steps

- **Recover "asked before" cases**: 3,774 father and 2,128 mother job titles may exist in earlier wave data (waves 1-6). Obtaining these could increase the mobility analysis sample.

## Output file

`soc_nssec_combined.csv` -- 38,930 rows, key columns:

- `pidno` -- individual ID
- `nssec5r7` -- respondent's own 5-class NS-SEC
- `father_nssec`, `father_nssec5` -- father's derived NS-SEC
- `mother_nssec`, `mother_nssec5` -- mother's derived NS-SEC
- `parent_nssec`, `parent_nssec5` -- parent dominance NS-SEC
- `parent_nssec_source` -- which parent determined the dominance value

## Scripts

- `derive_nssec.py` -- full pipeline (merge, derive, output)
- `soc_classifier_local.py` / `batch_classify.py` -- SOC classification on Winston
