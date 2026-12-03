# SOC Flask Project - Claude Code Context

## Project Overview
Standard Occupational Classification (SOC 2020) Code Assignment System using RAG + LLMs to classify job titles into standardized 4-digit SOC codes.

## Current Status (11 Feb 2026)
- **Job 20024 running on Winston** - Mother's occupation classification (~4,833 rows)
- Output will be: `soc_results_Qwen_mothers_v2.csv`
- Check status: `./winston.sh` or ask Claude to check

## Next Steps
1. Download mother's results when Job 20024 completes
2. Merge father and mother SOC into single file by pidno
3. Add employment status variable (needed for NS-SEC)
4. Derive NS-SEC from SOC + employment status using ONS lookup (`tables912v6.xlsx`)

## Winston HPC Cluster
- **Host:** 158.143.30.9
- **User:** sturgis
- **Auth:** SSH key via 1Password agent (alias `winston` in ~/.ssh/config); no password
- **Project Path:** `/data/spack/users/sturgis/winston_transfer/`
- **Connect:** `./winston.sh` or `/winston` skill

## Result Files

| File | LLM | Description |
|------|-----|-------------|
| `soc_results_GPT_20251111_221719.csv` | ChatGPT | Father + Mother (38,930 rows, inc. missing) |
| `soc_results_Qwen_20251119_172203.csv` | Qwen2.5-7B | Father's occupation with pidno (13,768 rows) |
| `soc_results_Qwen_mothers_v2.csv` | Qwen2.5-7B | Mother's occupation (PENDING - Job 20024) |
| `soc_results_Qwen_mothers.csv` | Qwen2.5-7B | **DISCARD** - wrong IDs |

## Key Scripts
- `winston.sh` - Connect to Winston cluster
- `batch_classify.py` - Batch classification on Winston
- `compare_soc_results.py` - Compare Qwen vs ChatGPT results
- `add_nssec_codes.py` - Add NS-SEC codes to SOC results

## Data Columns
- `id` / `pidno` - Respondent ID
- `fthjobtr7` - Father's job title
- `mthjobtr7` - Mother's job title
- `soc_code` - 4-digit SOC code
- `soc_desc` - SOC description
- `soc_conf` - Confidence score (0-100)

## NS-SEC Derivation
- Lookup table: `tables912v6.xlsx` (ONS Table 12)
- Requires: SOC code + employment status
- Output: 7-class analytical NS-SEC
