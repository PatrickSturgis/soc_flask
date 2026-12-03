# SOC Classification - Current Status
**Date:** 11 Feb 2026
**Status:** Mother's occupation classification running (Job 20024)

## Current Job
- **Job ID:** 20024
- **Input:** `mother_job_titles_input.csv` (with `id` column = pidno)
- **Output:** `soc_results_Qwen_mothers_v2.csv`
- **Rows:** 4,833 job titles
- **ETA:** ~30-60 minutes

### Monitor:
```bash
./winston.sh "squeue -u sturgis"
./winston.sh "tail -50 logs/soc_classify_20024.out"
```

### When complete, download:
```bash
./winston.sh  # check if job finished
# Then download:
scp -o BatchMode=yes -o ConnectTimeout=10 winston:/data/spack/users/sturgis/winston_transfer/soc_results_Qwen_mothers_v2.csv /Users/p.sturgis/Documents/Local_projects/soc_flask/
```

## Completed Classifications

| File | LLM | Rows | ID Column | Description |
|------|-----|------|-----------|-------------|
| `soc_results_GPT_20251111_221719.csv` | ChatGPT | 38,930 | id (pidno) | Father + Mother (inc. missing) |
| `soc_results_Qwen_20251118_151241.csv` | Qwen2.5-7B | 13,766 | numeric | Father's occupation |
| `soc_results_Qwen_20251119_172203.csv` | Qwen2.5-7B | 13,768 | pidno | Father's occupation |
| `soc_results_Qwen_mothers.csv` | Qwen2.5-7B | 5,003 | numeric | Mother's (WRONG IDs - discard) |
| `soc_results_Qwen_mothers_v2.csv` | Qwen2.5-7B | ~4,833 | id (pidno) | Mother's (PENDING - Job 20024) |

## Next Steps

1. **Download mother's results** when Job 20024 completes
2. **Merge father and mother SOC** into single file by pidno
3. **Add employment status variable** (needed for NS-SEC derivation)
4. **Derive NS-SEC** from SOC + employment status using ONS lookup table

## System Setup
- **Server:** Winston (158.143.30.9)
- **User:** sturgis (SSH key via 1Password agent, alias `winston`)
- **Location:** `/data/spack/users/sturgis/winston_transfer/`
- **Skill:** `/winston` command available (via Dropbox sync)

## Key Files
- `winston.sh` - Bash script for Winston connection
- `compare_soc_results.py` - Compare Qwen vs ChatGPT
- `add_nssec_codes.py` - Add NS-SEC codes to SOC results
- `tables912v6.xlsx` - ONS NS-SEC lookup table
