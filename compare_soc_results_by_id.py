#!/usr/bin/env python3
"""
Compare Qwen vs ChatGPT SOC classifications using respondent IDs.
"""
import pandas as pd
import sys

# Load both datasets
print("Loading datasets...")
chatgpt_file = "soc_results_GPT_20251111_221719.csv"
qwen_file = "soc_results_Qwen_20251119_172203.csv"

try:
    chatgpt = pd.read_csv(chatgpt_file)
    print(f"✅ ChatGPT results: {len(chatgpt):,} rows (raw)")
except:
    print(f"❌ Could not load {chatgpt_file}")
    sys.exit(1)

try:
    qwen = pd.read_csv(qwen_file)
    print(f"✅ Qwen results: {len(qwen):,} rows")
except:
    print(f"❌ Could not load {qwen_file}")
    sys.exit(1)

# Filter ChatGPT to only valid classifications (remove "Don't know", NA, etc.)
print(f"\n🔄 Filtering ChatGPT data to valid classifications only...")
before_count = len(chatgpt)

soc_col = 'father_soc_code'
chatgpt = chatgpt[chatgpt[soc_col].notna()]
chatgpt = chatgpt[chatgpt[soc_col] != "Don't know"]
chatgpt = chatgpt[chatgpt[soc_col] != "Don't Know"]
chatgpt = chatgpt[chatgpt[soc_col] != ""]

if 'father_skipped' in chatgpt.columns:
    chatgpt = chatgpt[chatgpt['father_skipped'] != True]
    chatgpt = chatgpt[chatgpt['father_skipped'] != 'True']

after_count = len(chatgpt)
removed = before_count - after_count

print(f"   ✅ Filtered ChatGPT: {after_count:,} rows (removed {removed:,} invalid)")
print(f"   Now comparable to Qwen: {len(qwen):,} rows")

# Merge on pidno (respondent ID)
print(f"\n📌 Merging on respondent ID (pidno)...")

# Check ID columns
print(f"   ChatGPT ID column: 'id'")
print(f"   Qwen ID column: 'pidno'")

# Merge
merged = chatgpt.merge(
    qwen[['pidno', 'fthjobtr7', 'soc_code', 'soc_desc', 'soc_conf']],
    left_on='id',
    right_on='pidno',
    how='inner'
)

print(f"\n✅ Merged dataset: {len(merged):,} respondents")

# Find SOC code column names
chatgpt_soc_col = 'father_soc_code'
qwen_soc_col = 'soc_code'

print(f"\n📊 Comparing: {chatgpt_soc_col} vs {qwen_soc_col}")

# Calculate agreement
merged['agree'] = merged[chatgpt_soc_col].astype(str) == merged[qwen_soc_col].astype(str)
agreement_count = merged['agree'].sum()
agreement_rate = agreement_count / len(merged) * 100

print("\n" + "=" * 80)
print("AGREEMENT ANALYSIS - 4-DIGIT SOC CODES")
print("=" * 80)
print(f"Total comparisons: {len(merged):,}")
print(f"Agreements: {agreement_count:,}")
print(f"Disagreements: {len(merged) - agreement_count:,}")
print(f"\n📊 4-digit agreement rate: {agreement_rate:.1f}%")
print("=" * 80)

# Also check 3-digit agreement (major group level)
merged['chatgpt_3digit'] = merged[chatgpt_soc_col].astype(str).str[:3]
merged['qwen_3digit'] = merged[qwen_soc_col].astype(str).str[:3]
merged['agree_3digit'] = merged['chatgpt_3digit'] == merged['qwen_3digit']
agreement_3digit_count = merged['agree_3digit'].sum()
agreement_3digit_rate = agreement_3digit_count / len(merged) * 100

print("\n" + "=" * 80)
print("AGREEMENT ANALYSIS - 3-DIGIT SOC CODES (Major Group)")
print("=" * 80)
print(f"Total comparisons: {len(merged):,}")
print(f"Agreements: {agreement_3digit_count:,}")
print(f"Disagreements: {len(merged) - agreement_3digit_count:,}")
print(f"\n📊 3-digit agreement rate: {agreement_3digit_rate:.1f}%")
print("=" * 80)

# Show some examples of disagreements
disagreements = merged[~merged['agree']].head(10)
if len(disagreements) > 0:
    print("\n" + "=" * 80)
    print("SAMPLE DISAGREEMENTS (first 10):")
    print("=" * 80)

    job_col = 'father_job_title'

    for idx, row in disagreements.iterrows():
        job = row.get(job_col, 'Unknown')
        respondent_id = row['id']
        chatgpt_code = row[chatgpt_soc_col]
        qwen_code = row[qwen_soc_col]
        qwen_conf = row.get('soc_conf', 'N/A')

        print(f"\nID: {respondent_id}, Job: '{job}'")
        print(f"  ChatGPT: {chatgpt_code}")
        print(f"  Qwen:    {qwen_code} (confidence: {qwen_conf})")

# Agreement by Qwen confidence level
if 'soc_conf' in merged.columns:
    print("\n" + "=" * 80)
    print("AGREEMENT BY QWEN CONFIDENCE:")
    print("=" * 80)

    merged['conf_numeric'] = pd.to_numeric(merged['soc_conf'], errors='coerce')

    # Group by confidence bins
    bins = [0, 70, 85, 95, 100]
    labels = ['<70%', '70-85%', '85-95%', '95-100%']
    merged['conf_bin'] = pd.cut(merged['conf_numeric'], bins=bins, labels=labels, include_lowest=True)

    for bin_label in labels:
        subset = merged[merged['conf_bin'] == bin_label]
        if len(subset) > 0:
            agree_pct = subset['agree'].sum() / len(subset) * 100
            print(f"{bin_label}: {agree_pct:.1f}% agreement (n={len(subset):,})")

# Create clean output with only requested columns
output_df = pd.DataFrame({
    'id': merged['id'],
    'father_job_title': merged['father_job_title'],
    'father_soc_GPT': merged['father_soc_code'],
    'father_soc_GPT_description': merged['father_soc_description'],
    'father_confidence_gpt': merged['father_confidence'],
    'father_soc_Qwen': merged['soc_code'],
    'father_soc_description_qwen': merged['soc_desc'],
    'father_confidence_qwen': merged['soc_conf'],
    'Agree': merged['agree']
})

# Save comparison
output_file = "soc_comparison_by_id.csv"
output_df.to_csv(output_file, index=False)
print(f"\n💾 Saved comparison to: {output_file}")

print("\n" + "=" * 80)
print("INTERPRETATION:")
print("=" * 80)
print("""
✅ >90% agreement: Excellent - models largely agree
⚠️  80-90% agreement: Good - some differences but reasonable
❌ <80% agreement: Poor - investigate systematic differences

Note: Some disagreement is expected due to:
- Ambiguous job titles
- Different model interpretations
- SOC code granularity (4-digit codes close but not exact)
""")
print("=" * 80)
