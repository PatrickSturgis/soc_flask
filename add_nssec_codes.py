#!/usr/bin/env python3
"""
Add NS-SEC codes to the SOC comparison file using the lookup table.
"""
import pandas as pd

# Load the lookup table from Table 12 (analytical 7-class NS-SEC)
print("Loading NS-SEC lookup table from tables912v6.xlsx (Table 12 - 7 analytical classes)...")
table12 = pd.read_excel('tables912v6.xlsx', sheet_name='Table 12 red classes', header=None)

# Extract SOC to NS-SEC mapping (skip first 4 rows, columns 0 and 2)
# Row 3 has headers: [nan, nan, 'ssec', ...]
# Data starts at row 4
soc_col = table12.iloc[4:, 0]  # SOC codes
ssec_col = table12.iloc[4:, 2]  # ssec values (7-class analytical)

# Create lookup dictionary
soc_to_nssec = {}
for soc, ssec in zip(soc_col, ssec_col):
    if pd.notna(soc) and pd.notna(ssec):
        # Convert SOC to string (4-digit format)
        soc_str = str(int(soc)) if isinstance(soc, (int, float)) else str(soc)
        soc_to_nssec[soc_str] = ssec

print(f"✅ Loaded {len(soc_to_nssec):,} SOC to NS-SEC mappings")
print(f"   Sample mappings: {dict(list(soc_to_nssec.items())[:5])}")

# Load the comparison file
print("\nLoading SOC comparison file...")
comparison = pd.read_csv('soc_comparison_qwen_vs_chatgpt.csv')
print(f"✅ Loaded {len(comparison):,} rows")

# Add NS-SEC codes for both GPT and Qwen
print("\n🔄 Mapping SOC codes to NS-SEC...")

# Convert SOC codes to strings and lookup
comparison['father_soc_GPT_str'] = comparison['father_soc_GPT'].astype(str)
comparison['father_soc_Qwen_str'] = comparison['father_soc_Qwen'].astype(str)

comparison['nssec_GPT'] = comparison['father_soc_GPT_str'].map(soc_to_nssec)
comparison['nssec_Qwen'] = comparison['father_soc_Qwen_str'].map(soc_to_nssec)

# Check how many were successfully mapped
gpt_mapped = comparison['nssec_GPT'].notna().sum()
qwen_mapped = comparison['nssec_Qwen'].notna().sum()

print(f"   GPT: {gpt_mapped:,} / {len(comparison):,} mapped ({gpt_mapped/len(comparison)*100:.1f}%)")
print(f"   Qwen: {qwen_mapped:,} / {len(comparison):,} mapped ({qwen_mapped/len(comparison)*100:.1f}%)")

# Calculate NS-SEC agreement
comparison['nssec_Agree'] = comparison['nssec_GPT'] == comparison['nssec_Qwen']
nssec_agreement_count = comparison['nssec_Agree'].sum()
nssec_agreement_rate = nssec_agreement_count / len(comparison) * 100

print(f"\n📊 NS-SEC Agreement: {nssec_agreement_count:,} / {len(comparison):,} ({nssec_agreement_rate:.1f}%)")

# Create final output with columns in order
output = pd.DataFrame({
    'id': comparison['id'],
    'father_job_title': comparison['father_job_title'],
    'father_soc_GPT': comparison['father_soc_GPT'],
    'father_soc_GPT_description': comparison['father_soc_GPT_description'],
    'father_confidence_gpt': comparison['father_confidence_gpt'],
    'nssec_GPT': comparison['nssec_GPT'],
    'father_soc_Qwen': comparison['father_soc_Qwen'],
    'father_soc_description_qwen': comparison['father_soc_description_qwen'],
    'father_confidence_qwen': comparison['father_confidence_qwen'],
    'nssec_Qwen': comparison['nssec_Qwen'],
    'Agree_SOC': comparison['Agree'],
    'Agree_NSSEC': comparison['nssec_Agree']
})

# Save
output_file = 'soc_comparison_with_nssec.csv'
output.to_csv(output_file, index=False)
print(f"\n💾 Saved to: {output_file}")

# Show some examples
print("\n" + "=" * 80)
print("SAMPLE ROWS (first 5):")
print("=" * 80)
for i in range(min(5, len(output))):
    row = output.iloc[i]
    print(f"\nJob: {row['father_job_title']}")
    print(f"  GPT:  SOC {row['father_soc_GPT']} → NS-SEC {row['nssec_GPT']}")
    print(f"  Qwen: SOC {row['father_soc_Qwen']} → NS-SEC {row['nssec_Qwen']}")
    print(f"  SOC Agree: {row['Agree_SOC']}, NS-SEC Agree: {row['Agree_NSSEC']}")

print("\n" + "=" * 80)
print("SUMMARY:")
print("=" * 80)
print(f"SOC Agreement:    {comparison['Agree'].sum():,} / {len(comparison):,} ({comparison['Agree'].sum()/len(comparison)*100:.1f}%)")
print(f"NS-SEC Agreement: {nssec_agreement_count:,} / {len(comparison):,} ({nssec_agreement_rate:.1f}%)")
print("=" * 80)
