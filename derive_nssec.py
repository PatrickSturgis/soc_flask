#!/usr/bin/env python3
"""
Derive NS-SEC codes from SOC + employment status.

Merges Qwen SOC classification results (father + mother) with the source
WAS data, then derives 7-class analytical NS-SEC using the ONS reduced
derivation table (Table 12, tables912v6.xlsx).

Employment status mapping (from WAS fthecstr7/mthecstr7):
  1 = Employee       → emp_r column
  2 = Self-employed  → seno_r column (assume no employees)
  3 = Unpaid worker  → emp_r column
  Other / missing    → ssec column (simplified, SOC-only)

Parent NS-SEC: dominance approach — takes the higher class (lower number)
of father and mother. Also maps 7-class to 5-class for comparison with
respondent's own nssec5r7 (intergenerational social mobility).
"""
import pandas as pd
import sys

# --- File paths ---
SOURCE_FILE = 'WAS_questions/r7_parent_vars.csv'
FATHER_SOC_FILE = 'soc_results_Qwen_20251119_172203.csv'
MOTHER_SOC_FILE = 'soc_results_Qwen_mothers_v2.csv'
LOOKUP_FILE = 'tables912v6.xlsx'
OUTPUT_FILE = 'soc_nssec_combined.csv'

# --- Load ONS NS-SEC lookup (Table 12 reduced classes) ---
print("Loading ONS NS-SEC lookup table...")
t12 = pd.read_excel(LOOKUP_FILE, sheet_name='Table 12 red classes', header=None)
lookup = t12.iloc[4:].copy()
lookup.columns = ['soc', 'desc', 'ssec', 'semp_r', 'seno_r', 'man_r', 'sup_r', 'emp_r']
lookup = lookup[lookup['soc'].notna()].copy()
lookup['soc'] = lookup['soc'].astype(int).astype(str)

# Build per-column dictionaries for fast lookup
nssec_cols = ['ssec', 'semp_r', 'seno_r', 'man_r', 'sup_r', 'emp_r']
nssec_lookup = {}
for col in nssec_cols:
    nssec_lookup[col] = dict(zip(lookup['soc'], lookup[col]))
print(f"  Loaded {len(lookup)} SOC codes")

# --- Load source data ---
print("Loading source data (r7_parent_vars.csv)...")
source = pd.read_csv(SOURCE_FILE)
print(f"  {len(source):,} rows")

# --- Load father's SOC results ---
print("Loading father's Qwen SOC results...")
father_soc = pd.read_csv(FATHER_SOC_FILE, usecols=['pidno', 'soc_code', 'soc_desc', 'soc_conf'])
father_soc = father_soc.rename(columns={
    'soc_code': 'father_soc_code',
    'soc_desc': 'father_soc_desc',
    'soc_conf': 'father_soc_conf'
})
print(f"  {len(father_soc):,} rows")

# --- Load mother's SOC results (if available) ---
try:
    print("Loading mother's Qwen SOC results...")
    # Read header to detect column names (may use 'id' instead of 'pidno')
    mother_header = pd.read_csv(MOTHER_SOC_FILE, nrows=0).columns.tolist()
    id_col = 'id' if 'id' in mother_header else 'pidno'
    mother_soc = pd.read_csv(MOTHER_SOC_FILE, usecols=[id_col, 'soc_code', 'soc_desc', 'soc_conf'])
    if id_col != 'pidno':
        mother_soc = mother_soc.rename(columns={id_col: 'pidno'})
    mother_soc = mother_soc.rename(columns={
        'soc_code': 'mother_soc_code',
        'soc_desc': 'mother_soc_desc',
        'soc_conf': 'mother_soc_conf'
    })
    print(f"  {len(mother_soc):,} rows")
    has_mother = True
except FileNotFoundError:
    print("  ** Not yet available — will process father only **")
    has_mother = False


def derive_nssec(soc_code, emp_status):
    """Derive NS-SEC class from SOC code and employment status.

    Returns (nssec_class, derivation_method) tuple.
    """
    if pd.isna(soc_code) or str(soc_code).strip().lower() in ('', 'nan', '-9', 'none'):
        return pd.NA, 'missing_soc'

    try:
        soc_str = str(int(float(soc_code)))
    except (ValueError, TypeError):
        return pd.NA, 'invalid_soc'

    # Check SOC exists in lookup
    if soc_str not in nssec_lookup['ssec']:
        return pd.NA, 'soc_not_found'

    emp = int(emp_status) if pd.notna(emp_status) else -9

    if emp == 1:  # Employee
        return nssec_lookup['emp_r'].get(soc_str, pd.NA), 'emp_r'
    elif emp == 2:  # Self-employed (assume no employees)
        return nssec_lookup['seno_r'].get(soc_str, pd.NA), 'seno_r'
    elif emp == 3:  # Unpaid family worker → treat as employee
        return nssec_lookup['emp_r'].get(soc_str, pd.NA), 'emp_r'
    else:  # Not working / don't know / not asked → simplified
        return nssec_lookup['ssec'].get(soc_str, pd.NA), 'ssec'


# --- Merge father SOC with source ---
print("\nMerging father's SOC codes...")
merged = source.merge(father_soc, on='pidno', how='left')
match_count = merged['father_soc_code'].notna().sum()
print(f"  Matched: {match_count:,} / {len(merged):,}")

# --- Merge mother SOC if available ---
if has_mother:
    print("Merging mother's SOC codes...")
    merged = merged.merge(mother_soc, on='pidno', how='left')
    match_count = merged['mother_soc_code'].notna().sum()
    print(f"  Matched: {match_count:,} / {len(merged):,}")

# --- Derive father's NS-SEC ---
print("\nDeriving father's NS-SEC...")
father_results = merged.apply(
    lambda row: derive_nssec(row.get('father_soc_code'), row.get('fthecstr7')),
    axis=1, result_type='expand'
)
merged['father_nssec'] = father_results[0]
merged['father_nssec_method'] = father_results[1]

derived = merged['father_nssec'].notna().sum()
total_with_soc = merged['father_soc_code'].notna().sum()
print(f"  Derived: {derived:,} / {total_with_soc:,} (of those with SOC codes)")

# Method breakdown
print("  Derivation methods:")
print(merged['father_nssec_method'].value_counts().to_string(header=False))

# --- Derive mother's NS-SEC ---
if has_mother:
    print("\nDeriving mother's NS-SEC...")
    mother_results = merged.apply(
        lambda row: derive_nssec(row.get('mother_soc_code'), row.get('mthecstr7')),
        axis=1, result_type='expand'
    )
    merged['mother_nssec'] = mother_results[0]
    merged['mother_nssec_method'] = mother_results[1]

    derived = merged['mother_nssec'].notna().sum()
    total_with_soc = merged['mother_soc_code'].notna().sum()
    print(f"  Derived: {derived:,} / {total_with_soc:,} (of those with SOC codes)")
    print("  Derivation methods:")
    print(merged['mother_nssec_method'].value_counts().to_string(header=False))

# --- 7-class to 5-class NS-SEC mapping ---
# ONS 7→5: 1→1, 2→1, 3→2, 4→3, 5→3, 6→4, 7→5
NSSEC_7TO5 = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 5}

print("\nMapping 7-class to 5-class NS-SEC...")
merged['father_nssec5'] = merged['father_nssec'].map(NSSEC_7TO5)

if has_mother:
    merged['mother_nssec5'] = merged['mother_nssec'].map(NSSEC_7TO5)

# --- Parent NS-SEC (dominance approach) ---
# Takes the higher class = lower number of father and mother
# If only one parent available, uses that one
print("Deriving parent NS-SEC (dominance approach)...")

if has_mother:
    merged['parent_nssec'] = merged[['father_nssec', 'mother_nssec']].min(axis=1)
    merged['parent_nssec5'] = merged[['father_nssec5', 'mother_nssec5']].min(axis=1)
    # Track which parent was used
    merged['parent_nssec_source'] = 'none'
    has_f = merged['father_nssec'].notna()
    has_m = merged['mother_nssec'].notna()
    merged.loc[has_f & ~has_m, 'parent_nssec_source'] = 'father_only'
    merged.loc[~has_f & has_m, 'parent_nssec_source'] = 'mother_only'
    merged.loc[has_f & has_m, 'parent_nssec_source'] = merged.loc[has_f & has_m].apply(
        lambda r: 'father' if r['father_nssec'] <= r['mother_nssec'] else 'mother', axis=1)

    parent_derived = merged['parent_nssec'].notna().sum()
    print(f"  Parent NS-SEC derived: {parent_derived:,}")
    print("  Source breakdown:")
    print(merged.loc[merged['parent_nssec'].notna(), 'parent_nssec_source'].value_counts().to_string(header=False))
else:
    # Father only — use father as parent NS-SEC
    merged['parent_nssec'] = merged['father_nssec']
    merged['parent_nssec5'] = merged['father_nssec5']
    merged['parent_nssec_source'] = merged['father_nssec'].apply(
        lambda x: 'father_only' if pd.notna(x) else 'none')
    print("  (Mother not yet available — using father only)")

# --- Select output columns ---
out_cols = [
    'pidno', 'sexr7', 'dvager7',
    # Respondent's own NS-SEC (for mobility comparison)
    'nssecr7', 'nssec5r7',
    # Father
    'fthjobtr7', 'fthecstr7', 'father_soc_code', 'father_soc_desc', 'father_soc_conf',
    'father_nssec', 'father_nssec5', 'father_nssec_method',
]
if has_mother:
    out_cols += [
        # Mother
        'mthjobtr7', 'mthecstr7', 'mother_soc_code', 'mother_soc_desc', 'mother_soc_conf',
        'mother_nssec', 'mother_nssec5', 'mother_nssec_method',
    ]
out_cols += [
    # Parent (dominance)
    'parent_nssec', 'parent_nssec5', 'parent_nssec_source',
]
# Keep only columns that exist
out_cols = [c for c in out_cols if c in merged.columns]
output = merged[out_cols]

# --- Save ---
output.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved to: {OUTPUT_FILE}")
print(f"  Rows: {len(output):,}")
print(f"  Columns: {', '.join(out_cols)}")

# --- Summary ---
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Total respondents:          {len(output):,}")
print(f"Father SOC classified:      {output['father_soc_code'].notna().sum():,}")
print(f"Father NS-SEC derived:      {output['father_nssec'].notna().sum():,}")
if has_mother:
    print(f"Mother SOC classified:      {output['mother_soc_code'].notna().sum():,}")
    print(f"Mother NS-SEC derived:      {output['mother_nssec'].notna().sum():,}")
print(f"Parent NS-SEC (dominance):  {output['parent_nssec'].notna().sum():,}")

# NS-SEC distributions
print(f"\nFather NS-SEC (7-class):")
print(output['father_nssec'].value_counts().sort_index().to_string())
if has_mother:
    print(f"\nMother NS-SEC (7-class):")
    print(output['mother_nssec'].value_counts().sort_index().to_string())
print(f"\nParent NS-SEC (7-class, dominance):")
print(output['parent_nssec'].value_counts().sort_index().to_string())
print(f"\nParent NS-SEC (5-class, dominance):")
print(output['parent_nssec5'].value_counts().sort_index().to_string())

# Mobility table preview (parent 5-class vs respondent 5-class)
valid = output[(output['parent_nssec5'].notna()) & (output['nssec5r7'].notna()) & (~output['nssec5r7'].isin([-9, 96, 97]))]
if len(valid) > 0:
    print(f"\nMobility table preview (parent vs respondent, 5-class, n={len(valid):,}):")
    ct = pd.crosstab(valid['parent_nssec5'].astype(int), valid['nssec5r7'].astype(int),
                      rownames=['Parent'], colnames=['Respondent'], margins=True)
    print(ct.to_string())
print("=" * 60)
