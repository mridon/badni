#!/usr/bin/env python3
"""
Comprehensive debug script for IXI ID matching
"""

import sys
import os
import pandas as pd
import tarfile
from pathlib import Path
import re

# Setup paths
project_root = Path(__file__).parent
raw_path = project_root / 'data' / 'raw' / 'ixi_dataset'
tar_path = raw_path / 'IXI-T1.tar'
excel_path = raw_path / 'IXI.xls'

print("IXI DATASET MATCHING DEBUG")
print("=" * 60)

# 1. Analyze Excel file
print("\n1. EXCEL FILE ANALYSIS:")
print("-" * 30)
df = pd.read_excel(excel_path)
print(f"Total records: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nIXI_ID sample (first 20):")
print(df['IXI_ID'].head(20).tolist())
print(f"\nIXI_ID data type: {df['IXI_ID'].dtype}")
print(f"\nIXI_ID unique values (first 10): {df['IXI_ID'].unique()[:10]}")

# Check for different formats in Excel
print(f"\nExcel ID formats analysis:")
excel_ids = df['IXI_ID'].astype(str)
print(f"  Starts with 'IXI': {sum(excel_ids.str.startswith('IXI'))}")
print(f"  Is numeric only: {sum(excel_ids.str.isdigit())}")
print(f"  Contains letters: {sum(excel_ids.str.contains('[A-Za-z]'))}")

# 2. Extract and analyze TAR file names
print("\n2. TAR FILE ANALYSIS:")
print("-" * 30)

if not tar_path.exists():
    print(f"❌ TAR file not found: {tar_path}")
    sys.exit(1)

# Extract first 50 files to analyze naming patterns
file_samples = []
with tarfile.open(tar_path, 'r') as tar:
    members = [m for m in tar.getmembers() if m.isfile()][:50]
    for member in members:
        filename = os.path.basename(member.name)
        file_samples.append(filename)

print(f"First 20 files in TAR:")
for i, filename in enumerate(file_samples[:20]):
    print(f"  {i+1:2d}. {filename}")

# 3. Extract subject IDs from filenames using different methods
print("\n3. SUBJECT ID EXTRACTION METHODS:")
print("-" * 30)

def extract_subject_id_method1(filename):
    """Method 1: Split by hyphen and take first part"""
    name = filename.replace('.nii.gz', '').replace('.nii', '')
    parts = name.split('-')
    if len(parts) > 0 and parts[0].startswith('IXI'):
        return parts[0]
    return None

def extract_subject_id_method2(filename):
    """Method 2: Regex pattern for IXI followed by digits"""
    pattern = r'IXI\d+'
    match = re.search(pattern, filename)
    return match.group(0) if match else None

def extract_subject_id_method3(filename):
    """Method 3: Extract digits and add IXI prefix"""
    digits = re.findall(r'\d+', filename)
    if digits and len(digits[0]) <= 4:
        return f"IXI{digits[0].zfill(3)}"
    return None

def extract_subject_id_method4(filename):
    """Method 4: Flexible extraction"""
    name = filename.replace('.nii.gz', '').replace('.nii', '')
    
    # Try different patterns
    patterns = [
        r'^IXI\d+',  # Starts with IXI followed by digits
        r'IXI\d+',   # Contains IXI followed by digits anywhere
        r'^\d+',     # Starts with digits only
    ]
    
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            id_str = match.group(0)
            if id_str.isdigit():
                return f"IXI{id_str.zfill(3)}"
            else:
                return id_str
    return None

# Test all extraction methods
methods = [
    ("Method 1 (split by hyphen)", extract_subject_id_method1),
    ("Method 2 (regex IXI+d)", extract_subject_id_method2),
    ("Method 3 (digits + IXI)", extract_subject_id_method3),
    ("Method 4 (flexible)", extract_subject_id_method4),
]

print("Testing extraction methods on first 10 files:")
for filename in file_samples[:10]:
    print(f"\nFile: {filename}")
    for method_name, method_func in methods:
        extracted_id = method_func(filename)
        in_excel = extracted_id in df['IXI_ID'].values if extracted_id else False
        status = "✅" if in_excel else "❌"
        print(f"  {method_name}: {extracted_id} {status}")

# 4. Find the best extraction method
print("\n4. FINDING BEST EXTRACTION METHOD:")
print("-" * 30)

best_method = None
best_matches = 0

for method_name, method_func in methods:
    extracted_ids = []
    for filename in file_samples:
        extracted_id = method_func(filename)
        if extracted_id:
            extracted_ids.append(extracted_id)
    
    # Count matches with Excel
    matches = sum(1 for eid in extracted_ids if eid in df['IXI_ID'].values)
    print(f"{method_name}: {matches}/{len(extracted_ids)} matches")
    
    if matches > best_matches:
        best_matches = matches
        best_method = (method_name, method_func)

print(f"\n🏆 BEST METHOD: {best_method[0]} with {best_matches} matches")

# 5. Check for specific pattern issues
print("\n5. PATTERN ANALYSIS:")
print("-" * 30)

print("Common filename patterns found:")
pattern_counts = {}
for filename in file_samples:
    # Remove extensions
    clean_name = filename.replace('.nii.gz', '').replace('.nii', '')
    
    # Count patterns like "IXI001-Guys-0828-T1"
    if '-' in clean_name:
        first_part = clean_name.split('-')[0]
        pattern_counts[first_part] = pattern_counts.get(first_part, 0) + 1

print("Most common filename patterns:")
for pattern, count in list(pattern_counts.items())[:10]:
    print(f"  {pattern}: {count} files")

# 6. Manual matching test
print("\n6. MANUAL MATCHING TEST:")
print("-" * 30)

print("Testing manual matches for first 5 files:")
for filename in file_samples[:5]:
    extracted_id = best_method[1](filename)
    if extracted_id:
        # Check exact match
        exact_match = extracted_id in df['IXI_ID'].values
        # Check if we need to modify the ID
        modified_ids = []
        if not exact_match:
            # Try common modifications
            id_num = extracted_id.replace('IXI', '')
            modified_ids.append(f"IXI{id_num}")  # Ensure proper format
            modified_ids.append(f"IXI{id_num.zfill(3)}")  # Add leading zeros
            if id_num.startswith('0'):
                modified_ids.append(f"IXI{id_num.lstrip('0')}")  # Remove leading zeros
        
        print(f"\nFile: {filename}")
        print(f"  Extracted: {extracted_id}")
        print(f"  Exact match: {exact_match}")
        if modified_ids:
            print(f"  Modified attempts: {modified_ids}")
            for mod_id in modified_ids:
                if mod_id in df['IXI_ID'].values:
                    print(f"    ✅ Match found: {mod_id}")
                    break

print("\n" + "=" * 60)
print("DEBUG COMPLETE")