#!/usr/bin/env python3
"""
Debug TAR extraction and file finding
"""

import sys
import os
import tarfile
from pathlib import Path

# Setup paths
project_root = Path(__file__).parent
raw_path = project_root / 'data' / 'raw' / 'ixi_dataset'
tar_path = raw_path / 'IXI-T1.tar'
extract_path = raw_path / 'extracted'

print("TAR EXTRACTION DEBUG")
print("=" * 50)

# Check if TAR file exists
print(f"TAR file exists: {tar_path.exists()}")
print(f"TAR file size: {tar_path.stat().st_size if tar_path.exists() else 'N/A'} bytes")

# Check extraction directory
print(f"\nExtraction path: {extract_path}")
print(f"Extraction path exists: {extract_path.exists()}")

# Extract files and see what's inside
if not extract_path.exists():
    print("\nExtracting TAR file...")
    extract_path.mkdir(parents=True, exist_ok=True)
    
    with tarfile.open(tar_path, 'r') as tar:
        members = tar.getmembers()
        print(f"Total members in TAR: {len(members)}")
        
        # Extract all files
        for member in members[:10]:  # First 10 to see structure
            print(f"  {member.name} (file: {member.isfile()}, dir: {member.isdir()})")
            tar.extract(member, path=extract_path)
        
        print("... (extracting remaining files)")
        for member in members[10:]:
            tar.extract(member, path=extract_path)
    
    print(f"Extraction complete to: {extract_path}")

# Now check what was extracted
print(f"\nChecking extracted files...")
nifti_files = []
total_files = 0

for root, dirs, files in os.walk(extract_path):
    total_files += len(files)
    for file in files:
        if file.endswith(('.nii', '.nii.gz')):
            full_path = os.path.join(root, file)
            nifti_files.append(full_path)

print(f"Total files in extraction: {total_files}")
print(f"Total NIfTI files found: {len(nifti_files)}")

if nifti_files:
    print(f"\nFirst 10 NIfTI files:")
    for i, file_path in enumerate(nifti_files[:10]):
        print(f"  {i+1}. {file_path}")
        
    # Test subject ID extraction
    print(f"\nTesting subject ID extraction:")
    for file_path in nifti_files[:5]:
        filename = os.path.basename(file_path)
        import re
        match = re.search(r'IXI(\d+)', filename.replace('.nii.gz', '').replace('.nii', ''))
        if match:
            numeric_id = int(match.group(1))
            print(f"  {filename} -> {numeric_id}")
else:
    print(f"\n❌ NO NIFTI FILES FOUND!")
    print(f"Listing first 20 files in extraction directory:")
    all_files = []
    for root, dirs, files in os.walk(extract_path):
        for file in files[:20]:
            all_files.append(os.path.join(root, file))
            print(f"  {file}")
    
    if not all_files:
        print("  No files found at all!")

print(f"\nExtraction path structure:")
for item in extract_path.iterdir():
    if item.is_dir():
        print(f"  📁 {item.name}/")
        # Show first few files in subdirectory
        sub_files = list(item.iterdir())[:3]
        for sub_file in sub_files:
            print(f"    └── {sub_file.name}")
    else:
        print(f"  📄 {item.name}")