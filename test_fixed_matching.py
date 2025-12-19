#!/usr/bin/env python3
"""
Test the fixed IXI ID matching
"""

import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Test the extraction function
def test_extraction():
    """Test the new extraction method"""
    test_files = [
        "IXI002-Guys-0828-T1.nii.gz",
        "IXI012-HH-1211-T1.nii.gz", 
        "IXI013-HH-1212-T1.nii.gz",
        "IXI014-HH-1236-T1.nii.gz",
        "IXI015-HH-1258-T1.nii.gz"
    ]
    
    print("Testing ID extraction:")
    for filename in test_files:
        import re
        match = re.search(r'IXI(\d+)', filename.replace('.nii.gz', '').replace('.nii', ''))
        if match:
            numeric_id = int(match.group(1))
            print(f"  {filename} -> {numeric_id}")

# Test with actual data
def test_with_data():
    """Test with actual Excel data"""
    excel_path = project_root / 'data' / 'raw' / 'ixi_dataset' / 'IXI.xls'
    df = pd.read_excel(excel_path)
    
    print(f"\nExcel data sample:")
    print(df[['IXI_ID', 'AGE']].head(10))
    
    # Test some known mappings
    test_mappings = [
        ("IXI002-Guys-0828-T1.nii.gz", 2),
        ("IXI012-HH-1211-T1.nii.gz", 12),
        ("IXI013-HH-1212-T1.nii.gz", 13),
        ("IXI014-HH-1236-T1.nii.gz", 14),
        ("IXI015-HH-1258-T1.nii.gz", 15),
    ]
    
    print(f"\nTesting known mappings:")
    for filename, expected_id in test_mappings:
        import re
        match = re.search(r'IXI(\d+)', filename.replace('.nii.gz', '').replace('.nii', ''))
        if match:
            extracted_id = int(match.group(1))
            in_excel = extracted_id in df['IXI_ID'].values
            status = "✅" if in_excel else "❌"
            print(f"  {filename} -> {extracted_id} (expected {expected_id}) {status}")

if __name__ == "__main__":
    test_extraction()
    test_with_data()