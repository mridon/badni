import os 
import tarfile
import pandas as pd
import numpy as np
import logging 
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import re

from .base_processor import BaseDataProcessor

class IXIDataProcessor(BaseDataProcessor):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.raw_path = config['ixi']['raw_data_path']
        self.processed_path = config['ixi']['processed_data_path']
        self.logger = logging.getLogger(__name__)

        # create directories
        self._create_directories()
    
    def _create_directories(self):
        os.makedirs(self.processed_path, exist_ok=True)
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(self.processed_path, split), exist_ok=True)
        os.makedirs(os.path.join(self.processed_path, 'metadata'), exist_ok=True)

    def extract_t1_images(self):
        """Extract T1 images from tar file - FIXED VERSION"""
        tar_path = os.path.join(self.raw_path, self.config['ixi']['t1_tar_file'])
        extract_path = os.path.join(self.raw_path, 'extracted')

        self.logger.info(f"Looking for TAR file at: {tar_path}")
        self.logger.info(f"TAR file exists: {os.path.exists(tar_path)}")
        
        if not os.path.exists(tar_path):
            raise FileNotFoundError(f"TAR file not found at: {tar_path}")
        
        # Always recreate extraction to ensure clean state
        import shutil
        if os.path.exists(extract_path):
            self.logger.info("Removing existing extraction directory...")
            shutil.rmtree(extract_path)
        
        self.logger.info(f"Extracting T1 images from {tar_path} to {extract_path}...")
        os.makedirs(extract_path, exist_ok=True)

        try:
            with tarfile.open(tar_path, 'r') as tar:
                members = [m for m in tar.getmembers() if m.isfile()]
                self.logger.info(f"Found {len(members)} files in TAR")
                
                # Extract with progress bar
                for member in tqdm(members, desc="Extracting T1 images"):
                    tar.extract(member, path=extract_path)
                
                self.logger.info(f"Extracted {len(members)} files to {extract_path}")
                
                # Verify extraction
                extracted_files = []
                for root, dirs, files in os.walk(extract_path):
                    for file in files:
                        if file.endswith(('.nii', '.nii.gz')):
                            extracted_files.append(os.path.join(root, file))
                
                self.logger.info(f"Found {len(extracted_files)} NIfTI files after extraction")
                
                if len(extracted_files) == 0:
                    self.logger.warning("No NIfTI files found after extraction!")
                    # List what was actually extracted
                    all_files = []
                    for root, dirs, files in os.walk(extract_path):
                        for file in files[:10]:  # First 10 files
                            all_files.append(file)
                    self.logger.warning(f"First 10 extracted files: {all_files}")
                
            return extract_path
            
        except Exception as e:
            self.logger.error(f"Error extracting TAR file: {e}")
            raise
    
    def load_demographic_data(self):
        excel_path = os.path.join(self.raw_path, self.config['ixi']['excel_file'])
        if not os.path.exists(excel_path):
            raise FileNotFoundError(f"Excel file not found: {excel_path}")
        
        self.logger.info(f"Excel file not found: {excel_path}")
        df = pd.read_excel(excel_path, sheet_name=self.config['ixi']['excel_sheet_name'])

        self.logger.info(f"Load {len(df)} subjects from Excel")
        self.logger.info(f"Columns: {df.columns.tolist()}")

        required_cols = [self.config['ixi']['id_column'], self.config['ixi']['age_column']]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        df = self._clean_demographic_data(df)
        return df

         
    def _clean_demographic_data(self, df):
        age_col = self.config['ixi']['age_column']
        initial_count = len(df)
        df = df.dropna(subset=[age_col])

        if len(df)<initial_count:
            self.logger.warning(f"Removed {initial_count - len(df)} subjects with missing age")
        df[age_col] = pd.to_numeric(df[age_col], errors='coerce')
        df = df.dropna(subset=[age_col])

        df = df[(df[age_col]>= 18) & (df[age_col]<=90)]
        self.logger.info(f"Final demographic data: {len(df)} subjects")
        self.logger.info(f"Age range {df[age_col].min():.1f}- {df[age_col].max():1f}")
        self.logger.info(f"Age range {df[age_col].mean():.1f} \u00B1 {df[age_col].std():1f}")
        
        return df
    
    def find_t1_images(self, extract_path):
        """Find all T1 NIfTI files in extracted directory - FIXED VERSION"""
        t1_images = {}
        
        self.logger.info(f"Searching for T1 NIfTI files in: {extract_path}")
        self.logger.info(f"Extraction path exists: {os.path.exists(extract_path)}")
        
        if not os.path.exists(extract_path):
            self.logger.error(f"Extraction path does not exist: {extract_path}")
            return t1_images
        
        # Count all files first
        all_files = []
        nifti_files = []
        
        for root, dirs, files in os.walk(extract_path):
            all_files.extend(files)
            for file in files:
                if file.endswith(('.nii', '.nii.gz')):
                    full_path = os.path.join(root, file)
                    nifti_files.append(full_path)
        
        self.logger.info(f"Total files in extraction: {len(all_files)}")
        self.logger.info(f"Total NIfTI files: {len(nifti_files)}")
        
        if len(nifti_files) == 0:
            self.logger.warning("No NIfTI files found!")
            self.logger.warning(f"First 10 files found: {all_files[:10]}")
            return t1_images
        
        # Process NIfTI files
        for file_path in nifti_files:
            filename = os.path.basename(file_path)
            subject_id = self._extract_subject_id(filename)
            
            if subject_id:
                t1_images[subject_id] = file_path
                self.logger.debug(f"Found T1 image: {filename} -> ID: {subject_id}")
            else:
                self.logger.warning(f"Could not extract subject ID from: {filename}")
        
        self.logger.info(f"Found {len(t1_images)} T1 images with valid subject IDs")
        
        if len(t1_images) == 0:
            self.logger.error("No T1 images with valid subject IDs found!")
            self.logger.error(f"Sample NIfTI files: {nifti_files[:5]}")
        
        return t1_images
    
    def _extract_subject_id(self, filename):
        """Extract subject ID from IXI filename and convert to match Excel format"""
        # Remove file extensions
        name = filename.replace('.nii.gz', '').replace('.nii', '')
        
        # Extract the numeric part from filename (e.g., "IXI002" -> 2, "IXI012" -> 12)
        import re
        match = re.search(r'IXI(\d+)', name)
        if match:
            numeric_id = match.group(1)  # Get the digits part
            # Convert to integer to match Excel format
            # "002" -> 2, "012" -> 12, "013" -> 13
            return int(numeric_id)
        
        self.logger.warning(f"Could not extract subject ID from: {filename}")
        return None

    def match_images_with_demographics(self, t1_images, demographics_df):
        matched_data = []
        id_col = self.config['ixi']['id_column']
        
        self.logger.info("Matching images with demographic data...")
        
        # Show samples for debugging
        sample_t1_ids = list(t1_images.keys())[:5]
        sample_excel_ids = demographics_df[id_col].head(5).tolist()
        
        self.logger.info(f"Sample T1 IDs (extracted): {sample_t1_ids}")
        self.logger.info(f"Sample Excel IDs: {sample_excel_ids}")
        
        match_count = 0
        
        for subject_id, file_path in t1_images.items():
            # subject_id is now an integer (from _extract_subject_id)
            
            # Look for exact integer match in Excel
            matched_record = demographics_df[demographics_df[id_col] == subject_id]
            
            if len(matched_record) > 0:
                record = matched_record.iloc[0]
                matched_data.append({
                    "subject_id": subject_id,
                    "file_path": file_path,
                    "age": record[self.config['ixi']['age_column']],
                    "gender": record.get(self.config['ixi']['gender_column'], None),
                    'demographic_data': record.to_dict()
                })
                match_count += 1
            else:
                self.logger.debug(f"No match for: {subject_id}")
        
        self.logger.info(f"Successfully matched {match_count} subjects")
        
        if match_count == 0:
            self.logger.error("No matches found! This suggests the ID extraction is still not working.")
            # Print more details for debugging
            self.logger.error(f"Total T1 images: {len(t1_images)}")
            self.logger.error(f"Total Excel records: {len(demographics_df)}")
            
            # Check first few manually
            self.logger.error("Manual check of first 5:")
            for i, (t1_id, file_path) in enumerate(list(t1_images.items())[:5]):
                in_excel = t1_id in demographics_df[id_col].values
                self.logger.error(f"  T1 ID {t1_id} in Excel: {in_excel}")
        
        return matched_data
    
    
    
    def _try_alternative_matches(self, demographics_df, id_col, subject_id):
        excel_ids_clean = demographics_df[id_col].astype(str).str.strip()

        alternatives = [
            subject_id,
            subject_id.replace("IXI", "").zfill(3),
            f"IXI{subject_id.replace('IXI', '').zfill(3)}",
            subject_id.upper(),
            subject_id.lower()
        ]

        for alt_id in alternatives:
            matches = demographics_df[excel_ids_clean == alt_id]
            if len(matches)>0:
                self.logger.info(f"Matched {subject_id} using alternatives: {alt_id}")
                return matches
            
        return demographics_df[excel_ids_clean == subject_id]



    
    def process_and_save_dataset(self, matched_data):
        processed_metadata = []

        subjects = [item['subject_id'] for item in matched_data]
        ages = [item['age'] for item in matched_data]

        train_subjects, test_subjects, train_ages, _ = train_test_split(
            subjects, ages,
            test_size= self.config['ixi']['test_size'],
            random_state = self.config['ixi']['random_state'],
            stratify=None
        )
        
        train_subjects, val_subjects = train_test_split(
            train_subjects,
            test_size= self.config['ixi']['val_size']/(1 - self.config['ixi']['test_size']),
            random_state = self.config['ixi']['random_state'],
            stratify=None
        )

        splits = {
            "train": train_subjects,
            "val": val_subjects,
            "test": test_subjects,
        }

        self.logger.info("Processing T1 images ...")

        for subject_data in tqdm(matched_data, desc="Processing subjects"):
            subject_id = subject_data['subject_id']

            split = None
            for split_name, split_subjects in splits.items():
                if subject_id in split_subjects:
                    split = split_name
                    break
            if split is None:
                continue

            processed_array = self.process_single_image(subject_data['file_path'])

            if processed_array is not None:
                npy_filename = f"{subject_id}.npy"
                npy_path = os.path.join(self.processed_path, split, npy_filename)
                np.save(npy_path, processed_array)

                processed_metadata.append({
                    'subject_id': subject_id,
                    'age': subject_data['age'],
                    'gender': subject_data['gender'],
                    'split': split,
                    'npy_path': npy_path,
                    'original_path': subject_data['file_path'],                
                })
            
        return processed_metadata
    
    
    def process_single_image(self, file_path):
        try:
            data, affine, header = self.load_nifti_file(file_path)
            if data is None:
                return None
            processed_data = self.preprocess_mri(data)
            return processed_data
        except Exception as e:
            self.logger.error(f"Error processing {file_path}: {e}")
            return None
    
    def save_metadata(self, processed_metadata):
        metadata_path = os.path.join(self.processed_path, 'metadata', 'ixi_processed_metadata.csv')
        metadata_df = pd.DataFrame(processed_metadata)
        metadata_df.to_csv(metadata_path, index=False)
        self.logger.info(f"Metadata saved to {metadata_path}")
        return metadata_df
    
    
    def run_full_pipeline(self):
        """Run the complete IXI data processing pipeline - FIXED VERSION"""
        self.logger.info("Starting IXI data processing pipeline")

        # Step 1: Extract T1 images
        self.logger.info("Step 1: Extracting T1 images...")
        extract_path = self.extract_t1_images()

        # Step 2: Load demographic data
        self.logger.info("Step 2: Loading demographic data...")
        demographics_df = self.load_demographic_data()

        # Step 3: Find T1 images
        self.logger.info("Step 3: Finding T1 images...")
        t1_images = self.find_t1_images(extract_path)

        if len(t1_images) == 0:
            self.logger.error("❌ No T1 images found! Cannot continue.")
            self.logger.error("Please check:")
            self.logger.error("1. TAR file exists and is not corrupted")
            self.logger.error("2. Extraction directory was created")
            self.logger.error("3. NIfTI files are present in extraction")
            raise ValueError("No T1 images found in extracted files")

        # Step 4: Match images with demographics
        self.logger.info("Step 4: Matching images with demographics...")
        matched_data = self.match_images_with_demographics(t1_images, demographics_df)

        if len(matched_data) == 0:
            self.logger.error("No matching subjects found between images and demographics")
            # Provide more detailed error information
            sample_t1_ids = list(t1_images.keys())[:10]
            sample_excel_ids = demographics_df[self.config['ixi']['id_column']].head(10).tolist()
            self.logger.error(f"Sample T1 IDs: {sample_t1_ids}")
            self.logger.error(f"Sample Excel IDs: {sample_excel_ids}")
            self.logger.error(f"T1 ID types: {[type(x) for x in sample_t1_ids]}")
            self.logger.error(f"Excel ID types: {[type(x) for x in sample_excel_ids]}")
            raise ValueError("No matching subjects found between images and demographics")
        
        # Step 5: Process and save dataset
        self.logger.info("Step 5: Processing and saving dataset...")
        processed_metadata = self.process_and_save_dataset(matched_data)

        # Step 6: Save metadata
        self.logger.info("Step 6: Saving metadata...")
        metadata_df = self.save_metadata(processed_metadata)
        
        # Step 7: Print statistics
        self._print_statistics(metadata_df)

        self.logger.info("✅ IXI data processing pipeline completed successfully")
        return metadata_df


    def _print_statistics(self, metadata_df):
        self.logger.info("\n" + "="*50)
        self.logger.info("IXI Dataset Statistics")
        self.logger.info("="*50)

        total_subjects = len(metadata_df)

        self.logger.info(f"Total subjects: {total_subjects}")
        for split in ["train", "val", "test"]:
            split_data = metadata_df[metadata_df["split"]==split]
            if len(split_data)>0:
                ages = split_data['age'].values
                self.logger.info(
                    f"{split.upper()}: {len(split_data)} subjects | "
                    f"Age: {np.mean(ages):.1f} \u00B1 {np.std(ages):.1f} | "
                    f"Ranges: {np.min(ages):.1f} - {np.max(ages):.1f}"
                )

        if 'gender' in metadata_df.columns:
            gender_counts = metadata_df['gender'].value_counts()
            self.logger.info(f"Gender distribution: {dict(gender_counts)}")

        self.logger.info("="*50)

