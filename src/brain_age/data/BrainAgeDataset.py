import torch 
import numpy as np
from torch.utils.data import Dataset


class IXIBrainAgeDataset(Dataset):
    def __init__(self, metadata_df, split='train', transform=None):
        """
        PyTorch Dataset for IXI Brain Age Prediction
        
        Args:
            metadata_df: DataFrame with dataset metadata
            split: 'train', 'val', or 'test'
            transform: Optional transforms
        """
        self.metadata = metadata_df[metadata_df['split'] == split].reset_index(drop=True)
        self.transform = transform
        self.split = split
        
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        subject_info = self.metadata.iloc[idx]
        
        # Load .npy file
        data = np.load(subject_info['npy_path'])
        age = subject_info['age']
        
        # Convert to torch tensors
        data = torch.from_numpy(data).float()
        age = torch.tensor(age, dtype=torch.float32)
        
        # Apply transforms if any
        if self.transform:
            data = self.transform(data)
        
        return data, age
    
    def get_age_statistics(self):
        """Get age statistics for the split"""
        ages = self.metadata['age'].values
        return {
            'mean': np.mean(ages),
            'std': np.std(ages),
            'min': np.min(ages),
            'max': np.max(ages),
            'count': len(ages)
        }