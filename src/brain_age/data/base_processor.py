import os 
import numpy as np
import logging 
# import nibable as nib
from scipy.ndimage import zoom


try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
    print("✅ nibabel imported successfully")
except ImportError as e:
    NIBABEL_AVAILABLE = False
    print(f"❌ nibabel import failed: {e}")
    print("Please install nibabel: pip install nibabel")

class BaseDataProcessor:
    def __init__(self, target_shape=(160,192,160)):
        self.target_shape = target_shape
        self.logger = logging.getLogger(__name__)

    def load_nifti_file(self, file_path):
        try:
            img = nib.load(file_path)
            data = img.get_fdata()
            affine = img.affine
            header = img.header
            return data, affine, header
        except Exception as e:
            self.logger.error(f"Error loading {file_path}: {e}")
    
    def normalize_intensity(self, data):
        mask = data>0
        if not np.any(mask):
            return data
        
        brain_data = data[mask]
        p1 = np.percentile(brain_data, 1)
        p99 = np.percentile(brain_data, 99)

        data = np.clip(data, p1, p99)
        data = (data - p1)/(p99 - p1 + 1e-8)

        return data
    
    def resize_volume(self, data, target_shape):
        # Resize volume to target shape
        if data.shape == target_shape:
            return data
        
        zoom_factors = [
            target_shape[0]/data.shape[0],
            target_shape[1]/data.shape[1],
            target_shape[2]/data.shape[2],
        ]

        resized_data = zoom(data, zoom_factors, order=1)
        return resized_data
    
    def preprocess_mri(self, data):
        # base preprocessing pipline
        data = self.normalize_intensity(data)
        data = self.resize_volume(data, self.target_shape)
        # add channel dimension
        data = np.expand_dims(data, axis=0)
        return data


