import torchvision.transforms as transforms
from scipy.ndimage import rotate
import numpy as np
import torch 

class MRITransform:
    """Custom MRI data augmentation transforms"""
    
    @staticmethod
    def random_rotation(volume, max_angle=15):
        """Apply random rotation to 3D volume"""
        angles = [
            np.random.uniform(-max_angle, max_angle),
            np.random.uniform(-max_angle, max_angle), 
            np.random.uniform(-max_angle, max_angle)
        ]
        
        # Rotate around each axis
        volume = rotate(volume, angles[0], axes=(1, 2), reshape=False, order=1)
        volume = rotate(volume, angles[1], axes=(0, 2), reshape=False, order=1)
        volume = rotate(volume, angles[2], axes=(0, 1), reshape=False, order=1)
        
        return volume
    
    @staticmethod
    def random_flip(volume):
        """Apply random flips"""
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=1)  # Flip left-right
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=2)  # Flip anterior-posterior
            
        return volume
    
    @staticmethod
    def add_gaussian_noise(volume, mean=0, std=0.01):
        """Add Gaussian noise"""
        noise = np.random.normal(mean, std, volume.shape)
        volume = volume + noise
        return np.clip(volume, 0, 1)
    
    def __call__(self, volume):
        # Convert torch tensor to numpy for processing
        if torch.is_tensor(volume):
            volume = volume.numpy()
        
        # Apply augmentations
        volume = self.random_rotation(volume)
        volume = self.random_flip(volume)
        volume = self.add_gaussian_noise(volume)
        
        return torch.from_numpy(volume).float()

# Create transform pipelines
train_transform = transforms.Compose([
    MRITransform()
])

val_transform = None  # No augmentation for validation/test