import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import pandas as pd

class SkinLesionDataset(Dataset):
    """
    Custom Dataset for skin lesion images and clinical data.
    """
    def __init__(self, dataframe, transform=None, clinical_features=None):
        """
        Args:
            dataframe (pd.DataFrame): DataFrame containing image paths and clinical data.
                                      Must have 'full_image_path' and 'diagnosis' columns.
            transform (callable, optional): Optional transform to be applied on an image.
            clinical_features (list): List of column names in the dataframe that represent
                                      clinical features to be used.
        """
        self.df = dataframe
        self.transform = transform
        self.clinical_features = clinical_features
        
        # Map diagnosis strings to numerical labels
        self.diagnosis_to_idx = {
            'BCC': 0, 'MEL': 1, 'NV': 2, 'SCC': 3, 'ACK': 4, 'SEK': 5, 'NEV': 2 # Map NEV to NV
        }
        # Ensure all diagnoses in the dataframe are mapped
        self.df['diagnosis_idx'] = self.df['diagnosis'].map(self.diagnosis_to_idx)
        
        # Filter out rows where diagnosis could not be mapped (if any unhandled diagnoses exist)
        self.df = self.df.dropna(subset=['diagnosis_idx']).reset_index(drop=True)
        self.df['diagnosis_idx'] = self.df['diagnosis_idx'].astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = self.df.loc[idx, 'full_image_path']
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # Extract clinical data and convert to a PyTorch tensor
        clinical_data = self.df.loc[idx, self.clinical_features].values.astype(np.float32)
        clinical_data = torch.tensor(clinical_data, dtype=torch.float32)

        label = torch.tensor(self.df.loc[idx, 'diagnosis_idx'], dtype=torch.long)

        return image, clinical_data, label

def get_transforms():
    """
    Returns image transformations for training and validation.
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform