import os

import pandas as pd
import torch

from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class CustomImageDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.transform = transform
        self.image_filenames = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder_path, self.image_filenames[idx])
        image = Image.open(img_path).convert("RGB")  # Ensure images are in RGB format

        # Extract class label from the filename
        if '_0' in self.image_filenames[idx]:
            label = 0
        elif '_1' in self.image_filenames[idx]:
            label = 1
        else:
            raise ValueError(f"Filename {self.image_filenames[idx]} does not contain '_0' or '_1' to indicate class.")

        if self.transform:
            image = self.transform(image)

        return image, label, self.image_filenames[idx]  # Return the image, class label, and filename

class FilteredDatasetPair:
    def __init__(
        self,
        base_path: str,
        org_folder: str = "org",
        mask_folder: str = "masks",
        transform=None,
    ):
        self.base_path = base_path
        self.transform = transform
        self.org_path = os.path.join(base_path, org_folder)
        self.mask_path = os.path.join(base_path, mask_folder)

    def get_filtered_datasets(self):
        """
        Returns
        -------
        tuple
            A tuple containing (filtered_dataset, filtered_mask_dataset),
            both of type CustomImageDataset with filtered filenames.
        """
        cluster_filenames = [
            f
            for f in os.listdir(self.mask_path)
            if os.path.isfile(os.path.join(self.mask_path, f))
            and f != ".DS_Store"
        ]

        common_filenames = sorted(cluster_filenames)
        filtered_dataset = CustomImageDataset(
            folder_path=self.org_path, transform=self.transform
        )
        filtered_dataset.image_filenames = common_filenames
        filtered_mask_dataset = CustomImageDataset(
            folder_path=self.mask_path, transform=self.transform
        )
        filtered_mask_dataset.image_filenames = common_filenames

        return filtered_dataset, filtered_mask_dataset