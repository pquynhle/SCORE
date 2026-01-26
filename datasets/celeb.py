import os
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision import datasets, transforms

transforms_ = {
    'train': [
        transforms.RandomResizedCrop(
                256,
                scale=(0.7, 1.0),
                ratio=(0.75, 1.3333333333333333),
                interpolation=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ],

    'test': [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
}


def get_celeb(data_path, split="train", preprocessing=True):
    if split == "train":
        transform = transforms_['train']
    #elif split == 'positive':
    #    transform = transforms_['train']
    else:
        transform = transforms_['test']
    if not preprocessing:
        transform = transforms.Compose([t for t in transform if not isinstance(t, transforms.Normalize)])
    else:
        transform = transforms.Compose(transform)
    return CelebADataset(data_path, name='celebA', split = "train", transform=transform)

class CelebADataset(Dataset):
    """
    CelebA dataset (already cropped and centered).
    NOTE: metadata_df is one-indexed.
    """
    def __init__(self, basedir, name='celebA', split='train', transform=None, conflict_pct=5):
        try:
            split_i = ["train", "val", "test"].index(split)
        except ValueError:
            raise(f"Unknown split {split}")
        self.name = name
        self.transform = transform
        self.root = basedir
        self.split_dict = {
            "train": 0,
            "val": 1,
            "test": 2,
        }

        self.header_dir = os.path.join(basedir, self.name)
        self.data_dir = os.path.join(self.header_dir, "celeba", "img_align_celeba")
        print(f"Reading '{os.path.join(self.header_dir, 'metadata_blonde_validation.csv')}'")
        attrs_df = pd.read_csv(os.path.join(self.header_dir, 'metadata_blonde_validation.csv'))
        self.attrs_df = attrs_df[attrs_df["split"] == split_i]
        self.filename_array = self.attrs_df["image_id"].values
        #self.split_array = self.attrs_df["split"].values

        self.attrs_df = self.attrs_df[["image_id", "Male", "Blond_Hair", 'split']]
        self.attrs_df = self.attrs_df.replace(-1,0)


        self.y_array = self.attrs_df['Blond_Hair'].values
        self.p_array = self.attrs_df['Male'].values

        self.confounder_array = self.attrs_df['Male'].values
        self.n_classes = np.unique(self.y_array).size
        self.n_places = np.unique(self.confounder_array).size
        self.group_array = (self.y_array * self.n_places + self.confounder_array).astype('int')
        self.n_groups = self.n_classes * self.n_places
        self.group_counts = (
                torch.arange(self.n_groups).unsqueeze(1) == torch.from_numpy(self.group_array)).sum(1).float()
        self.y_counts = (
                torch.arange(self.n_classes).unsqueeze(1) == torch.from_numpy(self.y_array)).sum(1).float()
        self.p_counts = (
                torch.arange(self.n_places).unsqueeze(1) == torch.from_numpy(self.p_array)).sum(1).float()
        self.n_places = np.unique(self.confounder_array).size
        self.group_array = (self.y_array * self.n_places + self.confounder_array).astype('int')

        self.filename_array = self.attrs_df["image_id"].values

        self.targets = torch.tensor(self.y_array)
        self.split_array = self.attrs_df['split'].values
        self.preprocessing = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.y_array)


    def __getitem__(self, idx):
        y = self.y_array[idx]
        g = self.group_array[idx]
        p = self.confounder_array[idx]

        img_path = os.path.join(self.data_dir, self.filename_array[idx])
        img = Image.open(img_path).convert('RGB')
        # img = read_image(img_path)
        # img = img.float() / 255.
        #print(img)
        if self.transform:
            img = self.transform(img)
        return img, y#, g, p, idx


def get_transform(target_resolution, train, augment_data):
    scale = 256.0 / 224.0

    if (not train) or (not augment_data):
        # Resizes the image to a slightly larger square then crops the center.
        transform = transforms.Compose([
            transforms.Resize((int(target_resolution[0]*scale), int(target_resolution[1]*scale))),
            transforms.CenterCrop(target_resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(
                target_resolution,
                scale=(0.7, 1.0),
                ratio=(0.75, 1.3333333333333333),
                interpolation=2),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transform


def get_loader(data, train, sampler, **kwargs):
    if not train: # Validation or testing
        shuffle = False
        sampler = sampler
    else: # Training
        sampler = sampler
        if sampler is not None:
            shuffle = False
        else:
            shuffle = True
    print('data len: ',len(data))
    loader = DataLoader(
        data,
        shuffle=shuffle,
        sampler=sampler,
        **kwargs)
    return loader


def log_data(logger, train_data, test_data, val_data=None, get_yp_func=None):
    logger.write(f'Training Data (total {len(train_data)})\n')
    for group_idx in range(train_data.n_groups):
        y_idx, p_idx = get_yp_func(group_idx)
        logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {train_data.group_counts[group_idx]:.0f}\n')
    logger.write(f'Test Data (total {len(test_data)})\n')
    for group_idx in range(test_data.n_groups):
        y_idx, p_idx = get_yp_func(group_idx)
        logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {test_data.group_counts[group_idx]:.0f}\n')
    if val_data is not None:
        logger.write(f'Validation Data (total {len(val_data)})\n')
        for group_idx in range(val_data.n_groups):
            y_idx, p_idx = get_yp_func(group_idx)
            logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {val_data.group_counts[group_idx]:.0f}\n')
