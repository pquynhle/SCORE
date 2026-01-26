import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import torchvision.models as models
from timm import create_model
from datasets.isic import get_isic
from datasets.wb_data import get_transform, get_loader
from datasets.wb_data import WaterBirdsDataset
from datasets.isic import ISICDataset
from datasets.celeb import CelebADataset
from datasets.knee_data import KneeDataset
from models.timm_resnet import get_resnet18, get_resnet50_timm
from models.utils import evaluate, get_y_p
import sys
import numpy as np
import tqdm
from functools import partial
import random
from collections import defaultdict
from torch.utils.data import Subset, WeightedRandomSampler
import argparse

# Add dataset choices to argparse
parser = argparse.ArgumentParser(description="Train model on selected dataset")
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--dataset", type=str, choices=['isic', 'wb', 'celeb', 'knee'], required=True, help="Dataset to use: isic, wb, celeb, knee")
parser.add_argument("--balance", type=str, choices=['', 'downsample', 'upsample', 'weighted'], default='',
                    help="Class balancing method: downsample, upsample, or weighted sampling")
parser.add_argument("--arch", type=str, choices=['resnet18', 'resnet50', 'vit_base_patch16_224'], default='resnet50')
args = parser.parse_args()
args.device = (torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))

args.seed = 23578


def set_seed(seed=555):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# Set random seed at the very start
set_seed(args.seed)

def get_balanced_train_loader(trainset, balance='', batch_size=64, num_workers=4, pin_memory=True):
    """
    Returns a train_loader with balanced classes according to the specified method.

    Args:
        trainset: PyTorch dataset object.
        balance: '', 'downsample', 'upsample', or 'weighted'.
            '' means no balancing, use the original trainset.
        batch_size: Batch size for DataLoader.
        num_workers: Number of workers for DataLoader.
        pin_memory: Pin memory for DataLoader.

    Returns:
        train_loader: DataLoader object.
    """

    if balance == '':
        # No balancing, use the original trainset
        train_loader = get_loader(trainset, train=True, sampler = None, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
        return train_loader

    targets = [trainset[i][1] for i in range(len(trainset))]
    targets = np.array(targets)
    classes, counts = np.unique(targets, return_counts=True)
    min_count = counts.min()
    max_count = counts.max()

    if balance == 'downsample':
        class_indices = defaultdict(list)
        for idx, label in enumerate(targets):
            class_indices[label].append(idx)
        balanced_indices = []
        for label in classes:
            indices = class_indices[label]
            selected = np.random.choice(indices, min_count, replace=False)
            balanced_indices.extend(selected)
        balanced_trainset = Subset(trainset, balanced_indices)
        train_loader = get_loader(balanced_trainset, train=True, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)

    elif balance == 'upsample':
        class_indices = defaultdict(list)
        for idx, label in enumerate(targets):
            class_indices[label].append(idx)
        balanced_indices = []
        for label in classes:
            indices = class_indices[label]
            selected = np.random.choice(indices, max_count, replace=True)
            balanced_indices.extend(selected)
        balanced_trainset = Subset(trainset, balanced_indices)
        train_loader = get_loader(balanced_trainset, train=True, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)

    elif balance == 'weighted':
        class_sample_count = np.array([np.sum(targets == t) for t in np.unique(targets)])
        weight = 1. / class_sample_count
        samples_weight = np.array([weight[t] for t in targets])
        samples_weight = torch.from_numpy(samples_weight).float()
        sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)
        train_loader = get_loader(trainset, train=True, sampler=sampler, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)

    else:
        raise ValueError(f"Unknown balance argument: {balance}")

    return train_loader

# Dataset dictionary
DATASET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="train", transform=train_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="train", transform=train_transform),
    'celeb': lambda: CelebADataset(basedir='./data', split="train", transform=train_transform),
    'knee': lambda: KneeDataset(basedir='./data/knee_data', split="train", transform=train_transform)
}

VALSET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="val", transform=test_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="val", transform=test_transform),
    'celeb': lambda: CelebADataset(basedir='./data', split="val", transform=test_transform),
    'knee': lambda: KneeDataset(basedir='./data/knee_data', split="train", transform=train_transform)
}

TESTSET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="test", transform=test_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="test", transform=test_transform),
    'celeb': lambda: CelebADataset(basedir='./data', split="test", transform=test_transform),
    'knee': lambda: KneeDataset(basedir='./data/knee_data', split="test", transform=train_transform)
}
# Data
target_resolution = (224, 224)
train_transform = get_transform(target_resolution=target_resolution, train=True, augment_data=True)
test_transform = get_transform(target_resolution=target_resolution, train=False, augment_data=False)

trainset = DATASET_DICT[args.dataset]()
testset = TESTSET_DICT[args.dataset]()
valset = VALSET_DICT[args.dataset]()


loader_kwargs = {'batch_size': 32, 'num_workers': 4, 'pin_memory': True}

train_loader = get_balanced_train_loader(trainset, balance=args.balance, **loader_kwargs)
test_loader = get_loader(testset, train=False, sampler = None, **loader_kwargs)
get_yp_func = partial(get_y_p, n_places=trainset.n_places)

# Model
num_classes = testset.n_classes

# Initialize model
if args.arch == 'resnet18':
    model = get_resnet18(pretrained=True, n_class=num_classes)
elif args.arch == 'resnet50':
    model = get_resnet50_timm(pretrained=True, n_class=num_classes)
elif args.arch == 'vit_base_patch16_224':
    model = models.vit_b_16(pretrained=True)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
else:
    raise ValueError(f"Unknown architecture: {args.arch}")

device = args.device

model = model.to(device)
# Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=1e-4
)

best_acc = 0.0  # Track the best accuracy
save_path = f"./models/baseline_models/{args.dataset}_{args.arch}_lr{args.lr}_{args.balance}.pt"
# Training loop
for epoch in range(100):  # Number of epochs
    model.train()
    running_loss = 0.0
    for x, y, g, p, n in train_loader:
        x = x.to(device).requires_grad_()
        y = y.to(device)
        p = p.to(device)
        outputs = model(x)
        loss = criterion(outputs, y)
        total_loss = loss
        optimizer.zero_grad()
        total_loss.backward()

        optimizer.step()
        running_loss += total_loss.item()
    print(f'Epoch {epoch+1}, CE Loss: {running_loss/len(train_loader)}')

    accuracy = evaluate(model, valset, get_yp_func)
    print(accuracy)
    # Save best model
    if accuracy['mean_accuracy'] > best_acc:
        best_acc = accuracy['mean_accuracy']
        torch.save(model.state_dict(), save_path)

print('Training complete') 

