import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from timm import create_model
from datasets.isic import get_isic
from crp.attribution import CondAttribution
from crp.helper import load_maximization, get_layer_names
from zennit.core import Composite
from datasets.isic import get_transform, get_loader
from datasets.isic import ISICDataset
from datasets.wb_data import WaterBirdsDataset
from datasets.celeb import CelebADataset
from datasets.knee_data import KneeDataset
from datasets.pos_dataset import FilteredDatasetPair
from models.timm_resnet import get_resnet18, get_resnet50_timm
from models.timm_resnet import forward_block3_, forward_block2_, forward_block1_, forward_block0_
from models.utils import evaluate, get_y_p
import sys
import numpy as np
import tqdm
from functools import partial
import pandas as pd
import pickle
from torch.utils.data import Subset
from torch.utils.data import ConcatDataset
from utils.helper import load_config, get_layer_names_model, InspectionLayer
import copy
import torch.nn.functional as F
import random
import argparse
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from collections import defaultdict

parser = argparse.ArgumentParser(description="Train model on ISIC data")
parser.add_argument("--alpha", type=float, default=1.0)
parser.add_argument("--dataset", type=str, choices=['isic', 'wb', 'celeb', 'knee'], required=True, help="Dataset to use: isic, wb, celeb, knee")
parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the checkpoint model")
parser.add_argument("--positive_path", type=str, required=True, help="Path to the positive samples")
parser.add_argument("--seed", type=int, default=6789)

args = parser.parse_args()


def set_seed(seed):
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

# Create filtered dataset pair
dataset_pair = FilteredDatasetPair(
    base_path= args.positive_path,
    org_folder="org",
    mask_folder="spu_masks",
    transform=train_transform,
)
filtered_dataset, filtered_mask_dataset = dataset_pair.get_filtered_datasets()
selected_loader = DataLoader(filtered_dataset, batch_size=50, shuffle=False)
mask_loader = DataLoader(filtered_mask_dataset, batch_size=50, shuffle=False)


# Group indices by class
class_indices = defaultdict(list)
for idx, label in enumerate(trainset.y_array):
    class_indices[label].append(idx)
num_classes = len(class_indices)
num_samples_per_class = 200
sampled_indices = []
for label, indices in class_indices.items():
    sampled_indices.extend(np.random.choice(indices, size=num_samples_per_class, replace=False))
subset_trainset = Subset(trainset, sampled_indices)


loader_kwargs = {'batch_size': 64, 'num_workers': 4, 'pin_memory': True}
train_loader = get_loader(subset_trainset, train=True, sampler=None, **loader_kwargs)
test_loader = get_loader(testset, train=False, sampler= None, **loader_kwargs)
val_loader = get_loader(valset, train=False, sampler= None, **loader_kwargs)
get_yp_func = partial(get_y_p, n_places=trainset.n_places)

# Model
num_classes = testset.n_classes
model = get_resnet50_timm(ckpt_path=args.ckpt_path, pretrained=False, n_class=2)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = model.to(device)
# Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=1e-4
)

# Initial weights
initial_weights = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}

# Initialize LRP components
attribution = CondAttribution(model, no_param_grad=False) # overwrite_data_grad=False
grad_composite = Composite()
layer_names = get_layer_names(model, [InspectionLayer, nn.Linear])
layer_name = layer_names[-1]
# Evaluate baseline model
accuracy = evaluate(model, test_loader, get_yp_func)
print("Baseline: ",accuracy)


best_acc = 0.6  # Track the best accuracy
save_path = f"./models/penalty_models/{args.dataset}.pt"

# Training loop
for epoch in range(35):  # Number of epochs
    model.train()
    running_loss = 0.0
    running_ce_losss = 0.0
    running_sim_loss = 0.0
    running_reg_loss = 0.0
    for x, y, g, p, n in train_loader:
        x = x.to(device).requires_grad_()
        y = y.to(device)
        p = p.to(device)

        # Initialize variables to accumulate the sum and count
        if epoch < 20:
            lower_gradient1_sum = None
            total_samples = 0
            for (x_s, y_s, names), (imgs, y_img, filenames) in zip(selected_loader, mask_loader):
                x_s = x_s.to(device).requires_grad_()
                y_s = y_s.to(device)
                imgs = imgs.to(device).requires_grad_()
                y_img = y_img.to(device)

                outputs_s = model(x_s)
                attr = attribution(x_s,
                                   [{'y': y_s}],
                                   grad_composite,
                                   record_layer=layer_names,
                                   #start_layer=c,
                                   init_rel=lambda act: act.clamp(min=0))
                lower_gradient = attr.relevances[layer_name]
                lower_activation = attr.activations[layer_name]
                forward_activation = forward_block3_(model, x_s)
                outputs1 = model(imgs) ### mask imgs
                attr1 = attribution(imgs,
                                   [{'y': y_img}],  # Replace 206 with the desired neuron index
                                   grad_composite,
                                   record_layer=layer_names,
                                   #start_layer=layer_name,
                                   init_rel=lambda act: act.clamp(min=0))
                lower_gradient1 = attr1.relevances[layer_name]
                lower_activation1 = attr1.activations[layer_name]
                lower_relevance1 = lower_gradient1 * lower_activation1
                lower_gradient1 = torch.relu(lower_relevance1)
                # Sum over non-batch dimensions
                batch_sum = lower_gradient1.sum(dim=0)  # Sum over the batch dimension
                # Accumulate the sum
                if lower_gradient1_sum is None:
                    lower_gradient1_sum = batch_sum.clone()  # Initialize with the first batch
                else:
                    lower_gradient1_sum += batch_sum
                # Keep track of the total number of samples
                total_samples += lower_gradient1.size(0)


                selected_loss = (forward_activation * lower_gradient1).abs().sum()
            # Compute the relevant vector average
            lower_gradient1_avg = lower_gradient1_sum / total_samples

            outputs = model(x)
            loss = criterion(outputs, y)

            x_filtered = x
            x_filtered = x_filtered.clone().detach().requires_grad_()
            y_filtered = y
            outputs = model(x_filtered)
            if x_filtered.size(0) > 0:
                attr_main = attribution(x_filtered,
                           [{'y': y_filtered}],
                           grad_composite,
                           record_layer=layer_names,
                           #start_layer=layer_name,
                       init_rel=lambda act: act.clamp(min=0))
            forward_activation_x = forward_block3_(model, x_filtered)
            selected_loss_x = (forward_activation_x * lower_gradient1_avg).abs().sum()

            total_loss = loss + args.alpha * (selected_loss+selected_loss_x)
            optimizer.zero_grad()
            total_loss.backward()

            optimizer.step()
            running_loss += total_loss.item()
            running_ce_losss += loss.item()
            running_reg_loss += selected_loss.item()
            del lower_gradient1_avg
            del lower_gradient1_sum
            torch.cuda.empty_cache() 
        else:
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss = loss
            selected_loss = torch.tensor(0.0, device=device)
            optimizer.zero_grad()
            total_loss.backward()

            optimizer.step()
            running_loss += total_loss.item()
            running_ce_losss += loss.item()
            running_reg_loss += selected_loss.item()

    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}, CE Loss: {running_ce_losss/len(train_loader)}, LRP Loss: {running_reg_loss/len(train_loader)}')
    val_accuracy = evaluate(model, val_loader, get_yp_func)
    print(f"Validation performance: {val_accuracy}")
    accuracy = evaluate(model, test_loader, get_yp_func)
    print(f'Test performance: {accuracy}')
    # Save best model
    if val_accuracy['worst_accuracy'] > best_acc:
        best_acc = val_accuracy['worst_accuracy']
        save_WGA = f"{save_path.rstrip('.pt')}_alpha{args.alpha}.pt"
        torch.save(model.state_dict(), save_WGA)


print('Training complete') 
