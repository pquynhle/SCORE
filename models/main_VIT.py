import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from timm import create_model
from datasets.isic import get_isic
from crp.attribution import CondAttribution
from zennit.composites import LayerMapComposite
import zennit.rules as z_rules
from crp.concepts import ChannelConcept
from crp.helper import load_maximization, get_layer_names
from zennit.core import Composite
from datasets.isic import get_transform, get_loader
from datasets.isic import ISICDataset
from datasets.knee_data import KneeDataset
from datasets.wb_data import WaterBirdsDataset
from datasets.pos_dataset import FilteredDatasetPair
from models.utils import evaluate, get_y_p
import numpy as np
from functools import partial
from torch.utils.data import Subset
from torch.utils.data import ConcatDataset

import random
import argparse
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from collections import defaultdict

parser = argparse.ArgumentParser(description="Train model on ISIC data")
parser.add_argument("--alpha", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--dataset", type=str, choices=['isic', 'wb', 'celeb', 'knee'], required=True, help="Dataset to use: isic, wb, celeb, knee")
parser.add_argument("--positive_path", type=str, default='./positive_samples/wb100/', help="Path to positive samples")
args = parser.parse_args()


def set_seed(seed=555):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seed(42)

def get_embed(m, x):
    if len(x.shape) < 4:
        x = x.unsqueeze(0)
    b, c, fh, fw = x.shape
    # Patch embedding
    x = m.conv_proj(x)
    x = x.flatten(2).transpose(1, 2)
    if hasattr(m, 'class_token'):
        x = torch.cat((m.class_token.expand(b, -1, -1), x), dim=1)

    if hasattr(m, 'pos_embed'):
        x = x + m.pos_embed

    # Encoder layers 0–10
    for i in range(11):
        x = m.encoder.layers.__getattr__(f"encoder_layer_{i}")(x)
    # ----- Layer 11 manual -----
    layer = m.encoder.layers.encoder_layer_11
    # LN1
    x_norm = layer.ln_1(x)
    # Attention
    attn_out, _ = layer.self_attention(x_norm, x_norm, x_norm)
    x = x + attn_out
    # LN2
    x_norm = layer.ln_2(x)
    # MLP
    mlp = layer.mlp
    x0 = mlp[0](x_norm)
    x1 = mlp[1](x0)
    x2 = mlp[2](x1)
    x3 = mlp[3](x2) 
    # Residual
    x = x + x3
    return x3   # embedding of encoder_layer_11.mlp[3]


# Dataset dictionary
DATASET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="train", transform=train_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="train", transform=train_transform),
    'knee': lambda: KneeDataset(basedir='./data/knee_data', split="train", transform=train_transform)
}

VALSET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="val", transform=test_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="val", transform=test_transform),
    'knee': lambda: KneeDataset(basedir='./data/knee_data', split="train", transform=train_transform)
}

TESTSET_DICT = {
    'isic': lambda: ISICDataset(basedir='./data/isic/multi_groups', split="test", transform=test_transform),
    'wb': lambda: WaterBirdsDataset(basedir='./data/waterbird_100', split="test", transform=test_transform),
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


loader_kwargs = {'batch_size': 32, 'num_workers': 4, 'pin_memory': True}
train_loader = get_loader(subset_trainset, train=True, sampler=None, **loader_kwargs)
test_loader = get_loader(testset, train=False, sampler= None, **loader_kwargs)
get_yp_func = partial(get_y_p, n_places=trainset.n_places)


num_classes = testset.n_classes
# Initialize model
ckpt_path = ''
model = models.vit_b_16(pretrained=True)
model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
# load the pre-trained model
model.load_state_dict(torch.load(ckpt_path))
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = model.to(device)

# Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.parameters(),  # parameters to update
    lr=0.001,             # learning rate
    weight_decay=1e-4    # optional: L2 regularization
)
#optimizer = optim.SGD(
#    model.parameters(),  # parameters to update
#    lr=0.001,             # learning rate
#    momentum=0.9,        # optional: helps speed up convergence
#    weight_decay=1e-4    # optional: L2 regularization
#)

# Initialize LRP components
attribution = CondAttribution(model, no_param_grad=False) # overwrite_data_grad=False
grad_composite = Composite()
layer_names = get_layer_names(model, [torch.nn.Linear]) #[torch.nn.Conv2d, torch.nn.Linear]
print(layer_names)
layer_name = layer_names[-2]
#print(layer_names)
#zennit_comp = LayerMapComposite([
#    (torch.nn.Conv2d, z_rules.Gamma(conv_gamma)),
#    (torch.nn.Linear, z_rules.Gamma(lin_gamma)),
#])
#
## Register the composite rules with the model
#zennit_comp.register(model)


# Evaluate baseline model
accuracy = evaluate(model, test_loader, get_yp_func)
print(accuracy)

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
        if epoch < 20:
            lower_gradient1_sum = None
            total_samples = 0
            outputs = model(x)
            loss = criterion(outputs, y)

            for (x_s, y_s, names), (imgs, y_img, filenames) in zip(selected_loader, mask_loader):
                x_s = x_s.to(device).requires_grad_()
                imgs = imgs.to(device).requires_grad_()
                y_s = y_s.to(device)
                y_img = y_img.to(device)

                outputs_s = model(x_s)
                attr = attribution(x_s,
                                   [{'y': y_s}],
                                   grad_composite,
                                   record_layer=layer_names[-2:],
                                   #start_layer=layer_name,
                                   init_rel=lambda act: act.clamp(min=0))
                lower_gradient = attr.relevances[layer_name]
                lower_activation = attr.activations[layer_name]
                forward_activation = get_embed(model, x_s)


                outputs1 = model(imgs) ### mask imgs
                attr1 = attribution(imgs,
                                   [{'y': y_img}], 
                                   grad_composite,
                                   record_layer=layer_names,
                                   #start_layer=layer_name,
                                   init_rel=lambda act: act.clamp(min=0))
                lower_gradient1 = attr1.relevances[layer_name]
                lower_activation1 = attr1.activations[layer_name]

                lower_relevance1 = lower_gradient1 * lower_activation1
                lower_gradient1 = torch.relu(lower_relevance1)

                batch_sum = lower_gradient1.sum(dim=0)  # Sum over the batch dimension
                # Accumulate the sum
                if lower_gradient1_sum is None:
                    lower_gradient1_sum = batch_sum.clone()  # Initialize with the first batch
                else:
                    lower_gradient1_sum += batch_sum
                # Keep track of the total number of samples
                total_samples += lower_gradient1.size(0)
                selected_loss = (forward_activation * lower_gradient1).abs().sum()
            lower_gradient1_avg = lower_gradient1_sum / total_samples

            outputs = model(x)
            loss = criterion(outputs, y)
            x_filtered = x  # Select only the samples where y == 0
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
            forward_activation_x = get_embed(model, x_filtered)
            selected_loss_x = (forward_activation_x * lower_gradient1_avg).abs().sum()
            total_loss = loss + args.alpha * (selected_loss+selected_loss_x) #+ (outputs ** 2).mean()# + args.alpha * selected_con_loss.abs()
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
            total_loss = loss #+ (outputs ** 2).mean()
            selected_loss = torch.tensor(0.0, device=device)
            optimizer.zero_grad()
            total_loss.backward()

            optimizer.step()
            running_loss += total_loss.item()
            running_ce_losss += loss.item()
            running_reg_loss += selected_loss.item()
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}, CE Loss: {running_ce_losss/len(train_loader)}, LRP Loss: {running_reg_loss/len(train_loader)}')

    accuracy = evaluate(model, test_loader, get_yp_func)
    print(accuracy)

print('Training complete')