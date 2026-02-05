"""
Extract LRP masks for spurious correlation detection.

This module extracts Layer-wise Relevance Propagation (LRP) masks
for identifying spurious features in deep learning models.
"""

import argparse
import os
from functools import partial

import numpy as np
import torch
from safetensors import safe_open
from zennit.composites import EpsilonPlus

from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from zennit.core import Composite
from crp.helper import load_maximization, get_layer_names
from crp.visualization import FeatureVisualization
from utils.lrp_canonizers import ResNetCanonizer
from zennit.composites import EpsilonPlusFlat, EpsilonPlus
from utils.helper import get_layer_names_model, InspectionLayer
from datasets import get_dataset
from models import get_canonizer, get_fn_model_loader
from detection.plotting.utils import vis_opaque_img_border
# Add argument parsing
parser = argparse.ArgumentParser(description="Process cluster samples.")
parser.add_argument("--n_ref_start", type=int, default=0, help="Start index for reference images")
parser.add_argument("--save_dir", type=str, required=True, help="Directory to save output masks")
args = parser.parse_args()

ckpt_path = ''
#neurons = torch.tensor([int(0)])
save_dir = args.save_dir
# Load cluster 0 images from CSV file
cluster_label = None
#cluster_filenames = get_cluster_filenames(save_dir, neuron_idx, cluster_label)

model_name = 'resnet50_timm'
dataset_name = 'isic'
SPLIT = "train"
fv_name = f"crp_files/{model_name}_{dataset_name}_{SPLIT}"
batch_size = 100
n_refimgs = 10
n_ref_start = args.n_ref_start
n_ref_end = n_ref_start + 100
mode = "activation"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
dataset = get_dataset(dataset_name)(data_path='', preprocessing=False, split=SPLIT)
model = get_fn_model_loader(model_name)(n_class=2, ckpt_path=ckpt_path).to(device)
model.eval()
canonizers = [ResNetCanonizer()]
composite = EpsilonPlus(canonizers=canonizers)
cc = ChannelConcept()
grad_composite = Composite()

layer_names = get_layer_names(model, [InspectionLayer, torch.nn.Linear])
layer_map = {layer: cc for layer in layer_names}
layer_name='fc'
attribution = CondAttribution(model)

fv = FeatureVisualization(attribution, dataset, layer_map, preprocess_fn=dataset.preprocessing,
                          path=fv_name, max_target="max", abs_norm=False)

if not os.listdir(fv.RelMax.PATH):
    fv.run(composite, 0, len(dataset), batch_size=batch_size)
d_c_sorted, a, rf_c_sorted = load_maximization(fv.ActMax.PATH, layer_name)

tensors = {}
path = f"results/global_features/{dataset_name}/{model_name}"

with safe_open(f"{path}/latent_features_{layer_name}_{SPLIT}.safetensors", framework="pt", device="cpu") as f:
    for key in f.keys():
        tensors[key] = f.get_tensor(key)
embeddings = tensors["cond_rel"][:, n_ref_start: n_ref_end]
print(embeddings.shape)

# Get filenames for cluster 0
#cluster_filenames = get_cluster_filenames(save_dir, neuron_idx, cluster_label)


### Get filenames from cond_rel 
inds = torch.tensor(int(1))
most_ids = d_c_sorted[n_ref_start:n_ref_end, inds.item()]
print(most_ids)
#print(d_c_sorted[n_ref_start:n_ref_end, inds.item()])
dataset_subset = torch.utils.data.Subset(dataset, most_ids.flatten())
filenames = dataset.filename_array[most_ids.flatten()]
cluster_filenames = dataset.filename_array[most_ids.flatten()]
print(cluster_filenames)
ref_imgs = fv.get_max_reference([inds.item()], layer_name, mode, (n_ref_start, n_ref_end),
                                composite=composite, rf=False, batch_size=n_refimgs,
                                plot_fn=partial(vis_opaque_img_border, save_dir=save_dir, filename=cluster_filenames))
 # Define the output file path
output_file = os.path.join(save_dir, "mask_filenames_ordering.txt")


# Save the filenames to the text file
with open(output_file, "w") as f:
    for name in filenames:
        f.write(f"{name}\n")

