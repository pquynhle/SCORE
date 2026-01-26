import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from timm import create_model
from datasets.isic import get_isic
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.helper import load_maximization, get_layer_names
from zennit.core import Composite
from datasets.isic import get_transform, get_loader
from datasets.isic import ISICDataset, MaskedISIC

from models.timm_resnet import get_resnet18, get_resnet34_timm, get_resnet50_timm, get_resnet101_timm
from models.timm_resnet import forward_block2_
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
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def compute_grad_contributions(model, ce_loss, sim_loss, reg_loss):
    grads_ce, grads_sim, grads_reg = {}, {}, {}

    # --- CE loss ---
    #model.zero_grad()
    ce_loss.backward(retain_graph=True)
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads_ce[name] = param.grad.detach().clone()

    # --- Sim loss ---
    #model.zero_grad()
    sim_loss.backward(retain_graph=True)
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads_sim[name] = param.grad.detach().clone()

    # --- Reg loss ---
    #model.zero_grad()
    reg_loss.backward(retain_graph=True)
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads_reg[name] = param.grad.detach().clone()

    model.zero_grad()  # clean up before actual training step

    return grads_ce, grads_sim, grads_reg


def total_grad_norm(grads_dict):
    return sum(torch.norm(g)**2 for g in grads_dict.values())**0.5


# Calculate lower_gradient, lower_activations, and lower_relevance for each instance
def calculate_avg_lower_relevance(model, selected_loader, layer_names, layer_name):
    #model.eval()
    attribution = CondAttribution(model)
    grad_composite = Composite()
    lower_relevances = []
    filenames = []
    prev_layer = layer_names[layer_names.index(layer_name) - 1]
    
    for x, y, g, p, n in selected_loader:
        x = x.to(device).requires_grad_()
        attr = attribution(x,
                           [{layer_name: 0}],  # Replace 206 with the desired neuron index
                           grad_composite,
                           record_layer=layer_names,
                           start_layer=layer_name,
                           init_rel=lambda act: act.clamp(min=0))
        lower_gradient = attr.relevances['block_3']
        lower_activation = forward_block2_(model, x)
        lower_relevance = lower_gradient * lower_activation

        lower_relevances.append(lower_relevance)
        filenames.extend(n)

    # Compute average lower_relevance across instances
    selected_relevance = torch.cat(lower_relevances)
    filename_to_relevance = {fname: rel for fname, rel in zip(filenames, selected_relevance)}
    #model.train()
    return selected_relevance, filename_to_relevance


def max_cosine_similarity_to_selectedset(lower_relevance, selected_relevance):
    """
    For each lr in lower_relevance, compute cosine similarity with all vectors in selected_relevance,
    and return the max similarity score (requires_grad preserved).
    
    Args:
        lower_relevance: Tensor of shape [B1, C, H, W]
        selected_relevance: Tensor of shape [B2, C, H, W]
    
    Returns:
        cosine_similarity_sum: Scalar tensor, sum of max cosine similarities per lr
    """
    cosine_similarity_sum = torch.tensor(0.0, device=lower_relevance.device, requires_grad=True)
    
    # Flatten spatial dimensions
    lower_relevance_flat = lower_relevance.view(lower_relevance.size(0), -1)  # [B1, D]
    selected_relevance_flat = selected_relevance.view(selected_relevance.size(0), -1)  # [B2, D]
    
    for lr in lower_relevance_flat:
        lr = lr.unsqueeze(0)  # [1, D]
        
        # Compute cosine similarity to all avg embeddings [B2, D]
        sim = F.cosine_similarity(lr, selected_relevance_flat, dim=1)  # [B2]
        #print(sim)
        
        max_sim = sim.max()  # scalar
        cosine_similarity_sum = cosine_similarity_sum + max_sim
        avg_cosine_similarity = cosine_similarity_sum #/ lower_relevance_0.size(0)

    return avg_cosine_similarity


def sum_max_exp_neg_euclidean(lower_relevance, selected_relevance):
    #model.eval()
    """
    For each lr in lower_relevance, compute exp( - euclidean distance) with all vectors in selected_relevance,
    take the max over selected_relevance, and return the sum over all lower_relevance elements.

    Args:
        lower_relevance: Tensor of shape [B1, C, H, W]
        selected_relevance: Tensor of shape [B2, C, H, W]

    Returns:
        A scalar tensor: sum of max(exp(-distance)) over B1.
    """
    B1, C, H, W = lower_relevance.shape
    B2 = selected_relevance.shape[0]

    # Flatten to vectors
    lr_flat = lower_relevance.view(B1, -1)  # [B1, C*H*W]
    sr_flat = selected_relevance.view(B2, -1)  # [B2, C*H*W]

    # Pairwise Euclidean distances
    lr_sq = lr_flat.pow(2).sum(dim=1, keepdim=True)        # [B1, 1]
    sr_sq = sr_flat.pow(2).sum(dim=1).unsqueeze(0)         # [1, B2]
    distances_sq = lr_sq - 2 * lr_flat @ sr_flat.t() + sr_sq  # [B1, B2]
    distances = torch.sqrt(torch.clamp(distances_sq, min=1e-12))  # [B1, B2]

    # Similarity = exp(-distance)
    sim = torch.exp(-distances)  # [B1, B2]

    # Max over selected_relevance
    max_sim, _ = sim.max(dim=1)  # [B1]

    #model.train()
    return max_sim.sum()  # scalar with gradient

