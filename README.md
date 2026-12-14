# SCORE - Spurious COntribution REgularization

Supplementary Material for the paper "Shortcut Mitigation via Spurious-Positive Samples" - AAAI2027 Main Technical Track

## Overview

This repository contains the implementation for detecting and mitigating spurious correlations in deep learning models using positive regularization. The codebase consists of two main steps:

1. **Spurious Correlation Detection**: Identify spurious features using concept relevance propagation
2. **Mitigation Models**: Train models with positive regularization to reduce reliance on spurious features

## Setup

### Requirements

- Python 3.11+
- PyTorch

## Usage

### Step 1: Spurious Correlation Detection

First, run the spurious correlation detection pipeline to identify spurious features:

```bash
./scripts/run_spurious_detection.sh [config_file] [split] [layer_name]
```


**Example:**
```bash
./scripts/run_spurious_detection.sh configs/resnet50_timm.yaml
```

This step generates:
- Concept relevance maps
- Latent feature representations
- Positive samples and spurious masks

### Step 2: Mitigation Models

Train models with positive regularization to mitigate spurious correlations:

```bash
python models/main.py \
    --dataset <dataset_name> \
    --ckpt_path <path_to_baseline_checkpoint> \
    --positive_path <path_to_positive_samples> \
    --alpha <regularization_weight> \
    --seed <random_seed>
```

## Datasets

We evaluate the method on the following datasets:
- **ISIC**: Skin lesion classification
- **WB**: Waterbird classification with background spurious correlations
- **Knee**: Knee X-ray classification
- **CelebA**: CelebA attribute classification



## Citation

```bash
@article{le2026shortcut,
  title={Shortcut Mitigation via Spurious-Positive Samples},
  author={Le, Phuong Quynh and Schl{\"o}tterer, J{\"o}rg and Sadiya, Sari and Roig, Gemma and Seifert, Christin},
  journal={arXiv preprint arXiv:2605.13340},
  year={2026}
}
```
