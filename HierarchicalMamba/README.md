# HierarchicalMamba

[![IEEE TGRS 2026](https://img.shields.io/badge/IEEE%20TGRS-2026-175A92)](https://doi.org/10.1109/TGRS.2026.3658667)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**A Multiscale State Space Model With Dual Transitions for Hyperspectral Image Classification**  
J. Liao and L. Wang · IEEE Transactions on Geoscience and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/TGRS.2026.3658667) · [Model source](HierarchicalMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

HierarchicalMamba builds a patch representation through three levels of feature refinement. At each level, parallel projections offer different transformations of the same input. The model learns their relative weights and uses channel attention to select useful responses. A second part of the design applies the same transition matrix twice to each token, with a gate between the two applications. The hierarchy therefore comes from successive processing levels and their residual connections. The two transitions operate within a token rather than advancing a recurrent state across neighboring pixels.

## Key Contributions

- Learn a normalized mixture of three parallel feature projections at each level.
- Reuse a transition matrix around a gated projection back to the feature space.
- Preserve information through residual connections within and across levels.

**Release scope.** This model-only release classifies hyperspectral patches. Copy `HierarchicalMamba.py` into your project. It includes the backbone and classifier, not datasets, pretrained weights or a training pipeline.

## Published results

The [paper](https://doi.org/10.1109/TGRS.2026.3658667) reports the following results for HierarchicalMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 8% | 96.11 | 91.56 | 95.57 | III |
| Pavia University | 4% | 98.03 | 97.62 | 97.38 | IV |
| Salinas Valley | 4% | 97.06 | 98.80 | 96.73 | V |
| Kennedy Space Center | 4% | 95.34 | 91.29 | 94.80 | VI |
| Houston2018 | 8% | 82.35 | 74.01 | 76.46 | VII |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

See the classification maps in the [published paper](https://doi.org/10.1109/TGRS.2026.3658667):

- Figure 2: Indian Pines
- Figure 3: Pavia University
- Figure 4: Salinas Valley
- Figure 5: Kennedy Space Center
- Figure 6: Houston2018

## Linux installation

Use a Python 3.10 environment. For an NVIDIA GPU with a CUDA 11.8-compatible driver:

```bash
conda create -n hierarchicalmamba python=3.10 pip -y
conda activate hierarchicalmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HierarchicalMamba.py
```

Only PyTorch is required; no separate Mamba or custom CUDA extension is used. For another device, choose the appropriate [PyTorch build](https://pytorch.org/get-started/previous-versions/). The self-test uses CUDA when available and otherwise runs on CPU. For 200 bands and 16 classes it reports 3,045,705 trainable parameters and output shape `[8, 16]`.

## Quick start

```python
import torch
from HierarchicalMamba import HierarchicalMamba

model = HierarchicalMamba(in_channels=200, num_classes=16)
model.eval()
with torch.inference_mode():
    logits = model(torch.randn(8, 200, 7, 7))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([8, 16])
```

Inputs are float32 tensors in **batch × bands × height × width** order. The output is one vector of raw logits per patch. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs. Random weights only demonstrate the interface.

## Architecture

The convolutional stem projects bands to 256 channels. Three residual levels each combine three parallel projections (GELU, ReLU, GELU) using learned softmax weights and channel attention. The dual transition reuses a 256 × 16 matrix twice **within each token**, with a gated back-projection between applications (paper equations 8–14). This is not a recurrent scan across pixels. The two residual paths follow equations 21–23. Global average pooling and a classifier produce the logits.

## Training settings from the paper

| Setting | Value |
|---|---|
| Input | 7 × 7 patches, reflection padding, per-band Z-score over the whole scene |
| Training fraction | 8% Indian Pines and Houston2018; 4% Pavia University, Salinas Valley and Kennedy Space Center |
| Optimization | Adam, cross-entropy, weight decay 0.0005, gradient norm cap 1.0 |
| Schedule | 5 warmup epochs from 1e-6 to 0.001, then cosine decay to 1e-7 |
| Training | Batch 16, up to 500 epochs, seed 42, FP32, dropout 0.5 after each block |
| Early stopping | Validation loss, patience 50, minimum improvement 1e-6 |

Whole-scene normalization uses held-out spectra. The table documents the protocol, not independently reproduced scores. The original split indices are not included.

## Citation

```bibtex
@article{Liao2026HierarchicalMamba,
  author = {Liao, J. and Wang, L.},
  title = {{HierarchicalMamba: A multiscale state space model with dual transitions for hyperspectral image classification}},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year = {2026},
  doi = {10.1109/TGRS.2026.3658667}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
