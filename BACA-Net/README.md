# BACA-Net

[![All Earth 2025](https://img.shields.io/badge/All%20Earth-2025-175A92)](https://doi.org/10.1080/27669645.2025.2593196)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**BACA-Net: A Band-Adaptive Collaborative Attention Network for Hyperspectral Image Classification**  
J. Liao, L. Wang, Y. Han · All Earth, 2025  
[Paper](https://doi.org/10.1080/27669645.2025.2593196) · [Model source](BACANet.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

BACA-Net lets different locations in a patch draw on different combinations of evidence. A pixel inside a uniform region may benefit from its immediate neighbors, while one near a boundary may need information from elsewhere in the patch. Three parallel attention branches examine the whole patch, a local neighborhood and the feature channels. Band statistics provide a second cue for selecting information. The model then learns how the branches interact at each position, retaining the original features alongside the result for classification.

## Key Contributions

- Compare patch-wide spatial attention with a local neighborhood and a channel view in parallel.
- Use the mean, root mean square and maximum to adapt the gate to each band.
- Predict a three-by-three interaction matrix at each position to mix the branch responses.

**Release scope.** Copy `BACANet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![BACA-Net: Three attention modules connected by a band-adaptive interaction matrix](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of BACA-Net.**

[Source](https://doi.org/10.1080/27669645.2025.2593196) · J. Liao, L. Wang & Y. Han · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1080/27669645.2025.2593196) reports the following results for BACA-Net. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 8% | 93.21 | 94.36 | 92.29 | 1 |
| Pavia University | 3% | 96.47 | 94.18 | 95.29 | 2 |
| Salinas Valley | 3% | 96.54 | 98.34 | 96.15 | 3 |
| Houston2013 | 5% | 93.13 | 93.46 | 92.58 | 4 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![False-color composite, predicted labels and class legend for Indian Pines. BACA-Net.](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Indian Pines — BACA-Net.**

[Source](https://doi.org/10.1080/27669645.2025.2593196) · J. Liao, L. Wang & Y. Han · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n bacanet python=3.10 pip -y
conda activate bacanet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python BACANet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 317,113 trainable parameters.

## Quick start

```python
import torch
from BACANet import BACANet

model = BACANet(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Global spatial, local spatial and channel attention operate in parallel. This implementation uses a 3 × 3 neighborhood, a sigmoid gate on band mean, RMS and maximum, and a per-position interaction matrix with temperature 1. The three receiving branches are averaged before residual feedback. Original and gated features are concatenated for fusion.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2025BACANet,
  author = {Liao, J. and Wang, L. and Han, Y.},
  title = {{BACA-Net: A Band-Adaptive Collaborative Attention Network for Hyperspectral Image Classification}},
  journal = {All Earth},
  year = {2025},
  doi = {10.1080/27669645.2025.2593196}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
