# SpecSpatMamba

[![EJRS 2025](https://img.shields.io/badge/EJRS-2025-175A92)](https://doi.org/10.1016/j.ejrs.2025.10.001)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**SpecSpatMamba: An efficient hyperspectral image classification method integrating spectral-spatial dual-path and state space model**  
J. Liao, L. Wang · The Egyptian Journal of Remote Sensing and Space Sciences, 2025  
[Paper](https://doi.org/10.1016/j.ejrs.2025.10.001) · [Model source](SpecSpatMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

SpecSpatMamba separates the question of what a pixel contains from the question of how it relates to nearby pixels. A pointwise projection mixes the bands at each location, while a spatial convolution examines a neighborhood. The two representations come together before the sequence blocks, so each block receives both kinds of evidence. Within a block, local filtering complements a state projection applied separately to each token. A learned scale controls the size of the change that the block adds to its input.

## Key Contributions

- Extract spectral and spatial features with parallel pointwise and three-by-three convolutions.
- Fuse both views before the sequence blocks instead of running two full encoders.
- Learn the residual update strength from an initial value of 0.8.

**Release scope.** Copy `SpecSpatMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![SpecSpatMamba: Spectral and spatial inputs, stacked blocks and the internal dual-path block](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of SpecSpatMamba.**

[Source](https://doi.org/10.1016/j.ejrs.2025.10.001) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

The figure labels the stack depth as 6. The released classifier uses 24 blocks.

## Published results

The [paper](https://doi.org/10.1016/j.ejrs.2025.10.001) reports the following results for SpecSpatMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 10% | 95.11 | 92.33 | 94.43 | 1 |
| Pavia University | 5% | 98.61 | 98.04 | 98.16 | 2 |
| Salinas Valley | 5% | 96.97 | 98.33 | 96.63 | 3 |
| Houston2013 | 5% | 91.48 | 91.80 | 90.78 | 4 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![Classification map and class legend for Indian Pines. SpecSpatMamba.](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Indian Pines — SpecSpatMamba.**

[Source](https://doi.org/10.1016/j.ejrs.2025.10.001) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n specspatmamba python=3.10 pip -y
conda activate specspatmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python SpecSpatMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 156,882,960 trainable parameters.

## Quick start

```python
import torch
from SpecSpatMamba import SpecSpatMamba

model = SpecSpatMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Spectral and spatial paths are fused before 24 blocks of width 512 with state dimension 64. Each block adds the convolution and token-wise state projections before a residual update with a learned scale initialized to 0.8. Allow additional memory for gradients and optimizer state.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2025SpecSpatMamba,
  author = {Liao, J. and Wang, L.},
  title = {{SpecSpatMamba: An efficient hyperspectral image classification method integrating spectral-spatial dual-path and state space model}},
  journal = {The Egyptian Journal of Remote Sensing and Space Sciences},
  year = {2025},
  doi = {10.1016/j.ejrs.2025.10.001}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
