# HyperspectralMamba

[![Remote Sensing 2025](https://img.shields.io/badge/Remote%20Sensing-2025-175A92)](https://doi.org/10.3390/rs17152577)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**HyperspectralMamba: A Novel State Space Model Architecture for Hyperspectral Image Classification**  
J. S. Liao, L. G. Wang · Remote Sensing, 2025  
[Paper](https://doi.org/10.3390/rs17152577) · [Model source](HyperspectralMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

HyperspectralMamba addresses the problem of identifying useful spectral information when many bands have similar responses. The paper models dependencies along the spectrum and combines a state-space path with a convolutional path. The two paths play different roles: one transforms features through a compact state representation, while the other detects local patterns. An attention mechanism adjusts the contribution of the state features before the two outputs are added in the code. The sequence axis is important for interpreting which measurements the convolution treats as neighbors.

## Key Contributions

- Combine state features and local convolutional features in parallel within each block.
- Recalibrate the state branch before addition, following the order in Equations 5–7.
- Model the ordered bands of each pixel with a recurrent state in the spectral formulation.

**Sequence axis.** The paper describes recurrence along wavelengths. This release instead uses token-wise state projections on a sequence of spatial positions.

**Release scope.** Copy `HyperspectralMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![HyperspectralMamba: Dual-stream state-space and convolution paths with band-adaptive recalibration](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of HyperspectralMamba.**

[Source](https://doi.org/10.3390/rs17152577) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

The published figure shows recalibration after fusion. The code applies it to the state branch before addition.

## Published results

The [paper](https://doi.org/10.3390/rs17152577) reports the following results for HyperspectralMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 10% | 95.31 | 90.10 | 94.65 | 1 |
| Pavia University | 5% | 98.60 | 97.96 | 98.14 | 2 |
| Salinas Valley | 5% | 96.40 | 98.44 | 95.99 | 3 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![Classification maps for Indian Pines. HyperspectralMamba is shown in panel (l).](assets/classification.png)](assets/classification.png)

**Figure 2. Indian Pines — HyperspectralMamba in panel (l).**

[Source](https://doi.org/10.3390/rs17152577) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n hyperspectralmamba python=3.10 pip -y
conda activate hyperspectralmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HyperspectralMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 11,843,087 trainable parameters.

## Quick start

```python
import torch
from HyperspectralMamba import HyperspectralMamba

model = HyperspectralMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Eight 512-channel blocks use state dimension 32, convolution width 4 and expansion factor 2. The blocks include spectral attention.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

## Citation

```bibtex
@article{Liao2025HyperspectralMamba,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{HyperspectralMamba: A Novel State Space Model Architecture for Hyperspectral Image Classification}},
  journal = {Remote Sensing},
  year = {2025},
  doi = {10.3390/rs17152577}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
