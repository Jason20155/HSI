# DualPathMamba

[![IJRS 2025](https://img.shields.io/badge/IJRS-2025-175A92)](https://doi.org/10.1080/01431161.2025.2551289)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**DualPathmamba: a dual-path state space model for hyperspectral image classification**  
J. S. Liao, L. G. Wang · International Journal of Remote Sensing, 2025  
[Paper](https://doi.org/10.1080/01431161.2025.2551289) · [Model source](DualPathMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

DualPathMamba turns a patch into a sequence with one token per pixel. Each block processes that sequence in two ways. A depthwise convolution gathers information from nearby positions in the flattened order, while a state projection transforms each token using its own learned time step. The two paths meet before a gate controls the update. This distinction matters when reading the code: the convolution mixes neighboring tokens, but the state calculation does not carry a recurrent hidden state from one pixel to the next.

## Key Contributions

- Represent each pixel by a projected spectrum while retaining its position in row-major order.
- Pair local sequence filtering with time-dependent state projections at each token.
- Gate the sum of both paths before the residual update.

**Release scope.** Copy `DualPathMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Published results

The [paper](https://doi.org/10.1080/01431161.2025.2551289) reports the following results for DualPathMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 10% | 93.85 | 88.66 | 92.99 | 1 |
| Pavia University | 5% | 98.85 | 98.42 | 98.47 | 2 |
| Kennedy Space Center | 5% | 94.52 | 89.09 | 93.90 | 3 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

See the classification maps in the [published paper](https://doi.org/10.1080/01431161.2025.2551289):

- Figure 2: Indian Pines
- Figure 3: Pavia University
- Figure 4: Kennedy Space Center

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n dualpathmamba python=3.10 pip -y
conda activate dualpathmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python DualPathMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 1,734,671 trainable parameters.

## Quick start

```python
import torch
from DualPathMamba import DualPathMamba

model = DualPathMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

Four 256-channel blocks process a row-major sequence of height × width tokens per patch. A gate combines depthwise convolution with the token-wise state projections in Eqs. 6–9. The state dimension is 16. The gate is applied before output projection (Eq. 13). Global average pooling and a single linear layer produce patch logits.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2025DualPathMamba,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{DualPathmamba: a dual-path state space model for hyperspectral image classification}},
  journal = {International Journal of Remote Sensing},
  year = {2025},
  doi = {10.1080/01431161.2025.2551289}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
