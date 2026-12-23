# HiMamba2

[![IEEE JSTARS 2026](https://img.shields.io/badge/IEEE%20JSTARS-2026-175A92)](https://doi.org/10.1109/JSTARS.2026.3677226)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**HiMamba2: Hierarchical State Space Modeling With Linear Complexity for Hyperspectral Image Classification**  
J. Liao and L. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3677226) · [Model source](HiMamba2.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

HiMamba2 processes a hyperspectral patch at two resolutions. The first stage retains individual pixel positions, while the second works on a shorter sequence with more channels per position. This lets the deeper stage aggregate context without carrying every fine spatial detail through all of its layers. The decoder restores the original resolution and combines the result with features from the first stage. A single prediction head then supports two uses: assigning a class to the center pixel or returning class scores for every pixel in the patch.

## Key Contributions

- Gather complementary spatial detail with three parallel convolution sizes before sequence modeling.
- Use four full-resolution and six reduced-resolution Mamba2 layers with channel and spatial attention.
- Fuse upsampled context with early features to recover pixel-level predictions.

**Release scope.** Standalone PyTorch classifier for hyperspectral patches. No datasets, training pipeline or pretrained weights are included.

## Network Architecture

[![HiMamba2: Two Mamba2 stages with downsampling, upsampling and cross-layer fusion](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of HiMamba2.**

[Source](https://doi.org/10.1109/JSTARS.2026.3677226) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1109/JSTARS.2026.3677226) reports the following results for HiMamba2. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Houston2013 | 6% | 93.40 | 94.12 | 92.86 | I |
| WHU-Hi-HanChuan | 2% | 93.02 | 87.43 | 91.83 | II |
| Pavia University | 6% | 97.52 | 95.98 | 96.71 | III |

OA = overall accuracy; AA = average class accuracy. Tables I–III report the main comparison. Table V separately summarizes ten runs.

## Classification maps

[![Classification maps for Houston2013. HiMamba2 is shown in panel (n).](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Houston2013 — HiMamba2 in panel (n).**

[Source](https://doi.org/10.1109/JSTARS.2026.3677226) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

Use Linux x86-64 with an NVIDIA GPU. The commands below target Python 3.10 and PyTorch 2.7.1 with CUDA 11.8, not the historical training environment. For source builds, provide a matching CUDA toolkit with nvcc, a compatible C++ compiler and Python development headers. Run from the directory containing HiMamba2.py.

```bash
conda create -n himamba2 python=3.10 pip -y
conda activate himamba2
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.7.1
python -m pip install "setuptools<81" wheel packaging ninja einops
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
python HiMamba2.py
```

The self-test requires the [official Mamba2 implementation](https://github.com/state-spaces/mamba) and CUDA. It reports versions and trainable parameters, checks dense and center logits on odd and even patches, and checks the training loss and gradients. Success ends with `HiMamba2 CUDA forward/backward OK`. This test does not reproduce classification accuracy.

### Verified configuration

The Linux self-test passed on an NVIDIA GeForce RTX 4090 with Python 3.10, PyTorch 2.7.1+cu118, CUDA 11.8, mamba-ssm 2.2.6.post3, causal-conv1d 1.5.2 and transformers 4.57.6. With 144 bands and 15 classes the model has 7,480,059 trainable parameters. Center logits matched the corresponding dense output for 5 × 5, 6 × 8, 7 × 7 and 5 × 6 patches. The backward pass produced finite gradients for all trainable parameters.

## Quick start

```python
import torch
from HiMamba2 import HiMamba2

model = HiMamba2(in_channels=144, num_classes=15).cuda().eval()
x = torch.randn(2, 144, 7, 7, device="cuda")
with torch.no_grad():
    center = model(x)              # [2, 15]
    dense = model(x, dense=True)  # [2, 15, 7, 7]
    labels = center.argmax(dim=1)
```

Input order is batch × bands × height × width. Both spatial dimensions must be at least 2. The default returns raw logits at (height // 2, width // 2). For training use at least two samples per batch, model.train() and cross-entropy with zero-based labels.

## Implementation details

Three parallel convolution branches (1, 3 and 5 pixels) contribute 64 channels each. Each stage processes a row-major sequence, then applies LayerNorm and channel followed by spatial attention (reduction 4, kernel 7).

| Stage | Width | Layers | State size | Head dimension |
| --- | ---: | ---: | ---: | ---: |
| Full resolution | 192 | 4 | 32 | 32 |
| Half resolution | 384 | 6 | 64 | 64 |

Both stages use convolution width 4 and expansion 2. Following Eq. 13, DropPath acts on the weighted sum of the input (0.8) and Mamba2 output (0.2). Its probability increases from 0 to 0.1 independently within each stage. Average pooling and a pointwise projection downsample the features. A stride-2 transposed convolution restores the original size before concatenation and pointwise fusion. The final LayerNorm is followed by a shared linear projection from 192 channels to class logits at each pixel. Head dimensions follow the project configuration; the linear readout and center selection define the classifier interface.

## Citation

```bibtex
@article{Liao2026HiMamba2,
  author = {Liao, Jianshang and Wang, Liguo},
  title = {{HiMamba2: Hierarchical State Space Modeling With Linear Complexity for Hyperspectral Image Classification}},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume = {19},
  pages = {11197--11215},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3677226}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
