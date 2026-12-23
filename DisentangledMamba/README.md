# DisentangledMamba

[![IEEE JSTARS 2026](https://img.shields.io/badge/IEEE%20JSTARS-2026-175A92)](https://doi.org/10.1109/JSTARS.2026.3711103)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**DisentangledMamba: Decoupling spectral-spatial dependencies for hyperspectral image classification**  
J. S. Liao, L. G. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3711103) · [Model source](DisentangledMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

DisentangledMamba separates spectral and spatial features while allowing the two representations to inform each other. After the input projections, each branch maintains its own state and uses a different convolution length. Both branches follow the same sequence of pixel positions, so the spectral branch represents band information within features rather than scanning wavelengths directly. The branches exchange information through bounded updates. Their relative importance can then vary from one patch to another before the model produces a score for each class at each location.

## Key Contributions

- Split the projected features into two streams with independent recurrent states.
- Use different convolution lengths and limit the strength of updates between streams.
- Weight the two representations for each input before predicting dense or center-pixel scores.

**Release scope.** Copy `DisentangledMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![DisentangledMamba: Multiscale inputs, disentangled block and recurrent state-space core](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of DisentangledMamba.**

[Source](https://doi.org/10.1109/JSTARS.2026.3711103) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1109/JSTARS.2026.3711103) reports the following results for DisentangledMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Houston2013 | 6% | 95.91 | 96.33 | 95.57 | II |
| XiongAn | 0.4% | 96.03 | 86.81 | 95.39 | III |
| Pavia University | 3% | 98.81 | 97.81 | 98.43 | IV |

OA = overall accuracy; AA = average class accuracy. For Pavia University, the paper lists 3% for training, 3% for validation and 90% for testing. These add to 96%; only the stated training share is used here.

## Classification maps

[![Classification maps for Houston2013. DisentangledMamba is shown in panel (o).](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Houston2013 — DisentangledMamba in panel (o).**

[Source](https://doi.org/10.1109/JSTARS.2026.3711103) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n disentangledmamba python=3.10 pip -y
conda activate disentangledmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python DisentangledMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 3,263,944 trainable parameters.

## Quick start

```python
import torch
from DisentangledMamba import DisentangledMamba

model = DisentangledMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Four parallel input projections feed six blocks with separate 64-dimensional states and kernel lengths 7 and 4. The step bias starts at −2 (Eq. 9). The block dropout defaults to 0.1 (Eq. 22). Use `model(x, dense=True)` for per-pixel logits of shape [batch, classes, height, width] (Eq. 26). The default returns the center pixel for patch classification.

## Parameter counts

For 144 bands and 15 classes, the backbone has 3,260,104 trainable parameters and the pixel classifier has 3,840. Table V reports 3,383,243 in total. A previous project configuration matches that figure using 32 states, channel-wise skip parameters and a pooled multilayer classifier. This release follows Eqs. 8, 13 and 26 instead. The two sets of weights are not interchangeable. The published accuracy has not been reproduced with this configuration.

## Citation

```bibtex
@article{Liao2026DisentangledMamba,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{DisentangledMamba: Decoupling spectral-spatial dependencies for hyperspectral image classification}},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3711103}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
