# MECCAM

[![Measurement 2026](https://img.shields.io/badge/Measurement-2026-175A92)](https://doi.org/10.1016/j.measurement.2025.119777)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**MECCAM: Multi-Dimensional Enhancement Through Cascaded Collaborative Attention Mechanism for Hyperspectral Image Classification**  
J. Liao, L. Wang · Measurement, 2026  
[Paper](https://doi.org/10.1016/j.measurement.2025.119777) · [Model source](MECCAM.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

MECCAM asks three related questions about a hyperspectral patch: which feature channels carry useful evidence, where that evidence occurs, and which bands should influence the prediction. The model answers them in sequence. Channel relationships shape the input to spatial attention, and the resulting spatial features help determine spectral weights. A feedback path also brings the original measurements into this last decision. This gives the spectral gate access to information that earlier attention stages may have suppressed, without sending three separate attention outputs to the classifier.

## Key Contributions

- Build a channel relationship matrix from globally pooled descriptors.
- Use depthwise filtering and spatial mean and maximum maps to locate informative regions.
- Learn how much of the original input to retain when conditioning the spectral gate.

**Release scope.** Copy `MECCAM.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Published results

The [paper](https://doi.org/10.1016/j.measurement.2025.119777) reports the following results for MECCAM. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 8% | 96.11 | 93.72 | 95.57 | 2 |
| Pavia University | 1% | 98.62 | 97.40 | 98.18 | 3 |
| Salinas Valley | 3% | 95.62 | 97.81 | 95.12 | 4 |

OA = overall accuracy; AA = average class accuracy. Training shares follow Table 1.

## Classification maps

See the classification maps in the [published paper](https://doi.org/10.1016/j.measurement.2025.119777):

- Figure 2: Indian Pines
- Figure 3: Pavia University
- Figure 4: Salinas Valley

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n meccam python=3.10 pip -y
conda activate meccam
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python MECCAM.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 93,301 trainable parameters.

## Quick start

```python
import torch
from MECCAM import MECCAM

model = MECCAM(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

Channel attention feeds spatial attention, followed by spectral weighting. A learned convex combination of the spatial features and the input conditions the spectral gate. Only the final spectral output enters the fusion convolution.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026MECCAM,
  author = {Liao, J. and Wang, L.},
  title = {{MECCAM: Multi-Dimensional Enhancement Through Cascaded Collaborative Attention Mechanism for Hyperspectral Image Classification}},
  journal = {Measurement},
  year = {2026},
  doi = {10.1016/j.measurement.2025.119777}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
