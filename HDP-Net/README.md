# HDP-Net

[![Annals of GIS 2026](https://img.shields.io/badge/Annals%20of%20GIS-2026-175A92)](https://doi.org/10.1080/19475683.2026.2613159)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**HDP-Net: a hyperspectral deterministic-probabilistic dual attention network for hyperspectral image classification**  
J. Liao, L. Wang · Annals of GIS, 2026  
[Paper](https://doi.org/10.1080/19475683.2026.2613159) · [Model source](HDPNet.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

HDP-Net keeps two interpretations of a hyperspectral patch separate until the model has extracted features from each. One path selects responses independently. The other distributes attention across competing responses. Each path first learns its own transformation of the input bands, so the two mechanisms need not score identical features. The model then pools information from both paths to decide which channels matter for this patch. Unlike a single blend of attention maps, this design allows the contribution of each path to vary across channels.

## Key Contributions

- Learn separate band projections for deterministic and probabilistic attention.
- Control branch strength with learned scales and adjust the concentration of probabilistic weights with temperature.
- Use a pooled descriptor of both branches to recalibrate channels before projection.

**Release scope.** Copy `HDPNet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![HDP-Net: Two attention branches with channel-wise weighting and adaptive fusion](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of HDP-Net.**

[Source](https://doi.org/10.1080/19475683.2026.2613159) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1080/19475683.2026.2613159) reports the following results for HDP-Net. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 11% | 96.94 | 94.38 | 96.51 | 1 |
| Pavia University | 5% | 98.39 | 96.92 | 97.87 | 2 |
| Salinas Valley | 5% | 97.08 | 98.34 | 96.75 | 3 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![Local details, classification map and class legend for Indian Pines. HDP-Net.](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Indian Pines — HDP-Net.**

[Source](https://doi.org/10.1080/19475683.2026.2613159) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n hdpnet python=3.10 pip -y
conda activate hdpnet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HDPNet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 341,869 trainable parameters.

## Quick start

```python
import torch
from HDPNet import HDPNet

model = HDPNet(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Independent band projections precede the two attention convolutions. Deterministic and probabilistic features are concatenated before global pooling. A bottleneck with reduction ratio 16 predicts channel weights for the concatenation, followed by a 1 × 1 projection. The positive softmax temperature is learned from an initial value of 1.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026HDPNet,
  author = {Liao, J. and Wang, L.},
  title = {{HDP-Net: a hyperspectral deterministic-probabilistic dual attention network for hyperspectral image classification}},
  journal = {Annals of GIS},
  year = {2026},
  doi = {10.1080/19475683.2026.2613159}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
