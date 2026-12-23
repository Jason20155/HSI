# ATN-Hybrid

[![GSIS 2026](https://img.shields.io/badge/GSIS-2026-175A92)](https://doi.org/10.1080/10095020.2025.2541876)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**ATN-Hybrid: a hybrid attention network with deterministic-probabilistic mechanism for hyperspectral image classification**  
J. S. Liao, L. G. Wang · Geo-Spatial Information Science, 2026  
[Paper](https://doi.org/10.1080/10095020.2025.2541876) · [Model source](ATNHybrid.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

ATN-Hybrid explores what happens when an attention mechanism can both select several features independently and make them compete for a fixed share of attention. Independent gates can keep multiple strong responses, whereas a normalized distribution emphasizes their relative strength. The model learns a single mixing coefficient that balances these two behaviors before applying attention to the input. A final projection sees the original features together with their weighted counterparts. This lets the classifier use the measured signal even when the combined attention map assigns it a low weight.

## Key Contributions

- Apply sigmoid gates independently to retain simultaneous responses.
- Use temperature to control how sharply softmax concentrates attention.
- Blend the two maps before feature weighting and preserve the unweighted input during fusion.

**Release scope.** Copy `ATNHybrid.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![ATN-Hybrid: Deterministic and probabilistic attention branches followed by feature fusion](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of ATN-Hybrid.**

[Source](https://doi.org/10.1080/10095020.2025.2541876) · J. Liao & L. Wang · © 2025 Wuhan University · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1080/10095020.2025.2541876) reports the following results for ATN-Hybrid. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 9% | 96.01 | 93.25 | 95.45 | 1 |
| Pavia University | 3% | 95.23 | 91.71 | 93.67 | 2 |
| Kennedy Space Center | 8% | 97.37 | 95.76 | 97.07 | 3 |
| Salinas Valley | 3% | 95.99 | 97.92 | 95.54 | 4 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![Classification map and class legend for Indian Pines. ATN-Hybrid.](assets/classification.jpg)](assets/classification.jpg)

**Figure 2. Indian Pines — ATN-Hybrid.**

[Source](https://doi.org/10.1080/10095020.2025.2541876) · J. Liao & L. Wang · © 2025 Wuhan University · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n atnhybrid python=3.10 pip -y
conda activate atnhybrid
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python ATNHybrid.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 295,200 trainable parameters.

## Quick start

```python
import torch
from ATNHybrid import ATNHybrid

model = ATNHybrid(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

The deterministic and probabilistic maps are mixed using a learned scalar constrained to [0, 1]. The model concatenates the input with its attention-weighted features before a 1 × 1 convolution, batch normalization and ReLU.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026ATNHybrid,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{ATN-Hybrid: a hybrid attention network with deterministic-probabilistic mechanism for hyperspectral image classification}},
  journal = {Geo-Spatial Information Science},
  year = {2026},
  doi = {10.1080/10095020.2025.2541876}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
