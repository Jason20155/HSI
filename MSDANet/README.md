# MSDANet

[![CJRS 2025](https://img.shields.io/badge/CJRS-2025-175A92)](https://doi.org/10.1080/07038992.2025.2551533)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**MSDANet: A Multiscale Dual-Channel Spatial Attention Network with Depthwise Separable Convolution for Hyperspectral Image Classification**  
J. Liao, L. Wang · Canadian Journal of Remote Sensing, 2025  
[Paper](https://doi.org/10.1080/07038992.2025.2551533) · [Model source](MSDANet.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

MSDANet combines two ways of looking at a hyperspectral patch. One examines how feature channels vary, using both average responses and frequency information. The other identifies locations that stand out across channels. A residual connection preserves the input to this attention step. The network then examines the refined features at several spatial scales, from individual pixels to relationships between distant positions. All five branches feed a common projection, so the classifier can draw on both fine spatial detail and the wider arrangement of the scene.

## Key Contributions

- Combine average responses and Fourier magnitudes when estimating channel importance.
- Pair spatial attention with depthwise separable filtering to separate spatial processing from channel mixing.
- Fuse pointwise, local, stacked, dilated and nonlocal branches in one projection.

**Release scope.** Copy `MSDANet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![MSDANet: Parallel multiscale branches with channel and spatial attention](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of MSDANet.**

[Source](https://doi.org/10.1080/07038992.2025.2551533) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

The diagram depicts multiscale spatial attention. The released spatial gate uses a single 7 × 7 convolution.

## Published results

The [paper](https://doi.org/10.1080/07038992.2025.2551533) reports the following results for MSDANet. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Indian Pines | 10% | 96.07 | 95.58 | 95.52 | 1 |
| Pavia University | 3% | 96.85 | 96.16 | 95.81 | 2 |
| Kennedy Space Center | 8% | 94.20 | 90.01 | 93.55 | 3 |

OA = overall accuracy; AA = average class accuracy.

## Classification maps

[![RGB composite, predicted labels and class legend for Indian Pines. MSDANet.](assets/classification.png)](assets/classification.png)

**Figure 2. Indian Pines — MSDANet.**

[Source](https://doi.org/10.1080/07038992.2025.2551533) · J. Liao & L. Wang · © 2025 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n msdanet python=3.10 pip -y
conda activate msdanet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python MSDANet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 788,660 trainable parameters.

## Quick start

```python
import torch
from MSDANet import MSDANet

model = MSDANet(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

A dilated convolution is followed by residual dual attention, depthwise separable convolution and five parallel branches. The channel branch includes frequency features, and the spatial gate uses a 7 × 7 convolution. A 1 × 1 convolution produces class maps; averaging spatial logits gives one prediction per patch.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2025MSDANet,
  author = {Liao, J. and Wang, L.},
  title = {{MSDANet: A Multiscale Dual-Channel Spatial Attention Network with Depthwise Separable Convolution for Hyperspectral Image Classification}},
  journal = {Canadian Journal of Remote Sensing},
  year = {2025},
  doi = {10.1080/07038992.2025.2551533}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
