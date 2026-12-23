# SSA-Mamba

[![IEEE JSTARS 2026](https://img.shields.io/badge/IEEE%20JSTARS-2026-175A92)](https://doi.org/10.1109/JSTARS.2026.3654346)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**SSA-Mamba: Spatial-spectral attentive state space model for hyperspectral image classification**  
J. Liao, L. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3654346) · [Model source](SSAMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

SSA-Mamba uses spatial context to decide which spectral features to retrieve. Two independent state-space streams read the same sequence of pixel positions but develop different representations. The spatial stream forms a query for each position, and the spectral stream supplies the keys and values used to answer it. This directional exchange lets a location draw on spectral evidence from elsewhere in the patch. A gate and channel attention refine the retrieved information before the block returns it to the residual path.

## Key Contributions

- Maintain separate recurrent states for the two views of the pixel sequence.
- Direct cross-attention from spatial queries to spectral keys and values.
- Combine gated feature selection with channel recalibration before the residual update.

**Release scope.** Copy `SSAMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![SSA-Mamba: Spatial queries and spectral keys and values in asymmetric cross-attention](assets/architecture.png)](assets/architecture.png)

**Figure 1. Architecture of SSA-Mamba.**

[Source](https://doi.org/10.1109/JSTARS.2026.3654346) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped

## Published results

The [paper](https://doi.org/10.1109/JSTARS.2026.3654346) reports the following results for SSA-Mamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Houston2013 | 6% | 93.98 | 94.72 | 93.49 | I |
| WHU-Hi-HongHu | 1% | 93.58 | 85.67 | 91.87 | II |
| XiongAn | 0.4% | 96.06 | 90.02 | 95.44 | III |

OA = overall accuracy; AA = average class accuracy. The sampling protocol specifies at least 20 training samples per class.

## Classification maps

[![Classification maps for WHU-Hi-HongHu. SSA-Mamba is shown in panel (n).](assets/classification.jpg)](assets/classification.jpg)

**Figure 3. WHU-Hi-HongHu — SSA-Mamba in panel (n).**

[Source](https://doi.org/10.1109/JSTARS.2026.3654346) · J. Liao & L. Wang · © 2026 The Authors · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n ssamamba python=3.10 pip -y
conda activate ssamamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python SSAMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 7,039,023 trainable parameters.

## Quick start

```python
import torch
from SSAMamba import SSAMamba

model = SSAMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Four blocks use asymmetric cross-attention with eight heads, width 256 and state dimension 16. Spatial queries attend to spectral keys and values. Each block applies one normalized residual after channel attention. Global pooling and one linear layer produce logits.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026SSAMamba,
  author = {Liao, J. and Wang, L.},
  title = {{SSA-Mamba: Spatial-spectral attentive state space model for hyperspectral image classification}},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3654346}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
