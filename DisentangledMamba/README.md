# DisentangledMamba

**DisentangledMamba: Decoupling spectral-spatial dependencies for hyperspectral image classification**  
J. S. Liao, L. G. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3711103) · [Model source](DisentangledMamba.py)

Copy `DisentangledMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![DisentangledMamba: Multiscale inputs, disentangled block and recurrent state-space core](assets/architecture.png)](assets/architecture.png)

[Figure 1 from the paper](https://doi.org/10.1109/JSTARS.2026.3711103) by Jianshang Liao and Liguo Wang. © 2026 The Authors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the published PDF; diagram unchanged.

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
