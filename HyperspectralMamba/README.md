# HyperspectralMamba

**HyperspectralMamba: A Novel State Space Model Architecture for Hyperspectral Image Classification**  
J. S. Liao, L. G. Wang · Remote Sensing, 2025  
[Paper](https://doi.org/10.3390/rs17152577) · [Model source](HyperspectralMamba.py)

Copy `HyperspectralMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![HyperspectralMamba: Dual-stream state-space and convolution paths with band-adaptive recalibration](assets/architecture.png)](assets/architecture.png)

[Figure 1 from the paper](https://doi.org/10.3390/rs17152577) by Jianshang Liao and Liguo Wang. © 2025 The Authors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the published PDF; diagram unchanged.

The published figure shows recalibration after fusion. The code applies it to the state branch before addition.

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
