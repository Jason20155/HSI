# SpecSpatMamba

**SpecSpatMamba: An efficient hyperspectral image classification method integrating spectral-spatial dual-path and state space model**  
J. Liao, L. Wang · The Egyptian Journal of Remote Sensing and Space Sciences, 2025  
[Paper](https://doi.org/10.1016/j.ejrs.2025.10.001) · [Model source](SpecSpatMamba.py)

Copy `SpecSpatMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n specspatmamba python=3.10 pip -y
conda activate specspatmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python SpecSpatMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 156,907,535 trainable parameters.

## Quick start

```python
import torch
from SpecSpatMamba import SpecSpatMamba

model = SpecSpatMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

Spectral and spatial paths are fused before 24 blocks of width 512 with state dimension 64. This is a large model: allow additional memory for gradients and optimizer state.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

## Citation

```bibtex
@article{Liao2025SpecSpatMamba,
  author = {Liao, J. and Wang, L.},
  title = {{SpecSpatMamba: An efficient hyperspectral image classification method integrating spectral-spatial dual-path and state space model}},
  journal = {The Egyptian Journal of Remote Sensing and Space Sciences},
  year = {2025},
  doi = {10.1016/j.ejrs.2025.10.001}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
