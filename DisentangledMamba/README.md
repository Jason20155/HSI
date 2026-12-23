# DisentangledMamba

**DisentangledMamba: Decoupling spectral-spatial dependencies for hyperspectral image classification**  
J. S. Liao, L. G. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3711103) · [Model source](DisentangledMamba.py)

Copy `DisentangledMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n disentangledmamba python=3.10 pip -y
conda activate disentangledmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python DisentangledMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 3,383,243 trainable parameters.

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

## Architecture

Four input projections feed six 256-channel blocks. Two channel groups use kernels of lengths 7 and 4 on flattened patch tokens, separate recurrent states of size 32, cross-branch projections and adaptive weighting. Neither branch scans the raw wavelength axis directly. The architecture check used the abstract and project source, not a full-text audit.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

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

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
