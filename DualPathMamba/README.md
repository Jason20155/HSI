# DualPathMamba

**DualPathmamba: a dual-path state space model for hyperspectral image classification**  
J. S. Liao, L. G. Wang · International Journal of Remote Sensing, 2025  
[Paper](https://doi.org/10.1080/01431161.2025.2551289) · [Model source](DualPathMamba.py)

Copy `DualPathMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n dualpathmamba python=3.10 pip -y
conda activate dualpathmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python DualPathMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 1,734,671 trainable parameters.

## Quick start

```python
import torch
from DualPathMamba import DualPathMamba

model = DualPathMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

Four 256-channel blocks process a row-major sequence of height × width tokens per patch. A gate combines depthwise convolution with the token-wise state projections in Eqs. 6–9. The state dimension is 16. The gate is applied before output projection (Eq. 13). Global average pooling and a single linear layer produce patch logits.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2025DualPathMamba,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{DualPathmamba: a dual-path state space model for hyperspectral image classification}},
  journal = {International Journal of Remote Sensing},
  year = {2025},
  doi = {10.1080/01431161.2025.2551289}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
