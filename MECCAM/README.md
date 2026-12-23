# MECCAM

**MECCAM: Multi-Dimensional Enhancement Through Cascaded Collaborative Attention Mechanism for Hyperspectral Image Classification**  
J. Liao, L. Wang · Measurement, 2026  
[Paper](https://doi.org/10.1016/j.measurement.2025.119777) · [Model source](MECCAM.py)

Copy `MECCAM.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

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
