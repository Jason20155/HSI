# ATN-Hybrid

**ATN-Hybrid: a hybrid attention network with deterministic-probabilistic mechanism for hyperspectral image classification**  
J. S. Liao, L. G. Wang · Geo-Spatial Information Science, 2025  
[Paper](https://doi.org/10.1080/10095020.2025.2541876) · [Model source](ATNHybrid.py)

Copy `ATNHybrid.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n atnhybrid python=3.10 pip -y
conda activate atnhybrid
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python ATNHybrid.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 294,911 trainable parameters.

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

## Architecture

Deterministic and probabilistic attention branches share the patch input. The temperature is 1.0. Global pooling precedes classification.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

## Citation

```bibtex
@article{Liao2025ATNHybrid,
  author = {Liao, J. S. and Wang, L. G.},
  title = {{ATN-Hybrid: a hybrid attention network with deterministic-probabilistic mechanism for hyperspectral image classification}},
  journal = {Geo-Spatial Information Science},
  year = {2025},
  doi = {10.1080/10095020.2025.2541876}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
