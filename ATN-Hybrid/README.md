# ATN-Hybrid

**ATN-Hybrid: a hybrid attention network with deterministic-probabilistic mechanism for hyperspectral image classification**  
J. S. Liao, L. G. Wang · Geo-Spatial Information Science, 2026  
[Paper](https://doi.org/10.1080/10095020.2025.2541876) · [Model source](ATNHybrid.py)

Copy `ATNHybrid.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![ATN-Hybrid: Deterministic and probabilistic attention branches followed by feature fusion](assets/architecture.png)](assets/architecture.png)

[Figure 1 from the paper](https://doi.org/10.1080/10095020.2025.2541876) by Jianshang Liao and Liguo Wang. © 2025 Wuhan University. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the published PDF; diagram unchanged.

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
