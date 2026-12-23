# HDP-Net

**HDP-Net: a hyperspectral deterministic-probabilistic dual attention network for hyperspectral image classification**  
J. Liao, L. Wang · Annals of GIS, 2026  
[Paper](https://doi.org/10.1080/19475683.2026.2613159) · [Model source](HDPNet.py)

Copy `HDPNet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![HDP-Net: Two attention branches with channel-wise weighting and adaptive fusion](assets/architecture.png)](assets/architecture.png)

[Figure 1 from the paper](https://doi.org/10.1080/19475683.2026.2613159) by Jianshang Liao and Liguo Wang. © 2026 The Authors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the published PDF; diagram unchanged.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n hdpnet python=3.10 pip -y
conda activate hdpnet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HDPNet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 341,869 trainable parameters.

## Quick start

```python
import torch
from HDPNet import HDPNet

model = HDPNet(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Independent band projections precede the two attention convolutions. Deterministic and probabilistic features are concatenated before global pooling. A bottleneck with reduction ratio 16 predicts channel weights for the concatenation, followed by a 1 × 1 projection. The positive softmax temperature is learned from an initial value of 1.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026HDPNet,
  author = {Liao, J. and Wang, L.},
  title = {{HDP-Net: a hyperspectral deterministic-probabilistic dual attention network for hyperspectral image classification}},
  journal = {Annals of GIS},
  year = {2026},
  doi = {10.1080/19475683.2026.2613159}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
