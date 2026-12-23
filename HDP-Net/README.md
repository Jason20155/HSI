# HDP-Net

**HDP-Net: a hyperspectral deterministic-probabilistic dual attention network for hyperspectral image classification**  
J. Liao, L. Wang · Annals of GIS, 2026  
[Paper](https://doi.org/10.1080/19475683.2026.2613159) · [Model source](HDPNet.py)

Copy `HDPNet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n hdpnet python=3.10 pip -y
conda activate hdpnet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HDPNet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 317,264 trainable parameters.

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

## Architecture

The dual attention branches are combined with channel recalibration (reduction ratio 16) before global pooling.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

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

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
