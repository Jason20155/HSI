# BACA-Net

**BACA-Net: A Band-Adaptive Collaborative Attention Network for Hyperspectral Image Classification**  
J. Liao, L. Wang, Y. Han · All Earth, 2025  
[Paper](https://doi.org/10.1080/27669645.2025.2593196) · [Model source](BACANet.py)

Copy `BACANet.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n bacanet python=3.10 pip -y
conda activate bacanet
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python BACANet.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 337,112 trainable parameters.

## Quick start

```python
import torch
from BACANet import BACANet

model = BACANet(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

Three attention modules process band features. A fusion layer combines their outputs before global pooling and classification.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

## Citation

```bibtex
@article{Liao2025BACANet,
  author = {Liao, J. and Wang, L. and Han, Y.},
  title = {{BACA-Net: A Band-Adaptive Collaborative Attention Network for Hyperspectral Image Classification}},
  journal = {All Earth},
  year = {2025},
  doi = {10.1080/27669645.2025.2593196}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
