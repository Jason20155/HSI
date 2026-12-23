# SSA-Mamba

**SSA-Mamba: Spatial-spectral attentive state space model for hyperspectral image classification**  
J. Liao, L. Wang · IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026  
[Paper](https://doi.org/10.1109/JSTARS.2026.3654346) · [Model source](SSAMamba.py)

Copy `SSAMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Network Architecture

[![SSA-Mamba: Spatial queries and spectral keys and values in asymmetric cross-attention](assets/architecture.png)](assets/architecture.png)

[Figure 1 from the paper](https://doi.org/10.1109/JSTARS.2026.3654346) by Jianshang Liao and Liguo Wang. © 2026 The Authors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the published PDF; diagram unchanged.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n ssamamba python=3.10 pip -y
conda activate ssamamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python SSAMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 7,039,023 trainable parameters.

## Quick start

```python
import torch
from SSAMamba import SSAMamba

model = SSAMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Implementation details

Four blocks use asymmetric cross-attention with eight heads, width 256 and state dimension 16. Spatial queries attend to spectral keys and values. Each block applies one normalized residual after channel attention. Global pooling and one linear layer produce logits.

The synthetic example checks the interface, not classification accuracy. Use weights trained with this architecture.

## Citation

```bibtex
@article{Liao2026SSAMamba,
  author = {Liao, J. and Wang, L.},
  title = {{SSA-Mamba: Spatial-spectral attentive state space model for hyperspectral image classification}},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3654346}
}
```

## License

Copyright (c) 2026 Jason20155. The source code is distributed under the [MIT License](../LICENSE).
