# DepthwiseMamba

[![Measurement 2026](https://img.shields.io/badge/Measurement-2026-175A92)](https://doi.org/10.1016/j.measurement.2026.121238)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**DepthwiseMamba: a depthwise separable state space model for hyperspectral image classification**  
J. Liao, L. Wang · Measurement, 2026  
[Paper](https://doi.org/10.1016/j.measurement.2026.121238) · [Model source](DepthwiseMamba.py) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

DepthwiseMamba divides a pixel representation into groups so that different subsets of channels can learn different local patterns. Within a group, two depthwise filters look at shorter and longer neighborhoods in the pixel sequence. The model learns how to combine their responses and which channels to emphasize. A separate state calculation transforms each token without scanning across the patch. The distinction between these operations makes it clear where neighboring pixels interact and how their information reaches the pooled patch classifier.

## Key Contributions

- Partition the feature channels into eight groups for separate processing.
- Mix depthwise filters of lengths three and five and recalibrate their channel responses.
- Combine local filtering with a gated state projection that operates independently at each token.

**Release scope.** Copy `DepthwiseMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n depthwisemamba python=3.10 pip -y
conda activate depthwisemamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python DepthwiseMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 2,260,047 trainable parameters.

## Quick start

```python
import torch
from DepthwiseMamba import DepthwiseMamba

model = DepthwiseMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order. For training, use `model.train()`, at least two samples per batch for BatchNorm, and cross-entropy with zero-based class IDs.

## Architecture

The convolutional stem maps bands to 256 channels. Each of four blocks splits channels into eight groups. Each group combines depthwise 1D kernels of lengths 3 and 5 with a 20-dimensional state projection. The state operation is token-local; the convolutions mix neighboring tokens. This release uses global average pooling (Eq. 27) for patch classification, not dense per-pixel logits. The example uses a small patch for testing; the reported training setup uses 11 × 11 patches.

This standalone implementation was checked against the project model using identical weights and synthetic inputs. This checks the interface and forward computation, not the published accuracy or original training split.

## Citation

```bibtex
@article{Liao2026DepthwiseMamba,
  author = {Liao, J. and Wang, L.},
  title = {{DepthwiseMamba: a depthwise separable state space model for hyperspectral image classification}},
  journal = {Measurement},
  year = {2026},
  doi = {10.1016/j.measurement.2026.121238}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
