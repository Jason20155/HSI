# ContrastiveMamba

[![Applied Soft Computing 2027](https://img.shields.io/badge/Applied%20Soft%20Computing-2027-175A92)](https://doi.org/10.1016/j.asoc.2026.116983)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CUDA 11.8 installation](https://img.shields.io/badge/CUDA-11.8-568203)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-00796B)](../LICENSE)

**ContrastiveMamba: A contrastive state space model for hyperspectral image classification**  
J. Liao, G. Zhao · Applied Soft Computing, 2027  
[Paper](https://doi.org/10.1016/j.asoc.2026.116983) · [Model source](ContrastiveMamba.py) · [Results](#published-results) · [Classification maps](#classification-maps) · [Linux installation](#linux-installation) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

ContrastiveMamba creates two views of a patch inside each block. Separate encoders produce the views, and a shared state-space module processes both. During training, a contrastive objective encourages the two descriptors of the same patch to agree while distinguishing them from descriptors of other patches in the batch. This signal reaches all six blocks alongside the classification loss. At inference, the model still uses both encoders. It averages their outputs for the residual update without computing the contrastive projections or requiring a batch of comparison examples.

## Key Contributions

- Share the state-space parameters across two independently encoded views within each block.
- Apply a symmetric instance-level contrastive objective to pooled descriptors at six depths.
- Retain both feature paths at inference while leaving the contrastive heads out of prediction.

**Release scope.** Copy `ContrastiveMamba.py` into your project to use the backbone and classifier. This release does not include datasets, pretrained weights or a training pipeline.

## Published results

The [paper](https://doi.org/10.1016/j.asoc.2026.116983) reports the following results for ContrastiveMamba. These are not measurements from this repository. Training shares refer to labeled samples.

| Dataset | Train | OA (%) | AA (%) | Kappa × 100 | Table |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Houston2013 | 5.96% | 96.57 | 96.91 | 96.29 | 1 |
| WHU-Hi-HanChuan | 2.00% | 95.56 | 91.38 | 94.80 | 2 |
| Chikusei | 0.48% | 98.73 | 92.81 | 98.54 | 3 |

OA = overall accuracy; AA = average class accuracy. Training shares reflect the actual splits (895, 5,145 and 372 training samples, respectively). Chikusei used a nominal rate of 0.5% with at least ten training samples per class.

## Classification maps

See the classification maps in the [published paper](https://doi.org/10.1016/j.asoc.2026.116983):

- Figure 2: Houston2013
- Figure 3: WHU-Hi-HanChuan
- Figure 4: Chikusei

## Linux installation

For an NVIDIA GPU with a CUDA 11.8-compatible driver, run from this directory:

```bash
conda create -n contrastivemamba python=3.10 pip -y
conda activate contrastivemamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python ContrastiveMamba.py
```

Only PyTorch is required. The self-test uses CUDA if available and otherwise runs on CPU. It checks for finite logits of shape `[2, 15]` with 1,627,791 trainable parameters.

## Quick start

```python
import torch
from ContrastiveMamba import ContrastiveMamba

model = ContrastiveMamba(in_channels=144, num_classes=15).eval()
with torch.inference_mode():
    logits = model(torch.randn(2, 144, 5, 5))
    predictions = logits.argmax(dim=1)
print(logits.shape)  # torch.Size([2, 15])
```

Inputs are float32 tensors in batch × bands × height × width order.

## Training objective

Pass zero-based class IDs in training mode to include the symmetric InfoNCE loss (Eqs. 12–13). Use at least two examples per batch. Calling `model(x)` alone returns logits without the contrastive objective.

```python
model.train()
x = torch.randn(4, 144, 5, 5)
targets = torch.tensor([0, 1, 1, 2])
logits, loss = model(x, targets)
loss.backward()
```

## Architecture

A 1 × 1 input projection produces 256-channel tokens in row-major order. Each of six blocks has two independent encoders and one shared selective state-space module with 32 states. Both views run at inference. Their outputs are averaged and added to the block input. A global average and a linear classifier yield raw logits; use `logits.softmax(dim=1)` for probabilities.

Each block uses the clipped exponential time step and zero-order hold in Eqs. 3–6. The training objective adds 0.10 times the mean of six symmetric InfoNCE losses (temperature 0.07) to classification cross-entropy.

## Parameter counts

With 274 bands and 16 classes, this configuration has 1,661,328 trainable parameters including the projection heads. Table 11 reports 1,531,024. A previous project configuration matches that count but uses token-independent state parameters and a multilayer classifier. The code here follows the token-dependent recurrence and linear classifier in the methods section. The published accuracy has not been reproduced with this configuration.

## Citation

```bibtex
@article{Liao2027ContrastiveMamba,
  author = {Liao, J. and Zhao, G.},
  title = {{ContrastiveMamba: A contrastive state space model for hyperspectral image classification}},
  journal = {Applied Soft Computing},
  year = {2027},
  doi = {10.1016/j.asoc.2026.116983}
}
```

## License

Copyright (c) 2026 Jason20155. This implementation is distributed under the [MIT License](../LICENSE).
