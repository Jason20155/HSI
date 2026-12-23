# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""ContrastiveMamba: patch classification with two views and a shared SSM."""

import torch
from torch import nn
from torch.nn import functional as F


class ContrastiveMambaBlock(nn.Module):
    def __init__(self, d_model=256, d_state=32, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.encoder1 = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.encoder2 = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_state, bias=False)
        self.c_proj = nn.Linear(d_model, d_state, bias=False)
        self.a_raw = nn.Parameter(torch.zeros(d_model, d_state))
        self.skip = nn.Parameter(torch.ones(d_model))
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, d_model // 4),
        )

    def ssm_forward(self, x):
        # Eqs. 3-7: token-dependent steps and diagonal zero-order hold.
        dt = self.dt_proj(x).clamp(-0.1, 0.1).exp()
        b = self.b_proj(x).tanh()
        c = self.c_proj(x).tanh()
        a = -F.softplus(self.a_raw)
        near_zero = a.abs() < 1e-6
        divisor = a.masked_fill(near_zero, 1.0)
        state = x.new_zeros(x.size(0), *a.shape)
        outputs = []
        for t in range(x.size(1)):
            step = dt[:, t, :, None]
            exponent = step * a
            scale = torch.where(near_zero, step, torch.expm1(exponent) / divisor)
            state = exponent.exp() * state + scale * b[:, t, None, :] * x[:, t, :, None]
            outputs.append((state * c[:, t, None, :]).sum(-1) + self.skip * x[:, t])
        return torch.stack(outputs, dim=1)

    def contrastive_loss(self, y1, y2):
        z1 = F.normalize(self.proj_head(y1.mean(1)), dim=-1)
        z2 = F.normalize(self.proj_head(y2.mean(1)), dim=-1)
        scores = (z1 @ z2.T) / self.temperature
        target = torch.arange(scores.size(0), device=scores.device)
        return (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2

    def forward(self, x, *, compute_loss=False):
        # Both views use the same dynamics, including at inference.
        y1 = self.ssm_forward(self.encoder1(x))
        y2 = self.ssm_forward(self.encoder2(x))
        fused = x + (y1 + y2) / 2
        loss = self.contrastive_loss(y1, y2) if compute_loss else None
        return fused, loss


class ContrastiveMamba(nn.Module):
    """Return logits, or (logits, total loss) when training with targets."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1), nn.BatchNorm2d(256), nn.GELU()
        )
        self.blocks = nn.ModuleList(ContrastiveMambaBlock() for _ in range(6))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x, targets=None):
        if targets is not None and (not self.training or x.size(0) < 2):
            raise ValueError("Pass targets only in training mode with at least two samples.")
        x = self.input_proj(x).flatten(2).transpose(1, 2)
        losses = []
        for block in self.blocks:
            x, loss = block(x, compute_loss=targets is not None)
            if loss is not None:
                losses.append(loss)
        logits = self.classifier(x.mean(1))
        if targets is None:
            return logits
        total = F.cross_entropy(logits, targets) + 0.10 * torch.stack(losses).mean()
        return logits, total


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ContrastiveMamba(144, 15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print("ContrastiveMamba", device, sum(p.numel() for p in model.parameters()), logits.shape, "OK")
