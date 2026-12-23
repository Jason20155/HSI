# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""BACA-Net patch classifier for hyperspectral images."""

import torch
import torch.nn as nn


class AttentionBase(nn.Module):
    def __init__(self):
        super(AttentionBase, self).__init__()
        self.attention_weights = None

    def get_attention_weights(self):

        return self.attention_weights


class CollaborativeAttention(AttentionBase):
    def __init__(self, in_channels: int, num_modules: int = 3):
        super(CollaborativeAttention, self).__init__()
        if num_modules != 3:
            raise ValueError("Expected global, local and channel attention")
        self.global_qkv = nn.Linear(in_channels, 3 * in_channels)
        self.local_qkv = nn.Linear(in_channels, 3 * in_channels)
        self.channel_qkv = nn.Linear(1, 3, bias=False)
        self.band_projection = nn.Linear(3, 1)
        self.interaction = nn.ModuleList(nn.Linear(in_channels, in_channels) for _ in range(3))
        self.temperature = 1.0
        self.feedback = nn.Parameter(torch.ones(()))
        hidden = max(1, in_channels // 8)
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, in_channels, 1), nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels), nn.ReLU()
        )

    @staticmethod
    def _attention(q, k, v, mask=None):
        scores = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        return scores.softmax(-1) @ v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bands = x.flatten(2)
        tokens = bands.transpose(1, 2)
        global_out = self._attention(*self.global_qkv(tokens).chunk(3, -1))
        # Sliding 3 x 3 neighborhoods without padded tokens at the patch edges.
        index = torch.arange(h * w, device=x.device)
        rows, cols = index // w, index % w
        mask = ((rows[:, None] - rows).abs() <= 1) & ((cols[:, None] - cols).abs() <= 1)
        local_out = self._attention(*self.local_qkv(tokens).chunk(3, -1), mask=mask)
        stats = torch.stack([
            bands.mean(-1), bands.norm(dim=-1) / (h * w) ** 0.5, bands.amax(-1)
        ], dim=-1)
        scaled = bands * self.band_projection(stats).sigmoid()
        channel_out = self._attention(*self.channel_qkv(scaled.unsqueeze(-1)).unbind(-1))
        branches = torch.stack([global_out, local_out, channel_out.transpose(1, 2)], 2)
        # Per-position 3 x 3 interaction matrix; average the receiving branches.
        proj = torch.stack([layer(tokens) for layer in self.interaction], 2)
        scores = proj @ proj.transpose(-1, -2) / c ** 0.5
        weights = (scores / self.temperature).softmax(-1)
        self.attention_weights = weights.detach()
        mixed = (weights @ branches).mean(2).transpose(1, 2).reshape(b, c, h, w)
        enhanced = x + self.feedback * torch.relu(mixed)
        return self.fusion(torch.cat([x, x * self.gate(enhanced)], 1))


class BaseBackboneModel(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, dropout_rate: float = 0.5):
        super(BaseBackboneModel, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _create_classifier(self, output_dim: int, n_classes: int, dropout_rate: float):

        return nn.Sequential(
            nn.Linear(output_dim, 512), nn.Dropout(dropout_rate), nn.Linear(512, n_classes)
        )

    def _initialize_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)
        return self.classifier(features)


class BACANet(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = CollaborativeAttention(in_channels=in_channels, num_modules=3)
        self.classifier = self._create_classifier(in_channels, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BACANet(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "BACA-Net",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
