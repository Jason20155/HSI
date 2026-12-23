# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""MECCAM patch classifier for hyperspectral images."""

import torch
import torch.nn as nn
from typing import Dict


class AttentionBase(nn.Module):
    def __init__(self):
        super(AttentionBase, self).__init__()
        self.attention_weights = None

    def get_attention_weights(self):

        return self.attention_weights


class CascadedCollaborativeAttention(AttentionBase):
    def __init__(self, in_channels: int):

        super(CascadedCollaborativeAttention, self).__init__()
        self.channel_transform = nn.Conv2d(in_channels, in_channels, 1)
        self.channel_relation = nn.Parameter(torch.eye(in_channels))
        self.spatial_unit = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
        )
        self.edge_enhance = nn.Conv2d(2, 1, 7, padding=3)
        self.feedback_logit = nn.Parameter(torch.zeros(()))
        hidden = max(1, in_channels // 8)
        self.spectral_unit = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, in_channels, 1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.BatchNorm2d(in_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.channel_transform(x.mean((2, 3), keepdim=True))
        channel_weights = (self.channel_relation @ pooled.flatten(2)).sigmoid().unsqueeze(-1)
        channel_output = x * channel_weights
        local = self.spatial_unit(channel_output)
        stats = torch.cat([local.mean(1, keepdim=True), local.amax(1, keepdim=True)], 1)
        spatial_attention = self.edge_enhance(stats).sigmoid()
        spatial_output = channel_output * spatial_attention
        # Eq. 11: use feedback to condition the spectral gate on the spatial output.
        feedback = torch.lerp(x, spatial_output, self.feedback_logit.sigmoid())
        spectral_attention = self.spectral_unit(feedback)
        output = self.fusion(spatial_output * spectral_attention)
        self.attention_weights = {
            "spectral_attention": spectral_attention.detach(),
            "spatial_attention": spatial_attention.detach(),
            "channel_weights": channel_weights.detach(),
        }
        return output

    def get_attention_weights(self) -> Dict:

        return self.attention_weights


class BaseBackboneModel(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, dropout_rate: float = 0.5):
        super(BaseBackboneModel, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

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


class MECCAM(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = CascadedCollaborativeAttention(in_channels=in_channels)
        self.classifier = nn.Linear(in_channels, num_classes)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MECCAM(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "MECCAM",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
