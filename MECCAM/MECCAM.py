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
        self.spectral_unit = nn.ModuleDict(
            {
                "band_relation": nn.Conv2d(in_channels, in_channels, kernel_size=1),
                "spectral_enhance": nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=1),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                ),
                "band_recognition": nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
                    nn.Sigmoid(),
                ),
            }
        )
        self.spatial_unit = nn.ModuleDict(
            {
                "local_context": nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    padding=1,
                    groups=in_channels,
                ),
                "spatial_learning": nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                ),
                "edge_enhance": nn.Sequential(
                    nn.Conv2d(2, 1, kernel_size=7, padding=3), nn.Sigmoid()
                ),
            }
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 16, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.channel_transform = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
        )
        self.channel_relation = nn.Parameter(torch.eye(in_channels))
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size = x.size(0)
        spectral_relation = self.spectral_unit["band_relation"](x)
        spectral_enhanced = self.spectral_unit["spectral_enhance"](spectral_relation)
        spectral_attention = self.spectral_unit["band_recognition"](spectral_enhanced)
        spectral_output = x * spectral_attention
        spatial_context = self.spatial_unit["local_context"](x)
        spatial_features = self.spatial_unit["spatial_learning"](spatial_context)
        spatial_avg = torch.mean(spatial_features, dim=1, keepdim=True)
        spatial_max, _ = torch.max(spatial_features, dim=1, keepdim=True)
        spatial_attention = self.spatial_unit["edge_enhance"](
            torch.cat([spatial_avg, spatial_max], dim=1)
        )
        spatial_output = x * spatial_attention
        channel_weights = self.channel_gate(x)
        channel_transformed = self.channel_transform(x)
        b, c, h, w = channel_transformed.shape
        channel_transformed = channel_transformed.view(b, c, -1)
        channel_relation = self.channel_relation.unsqueeze(0).expand(b, -1, -1)
        channel_refined = torch.bmm(channel_relation, channel_transformed)
        channel_refined = channel_refined.view(b, c, h, w)
        channel_output = channel_refined * channel_weights
        combined_features = torch.cat(
            [spectral_output, spatial_output, channel_output], dim=1
        )
        output = self.fusion(combined_features)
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

    def _create_classifier(self, output_dim: int, n_classes: int, dropout_rate: float):

        return nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(output_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_classes),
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


class MECCAM(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = CascadedCollaborativeAttention(in_channels=in_channels)
        self.classifier = self._create_classifier(in_channels, num_classes, dropout)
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
