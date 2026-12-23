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
        self.num_modules = num_modules
        self.attention_modules = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=1),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_modules)
            ]
        )
        self.interaction_matrix = nn.Parameter(torch.ones(num_modules, num_modules))
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * num_modules, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        module_outputs = []
        for module in self.attention_modules:
            module_outputs.append(module(x))
        interaction_weights = torch.softmax(self.interaction_matrix, dim=1)
        self.attention_weights = interaction_weights
        enhanced_outputs = []
        for i in range(self.num_modules):
            enhanced = sum(
                (
                    module_outputs[j] * interaction_weights[i, j]
                    for j in range(self.num_modules)
                )
            )
            enhanced_outputs.append(enhanced)
        concat_features = torch.cat(enhanced_outputs, dim=1)
        out = self.fusion(concat_features)
        return out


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
