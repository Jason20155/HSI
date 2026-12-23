# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""ATN-Hybrid patch classifier for hyperspectral images."""

import torch
import torch.nn as nn


class AttentionBase(nn.Module):
    def __init__(self):
        super(AttentionBase, self).__init__()
        self.attention_weights = None

    def get_attention_weights(self):

        return self.attention_weights


class HybridAttention(AttentionBase):
    def __init__(self, in_channels: int, temperature: float = 1.0):
        super(HybridAttention, self).__init__()
        self.deterministic_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid(),
        )
        self.probabilistic_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
        )
        self.temperature = temperature
        self.alpha_logit = nn.Parameter(torch.zeros(()))
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1), nn.BatchNorm2d(in_channels), nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        det_att = self.deterministic_att(x)
        prob_logits = self.probabilistic_att(x)
        prob_att = torch.softmax(prob_logits / self.temperature, dim=1)
        self.attention_weights = {"deterministic": det_att, "probabilistic": prob_att}
        weights = torch.lerp(prob_att, det_att, self.alpha_logit.sigmoid())
        combined = torch.cat([x, x * weights], dim=1)
        out = self.fusion(combined)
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


class ATNHybrid(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = HybridAttention(in_channels=in_channels, temperature=1)
        self.classifier = self._create_classifier(in_channels, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ATNHybrid(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "ATN-Hybrid",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
