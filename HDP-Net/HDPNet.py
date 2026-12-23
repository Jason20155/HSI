# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""HDP-Net patch classifier for hyperspectral images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualBranchAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        temperature: float = 1.0,
        reduction_ratio: int = 16,
        spectral_enabled: bool = True,
        spatial_enabled: bool = True,
        fusion_mode: str = "adaptive",
    ):
        super(DualBranchAttention, self).__init__()
        self.spectral_enabled = spectral_enabled
        self.spatial_enabled = spatial_enabled
        self.fusion_mode = fusion_mode
        self.in_channels = in_channels
        reduced_channels = max(in_channels // reduction_ratio, 8)
        self.W_d = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.W_p = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.deterministic_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid(),
        )
        self.probabilistic_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
        )
        if spectral_enabled:
            self.alpha_s = nn.Parameter(torch.ones(1))
            self.beta_s = nn.Parameter(torch.ones(1))
        if spatial_enabled:
            self.alpha_p = nn.Parameter(torch.ones(1))
            self.beta_p = nn.Parameter(torch.ones(1))
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(2 * in_channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, 2 * in_channels),
            nn.Sigmoid(),
        )
        self.fusion = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1)
        self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.size()
        assert C == self.in_channels, (
            f"Expected {self.in_channels} bands, got {C}"
        )
        det_att = self.deterministic_att(self.W_d(x))
        if self.spectral_enabled:
            det_spectral = x * (self.alpha_s * det_att)
        else:
            det_spectral = x * det_att
        if self.spatial_enabled:
            det_spatial = x * (self.alpha_p * det_att)
        else:
            det_spatial = x * det_att
        F_d = det_spectral + det_spatial
        prob_logits = self.probabilistic_att(self.W_p(x))
        prob_att = F.softmax(prob_logits / self.log_temperature.exp().clamp_min(1e-6), dim=1)
        if self.spectral_enabled:
            prob_spectral = x * (self.beta_s * prob_att)
        else:
            prob_spectral = x * prob_att
        if self.spatial_enabled:
            prob_spatial = x * (self.beta_p * prob_att)
        else:
            prob_spatial = x * prob_att
        F_p = prob_spectral + prob_spatial
        combined = torch.cat([F_d, F_p], dim=1)
        if self.fusion_mode == "adaptive":
            weights = self.fc(self.adaptive_pool(combined).flatten(1))
            combined = combined * weights[:, :, None, None]
        return self.fusion(combined)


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


class HDPNet(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = DualBranchAttention(in_channels=in_channels, reduction_ratio=16)
        self.classifier = self._create_classifier(in_channels, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HDPNet(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "HDP-Net",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
