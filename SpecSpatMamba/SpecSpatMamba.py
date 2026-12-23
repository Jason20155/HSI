# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""SpecSpatMamba patch classifier for hyperspectral images."""

import torch
import torch.nn as nn


class SpecSpatMambaBackbone(nn.Module):
    def __init__(
        self,
        in_channels=200,
        d_model=512,
        depth=6,
        d_state=64,
        d_conv=5,
        expand=2,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.spectral_path = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=1),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
        )
        self.spatial_path = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [
                SpecSpatMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.residual_scale = 0.8

    def forward(self, x):

        b, c, h, w = x.shape
        spectral_feat = self.spectral_path(x)
        spatial_feat = self.spatial_path(x)
        x = torch.cat([spectral_feat, spatial_feat], dim=1)
        x = self.fusion(x)
        identity = x
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(b, h * w, self.d_model)
        for layer in self.layers:
            residual = x
            x = self.norm(x)
            x = layer(x)
            x = residual + x * self.residual_scale
        x = self.norm(x)
        x = x.reshape(b, h, w, self.d_model)
        x = x.permute(0, 3, 1, 2)
        x = x + identity * 0.2
        return x

    def get_feature_maps(self):

        return {}


class SpecSpatMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=5, expand=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        assert d_conv % 2 == 1, "Use an odd kernel size to preserve sequence length"
        self.in_proj = nn.Linear(d_model, self.d_inner)
        self.A = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.D = nn.Parameter(torch.randn(self.d_inner))
        self.dt = nn.Parameter(torch.randn(self.d_inner))
        self.conv = nn.Sequential(
            nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=d_conv,
                padding=d_conv // 2,
                groups=1,
            ),
            nn.BatchNorm1d(self.d_inner),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):

        with torch.no_grad():
            nn.init.normal_(self.A, 0, 0.1)
            nn.init.normal_(self.B, 0, 0.1)
            nn.init.normal_(self.C, 0, 0.1)
            nn.init.constant_(self.D, 1.0)
            nn.init.constant_(self.dt, 0.0)
        if hasattr(self.in_proj, "weight"):
            nn.init.xavier_uniform_(self.in_proj.weight)
            if hasattr(self.in_proj, "bias") and self.in_proj.bias is not None:
                nn.init.zeros_(self.in_proj.bias)
        if hasattr(self.out_proj, "weight"):
            nn.init.xavier_uniform_(self.out_proj.weight)
            if hasattr(self.out_proj, "bias") and self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):

        h = self.in_proj(x)
        h_ssm = h * torch.exp(self.dt[None, None, :])
        h_ssm = torch.einsum("bld,de->ble", h_ssm, self.A)
        h_ssm = torch.einsum("ble,de->bld", h_ssm, self.B)
        h_ssm = torch.einsum("bld,de->bld", h_ssm, self.C)
        h_ssm = h_ssm + h * self.D[None, None, :]
        h_conv = h.transpose(1, 2)
        h_conv = self.conv(h_conv)
        h_conv = h_conv.transpose(1, 2)
        h = h_ssm + h_conv
        out = self.out_proj(h)
        out = self.dropout(out)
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


class SpecSpatMamba(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = SpecSpatMambaBackbone(
            in_channels=in_channels, d_model=512, depth=24, d_state=64
        )
        self.classifier = self._create_classifier(512, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SpecSpatMamba(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "SpecSpatMamba",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
