# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""HyperspectralMamba patch classifier for hyperspectral images."""

import torch
import torch.nn as nn


class HyperspectralMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt = nn.Parameter(torch.randn(self.d_inner))
        self.A = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.in_proj = nn.Sequential(
            nn.Linear(d_model, self.d_inner), nn.LayerNorm(self.d_inner)
        )
        self.conv = nn.Sequential(
            nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=d_conv,
                padding="same",
                groups=self.d_inner,
            ),
            nn.GELU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(self.d_inner, d_model), nn.LayerNorm(d_model)
        )
        self.spectral_attention = nn.Sequential(
            nn.Linear(self.d_inner, self.d_inner // 8),
            nn.GELU(),
            nn.Linear(self.d_inner // 8, self.d_inner),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):

        with torch.no_grad():
            nn.init.normal_(self.dt, mean=0.0, std=0.01)
            nn.init.normal_(self.A, mean=0.0, std=0.01)
            nn.init.normal_(self.B, mean=0.0, std=0.01)
            nn.init.normal_(self.C, mean=0.0, std=0.01)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):

        residual = x
        h = self.in_proj(x)
        h_ssm = h * torch.exp(self.dt.unsqueeze(0).unsqueeze(0))
        h_ssm = torch.einsum("bld,de->ble", h_ssm, self.A)
        h_ssm = torch.einsum("ble,de->bld", h_ssm, self.B)
        h_ssm = torch.einsum("bld,de->bld", h_ssm, self.C)
        attention = self.spectral_attention(h_ssm)
        h_ssm = h_ssm * attention
        h_conv = h.transpose(-1, -2)
        h_conv = self.conv(h_conv)
        h_conv = h_conv.transpose(-1, -2)
        seq_len = min(h_ssm.size(1), h_conv.size(1))
        h_ssm = h_ssm[:, :seq_len, :]
        h_conv = h_conv[:, :seq_len, :]
        h_combined = h_ssm + h_conv
        output = self.out_proj(h_combined)
        if output.size(1) != residual.size(1):
            output = output[:, : residual.size(1), :]
        return output + residual


class HyperspectralMambaBackbone(nn.Module):
    def __init__(
        self, in_channels=200, d_model=256, depth=4, d_state=16, d_conv=4, expand=2
    ):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [
                HyperspectralMambaBlock(
                    d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):

        x = self.input_proj(x)
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(b, h * w, c)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = x.reshape(b, h, w, c)
        x = x.permute(0, 3, 1, 2)
        return x

    def get_feature_maps(self):

        return {}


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


class HyperspectralMamba(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = HyperspectralMambaBackbone(
            in_channels=in_channels,
            d_model=512,
            depth=8,
            d_state=32,
            d_conv=4,
            expand=2,
        )
        self.classifier = self._create_classifier(512, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HyperspectralMamba(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "HyperspectralMamba",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
