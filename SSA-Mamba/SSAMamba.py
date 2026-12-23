# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""SSA-Mamba patch classifier for hyperspectral images."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SpectralSpatialMambaUnit(nn.Module):
    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 3, expand: int = 2
    ):

        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.log_dt = nn.Parameter(torch.randn(self.d_inner) * 0.1)
        self.A_log = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.1)
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.1)
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.1)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.in_proj = nn.Sequential(
            nn.Linear(d_model, self.d_inner * 2), nn.LayerNorm(self.d_inner * 2)
        )
        self.conv = nn.Sequential(
            nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                groups=self.d_inner,
                bias=False,
            ),
            nn.BatchNorm1d(self.d_inner),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(nn.Linear(self.d_inner, d_model), nn.Dropout(0.1))
        self.norm = nn.LayerNorm(d_model)
        self._init_weights()

    def _init_weights(self):

        with torch.no_grad():
            nn.init.uniform_(self.log_dt, -0.1, 0.1)
            nn.init.uniform_(self.A_log, -0.5, 0.5)
            nn.init.xavier_uniform_(self.B, gain=0.5)
            nn.init.xavier_uniform_(self.C, gain=0.5)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        residual = x
        projected = self.in_proj(x)
        x_main, x_gate = projected.chunk(2, dim=-1)
        x_conv = x_main.transpose(-1, -2)
        x_conv = self.conv(x_conv)
        x_conv = x_conv.transpose(-1, -2)
        dt = torch.exp(self.log_dt)
        A = -torch.exp(self.A_log)
        dA = torch.exp(torch.einsum("d,ds->ds", dt, A))
        dB = torch.einsum("d,ds->ds", dt, self.B)
        batch_size, seq_len, _ = x_conv.shape
        h = torch.zeros(
            batch_size, self.d_inner, self.d_state, device=x.device, dtype=x.dtype
        )
        outputs = []
        for t in range(seq_len):
            x_t = x_conv[:, t]
            h = h * dA.unsqueeze(0) + torch.einsum("bd,ds->bds", x_t, dB)
            y = torch.einsum("bds,ds->bd", h, self.C) + x_t * self.D
            outputs.append(y)
        x_ssm = torch.stack(outputs, dim=1)
        x_gated = x_ssm * F.silu(x_gate)
        output = self.out_proj(x_gated)
        return self.norm(output + residual)


class AsymmetricCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attention_weights = None

    def forward(self, spatial: torch.Tensor, spectral: torch.Tensor) -> torch.Tensor:

        attn_output, attn_weights = self.cross_attention(
            spatial, spectral, spectral, need_weights=True, average_attn_weights=False
        )
        self.attention_weights = attn_weights.detach()
        return attn_output


class CrossModalMambaBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        num_heads: int = 8,
    ):

        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.spatial_branch = SpectralSpatialMambaUnit(d_model, d_state)
        self.spectral_branch = SpectralSpatialMambaUnit(d_model, d_state)
        self.cross_attention = AsymmetricCrossAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(0.1),
        )
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(d_model, d_model // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(d_model // 8, d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.spatial_branch(x)
        spatial = self.norm1(spatial)
        spectral = self.spectral_branch(x)
        spectral = self.norm2(spectral)
        attn_output = self.cross_attention(spatial, spectral)
        attn_output = self.norm3(attn_output)
        combined = torch.cat([spatial, attn_output], dim=-1)
        gate = self.fusion_gate(combined)
        fused = self.fusion(combined)
        fused = fused * gate
        fused_t = fused.transpose(-1, -2)
        channel_weights = self.channel_attention(fused_t)
        fused_t = fused_t * channel_weights
        fused = fused_t.transpose(-1, -2)
        return fused + x

    def get_attention_weights(self):

        return self.cross_attention.attention_weights


class CrossModalMamba(nn.Module):
    def __init__(
        self,
        in_channels: int,
        d_model: int = 256,
        depth: int = 4,
        d_state: int = 16,
        num_heads: int = 8,
    ):

        super().__init__()
        self.d_model = d_model
        self.depth = depth
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=1),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )
        self.blocks = nn.ModuleList(
            [
                CrossModalMambaBlock(d_model, d_state, num_heads)
                for _ in range(depth)
            ]
        )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.feature_integration = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model, d_model // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 8, d_model, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        b, c, h, w = x.shape
        identity = x
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        for block, norm in zip(self.blocks, self.layer_norms):
            x = norm(x + block(x))
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x = self.feature_integration(x)
        context = self.global_context(x)
        x = x * context
        x = x + identity
        return x

    def get_attention_weights(self) -> List[torch.Tensor]:

        attention_weights = []
        for block in self.blocks:
            weights = block.get_attention_weights()
            if weights is not None:
                attention_weights.append(weights)
        return attention_weights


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


class SSAMamba(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = CrossModalMamba(
            in_channels=in_channels, d_model=256, depth=4, d_state=16, num_heads=8
        )
        self.classifier = self._create_classifier(256, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SSAMamba(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "SSA-Mamba",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
