# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""DisentangledMamba patch classifier for hyperspectral images."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DisentangledMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=4, expand_factor=1.5):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(d_model * expand_factor)
        self.d_half = self.d_inner // 2
        self.norm = nn.LayerNorm(d_model)
        self.adaptive_weight = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 2),
            nn.Sigmoid(),
        )
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d_spectral = nn.Conv1d(
            self.d_half,
            self.d_half,
            kernel_size=7,
            padding=3,
            groups=self.d_half,
            bias=False,
        )
        self.conv1d_spatial = nn.Conv1d(
            self.d_half,
            self.d_half,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=self.d_half,
            bias=False,
        )
        self.conv_norm_spectral = nn.BatchNorm1d(self.d_half)
        self.conv_norm_spatial = nn.BatchNorm1d(self.d_half)
        A_init = -torch.exp(torch.randn(self.d_half, d_state) * 0.01)
        self.register_buffer("A_spectral", A_init)
        self.register_buffer("A_spatial", A_init.clone())
        self.D_spectral = nn.Parameter(torch.ones(self.d_half) * 0.1)
        self.D_spatial = nn.Parameter(torch.ones(self.d_half) * 0.1)
        self.BC_proj_spectral = nn.Linear(self.d_half, d_state * 2, bias=False)
        self.BC_proj_spatial = nn.Linear(self.d_half, d_state * 2, bias=False)
        self.dt_proj_spectral = nn.Linear(self.d_half, self.d_half, bias=True)
        self.dt_proj_spatial = nn.Linear(self.d_half, self.d_half, bias=True)
        self.cross_attn_spectral = nn.Linear(self.d_half, self.d_half, bias=False)
        self.cross_attn_spatial = nn.Linear(self.d_half, self.d_half, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(0.1)
        self._reset_parameters()

    def _reset_parameters(self):

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.orthogonal_(param, gain=0.1)
            elif "bias" in name:
                nn.init.zeros_(param)
        with torch.no_grad():
            self.dt_proj_spectral.bias.fill_(-2.0)
            self.dt_proj_spatial.bias.fill_(-2.0)

    def stable_ssm(self, x, A, D_param, BC_proj, dt_proj, conv1d, conv_norm):

        B, L, D_dim = x.shape
        x_transposed = x.transpose(1, 2)
        x_conv = conv1d(x_transposed)
        if x_conv.size(2) != L:
            x_conv = F.interpolate(x_conv, size=L, mode="linear", align_corners=False)
        x_conv = conv_norm(x_conv)
        x_conv = x_conv.transpose(1, 2)
        x_conv = F.silu(x_conv)
        BC = BC_proj(x_conv)
        B_param, C = BC.chunk(2, dim=-1)
        B_param = F.normalize(B_param, p=2, dim=-1) * math.sqrt(self.d_state) * 0.5
        C = F.normalize(C, p=2, dim=-1) * math.sqrt(self.d_state) * 0.5
        delta = dt_proj(x_conv)
        delta = F.softplus(delta + 2.0)
        delta = torch.clamp(delta, min=0.001, max=0.1)
        deltaA = torch.exp(torch.clamp(delta.unsqueeze(-1) * A, min=-5.0, max=0.0))
        deltaB = delta.unsqueeze(-1) * B_param.unsqueeze(2)
        h = torch.zeros(B, D_dim, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for i in range(L):
            h = deltaA[:, i] * h + deltaB[:, i] * x_conv[:, i].unsqueeze(-1)
            h = torch.clamp(h, min=-5.0, max=5.0)
            y = torch.einsum("bdn,bn->bd", h, C[:, i])
            y = torch.clamp(y, min=-5.0, max=5.0)
            ys.append(y)
        y = torch.stack(ys, dim=1)
        D_eff = torch.tanh(D_param) * 0.5
        y = y + x_conv * D_eff.view(1, 1, -1)
        y = torch.clamp(y, min=-5.0, max=5.0)
        return y

    def forward(self, x):
        residual = x
        x = self.norm(x)
        adaptive_w = self.adaptive_weight(x.mean(dim=1))
        adaptive_w = adaptive_w / (adaptive_w.sum(dim=-1, keepdim=True) + 1e-08)
        w_spectral = adaptive_w[:, 0:1].unsqueeze(1)
        w_spatial = adaptive_w[:, 1:2].unsqueeze(1)
        x_proj = self.in_proj(x)
        x_proj = torch.clamp(x_proj, min=-10.0, max=10.0)
        x_proj, gate = x_proj.chunk(2, dim=-1)
        x_spectral, x_spatial = x_proj.chunk(2, dim=-1)
        y_spectral = self.stable_ssm(
            x_spectral,
            self.A_spectral,
            self.D_spectral,
            self.BC_proj_spectral,
            self.dt_proj_spectral,
            self.conv1d_spectral,
            self.conv_norm_spectral,
        )
        y_spatial = self.stable_ssm(
            x_spatial,
            self.A_spatial,
            self.D_spatial,
            self.BC_proj_spatial,
            self.dt_proj_spatial,
            self.conv1d_spatial,
            self.conv_norm_spatial,
        )
        y_spectral_cross = torch.tanh(self.cross_attn_spectral(y_spatial)) * 0.2
        y_spatial_cross = torch.tanh(self.cross_attn_spatial(y_spectral)) * 0.2
        y_spectral = y_spectral + y_spectral_cross
        y_spatial = y_spatial + y_spatial_cross
        y_spectral = y_spectral * w_spectral
        y_spatial = y_spatial * w_spatial
        y = torch.cat([y_spectral, y_spatial], dim=-1)
        y = torch.clamp(y, min=-10.0, max=10.0)
        gate = torch.clamp(gate, min=-10.0, max=10.0)
        y = y * torch.sigmoid(gate)
        out = self.out_proj(y)
        out = torch.clamp(out, min=-10.0, max=10.0)
        out = self.dropout(out)
        return residual + out * 0.1


class DisentangledMambaBackbone(nn.Module):
    def __init__(self, in_channels, d_model=256, depth=6, d_state=64):
        super().__init__()
        self.d_model = d_model
        self.depth = depth
        self.in_channels = in_channels
        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, d_model // 4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(d_model // 4),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, d_model // 4, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(d_model // 4),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.Conv2d(in_channels, d_model // 4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(d_model // 4),
                    nn.GELU(),
                    nn.Conv2d(d_model // 4, d_model // 4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(d_model // 4),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        in_channels,
                        kernel_size=5,
                        padding=2,
                        groups=in_channels,
                        bias=False,
                    ),
                    nn.BatchNorm2d(in_channels),
                    nn.GELU(),
                    nn.Conv2d(in_channels, d_model // 4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(d_model // 4),
                    nn.GELU(),
                ),
            ]
        )
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
        )
        self.mamba_layers = nn.ModuleList(
            [
                DisentangledMambaBlock(
                    d_model, d_state=d_state, d_conv=4, expand_factor=1.5
                )
                for _ in range(depth)
            ]
        )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    def _init_weights(self, m):

        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(
                m.weight, mode="fan_out", nonlinearity="relu", a=0.01
            )
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        multi_scale_features = [proj(x) for proj in self.input_proj]
        x = torch.cat(multi_scale_features, dim=1)
        x = self.feature_fusion(x)
        x = torch.clamp(x, min=-10.0, max=10.0)
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, self.d_model)
        for mamba_layer, norm in zip(self.mamba_layers, self.layer_norms):
            x = mamba_layer(x)
            x = norm(x)
            x = torch.clamp(x, min=-10.0, max=10.0)
        x = self.final_norm(x)
        return x.reshape(B, H, W, self.d_model).permute(0, 3, 1, 2)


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


class DisentangledMamba(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = DisentangledMambaBackbone(
            in_channels=in_channels, d_model=256, depth=6, d_state=32
        )
        self.classifier = self._create_classifier(256, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DisentangledMamba(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "DisentangledMamba",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
