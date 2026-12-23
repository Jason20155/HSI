# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""DepthwiseMamba patch classifier for hyperspectral images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSpectralSpatialBlock(nn.Module):
    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 3, expand: int = 2
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt = nn.Parameter(torch.randn(self.d_inner))
        self.A = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv_small = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner,
            bias=False,
        )
        self.conv_large = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=5,
            padding=2,
            groups=self.d_inner,
            bias=False,
        )
        self.conv_gate = nn.Parameter(torch.ones(2) * 0.5)
        self.act = nn.SiLU()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(self.d_inner, self.d_inner // 16, 1),
            nn.SiLU(),
            nn.Conv1d(self.d_inner // 16, self.d_inner, 1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(0.05)
        self._init_weights()

    def _init_weights(self):

        with torch.no_grad():
            nn.init.uniform_(self.dt, -0.01, 0.01)
            nn.init.normal_(self.A, mean=-0.5, std=0.05)
            nn.init.normal_(self.B, std=0.01)
            nn.init.normal_(self.C, std=0.01)
            nn.init.constant_(self.D, 1.0)
        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        nn.init.kaiming_normal_(self.conv_small.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.conv_large.weight, mode="fan_out")

    def _ssm(self, x: torch.Tensor) -> torch.Tensor:

        B, L, D = x.shape
        dt = F.softplus(self.dt) * 0.1
        A = -F.softplus(self.A)
        dA = torch.exp(dt.unsqueeze(-1) * A)
        dB = dt.unsqueeze(-1) * self.B
        h = x.unsqueeze(-1) * dB.unsqueeze(0).unsqueeze(0)
        h = h * dA.unsqueeze(0).unsqueeze(0)
        h = torch.sum(h * self.C.unsqueeze(0).unsqueeze(0), dim=-1)
        return h + x * self.D.unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x_t = x.transpose(-1, -2)
        conv_s = self.act(self.conv_small(x_t))
        conv_l = self.act(self.conv_large(x_t))
        gate_weights = F.softmax(self.conv_gate, dim=0)
        x_conv = conv_s * gate_weights[0] + conv_l * gate_weights[1]
        x_conv = x_conv * self.se(x_conv)
        x_conv = x_conv.transpose(-1, -2)
        x_ssm = self._ssm(x)
        x = self.act(z) * (x_conv + x_ssm)
        x = self.dropout(x)
        x = self.out_proj(x)
        return skip + x

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_state={self.d_state}, d_inner={self.d_inner}"


class DepthwiseMambaBlock(nn.Module):
    def __init__(self, d_model, groups=8, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.groups = groups
        assert d_model % groups == 0
        self.group_size = d_model // groups
        self.group_mambas = nn.ModuleList(
            [
                DepthwiseSpectralSpatialBlock(self.group_size, d_state)
                for _ in range(groups)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(0.05),
        )

    def forward(self, x):
        splits = torch.split(x, self.group_size, dim=-1)
        outputs = [mamba(split) for mamba, split in zip(self.group_mambas, splits)]
        x = torch.cat(outputs, dim=-1)
        x = x + self.mlp(self.norm(x))
        return x


class DepthwiseMambaBackbone(nn.Module):
    def __init__(self, in_channels, d_model=256, depth=5, groups=8, d_state=20):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
            nn.Conv2d(
                d_model // 2,
                d_model // 2,
                kernel_size=3,
                padding=1,
                groups=d_model // 2,
                bias=False,
            ),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
        )
        self.blocks = nn.ModuleList(
            [DepthwiseMambaBlock(d_model, groups, d_state) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_drop = nn.Dropout(0.05)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x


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


class DepthwiseMamba(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = DepthwiseMambaBackbone(
            in_channels=in_channels, d_model=256, depth=4, groups=8
        )
        self.classifier = self._create_classifier(256, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthwiseMamba(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "DepthwiseMamba",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
