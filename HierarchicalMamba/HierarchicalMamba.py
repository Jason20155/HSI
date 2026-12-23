# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT

"""HierarchicalMamba for hyperspectral patch classification. DOI: 10.1109/TGRS.2026.3658667."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class HierarchicalMambaBlock(nn.Module):
    """Three projection branches sharing a gated dual transition."""

    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.A = nn.Parameter(torch.randn(d_model, d_state))
        self.B = nn.Parameter(torch.randn(d_model, d_state))
        self.C = nn.Parameter(torch.randn(d_model, d_state))
        self.D = nn.Parameter(torch.randn(d_model))
        self.dt = nn.Parameter(torch.randn(d_model))
        self.state_gate = nn.Sequential(nn.Linear(d_model, d_state), nn.Sigmoid())
        self.multi_scale_projections = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), activation())
            for activation in (nn.GELU, nn.ReLU, nn.GELU)
        ])
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 4), nn.GELU(),
            nn.Linear(d_model // 4, d_model), nn.Sigmoid(),
        )
        self.scale_weights = nn.Parameter(torch.ones(3))
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model),
        )
        self._init_weights()

    def _init_weights(self):
        """Initialize the state parameters and branch projections."""
        with torch.no_grad():
            nn.init.normal_(self.A, mean=-0.5, std=0.1)
            nn.init.normal_(self.B, mean=0.0, std=0.1)
            nn.init.normal_(self.C, mean=0.0, std=0.1)
            nn.init.normal_(self.D, mean=1.0, std=0.1)
            nn.init.normal_(self.dt, mean=0.0, std=0.1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """Fuse branch outputs and add the inner residual."""
        residual = x
        multi_scale_features = []
        for proj in self.multi_scale_projections:
            projected = proj(x)
            ssm_out = self._ssm_computation(projected)
            multi_scale_features.append(ssm_out)
        weights = F.softmax(self.scale_weights, dim=0)
        weighted_features = [feat * weight for feat, weight in zip(multi_scale_features, weights)]
        combined = torch.cat(weighted_features, dim=-1)
        fused = self.fusion(combined)
        attention = self.attention(fused)
        enhanced = fused * attention
        return enhanced + residual

    def _ssm_computation(self, x):
        """Apply the same A twice per token, with a gated back-projection."""
        state_gate = self.state_gate(x)
        h = x * torch.exp(self.dt[None, None, :])
        h_state = torch.einsum('bld,de->ble', h, self.A)
        h_gated = h_state * state_gate
        h_proj = torch.einsum('ble,de->bld', h_gated, self.B)
        h_state_out = torch.einsum('bld,de->ble', h_proj, self.A)
        h_out = torch.einsum('ble,de->bld', h_state_out, self.C)
        h_direct = x * self.D[None, None, :]
        return h_out + h_direct


class HierarchicalMambaBackbone(nn.Module):
    """Map a spectral patch to a spatial feature map."""

    def __init__(self, in_channels, d_model=256, num_levels=3, d_state=16, dropout=0.5):
        super().__init__()
        self.d_model = d_model
        self.num_levels = num_levels
        self.block_dropout = nn.Dropout(dropout)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 4, kernel_size=1),
            nn.BatchNorm2d(d_model // 4), nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 4, d_model // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model // 2), nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model), nn.ReLU(inplace=True),
        )
        self.levels = nn.ModuleList([HierarchicalMambaBlock(d_model, d_state=d_state) for _ in range(num_levels)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_levels)])
        self.output_proj = nn.Sequential(nn.Conv2d(d_model, d_model, kernel_size=1), nn.BatchNorm2d(d_model), nn.ReLU(inplace=True))
        self._init_weights()

    def _init_weights(self):
        """Initialize convolution and projection layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """Flatten in row-major order, apply the levels and restore spatial axes."""
        b, c, h, w = x.shape
        x = self.input_proj(x)
        x_seq = x.permute(0, 2, 3, 1).reshape(b, h * w, self.d_model)
        current = x_seq
        for level, norm in zip(self.levels, self.layer_norms):
            normalized = norm(current)
            level_out = level(normalized)
            current = current + self.block_dropout(level_out)
        x = current.reshape(b, h, w, self.d_model).permute(0, 3, 1, 2)
        x = self.output_proj(x)
        return x


class HierarchicalMamba(nn.Module):
    """Classify [batch, in_channels, height, width] patches into raw class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.backbone = HierarchicalMambaBackbone(
            in_channels, d_model=256, num_levels=3, d_state=16, dropout=dropout
        )
        # Identity slots keep existing classifier checkpoint keys compatible.
        self.classifier = nn.Sequential(
            nn.Identity(), nn.Linear(256, 512), nn.BatchNorm1d(512),
            nn.ReLU(inplace=True), nn.Identity(), nn.Linear(512, 256),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Linear(256, num_classes)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        """Keep the initialization order of the standalone training version."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)
        return self.classifier(features)


    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HierarchicalMamba(in_channels=200, num_classes=16).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(8, 200, 7, 7, device=device))
    if logits.shape != (8, 16) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid classifier output")
    print(f"HierarchicalMamba | {device} | {model.count_parameters():,} parameters | {logits.shape} | OK")
