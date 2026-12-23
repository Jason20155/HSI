# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""HiMamba2 for hyperspectral image classification on Linux/CUDA."""

import torch
from mamba_ssm import Mamba2
from torch import nn


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=4, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class MultiScaleModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch_channels = out_channels // 3
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.GELU(),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.GELU(),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels - 2 * branch_channels,
                5,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels - 2 * branch_channels),
            nn.GELU(),
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        return torch.cat([b1, b2, b3], dim=1)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Stage(nn.Module):
    def __init__(self, width, depth, state, head):
        super().__init__()
        self.layers = nn.ModuleList(
            Mamba2(d_model=width, d_state=state, d_conv=4, expand=2, headdim=head)
            for _ in range(depth)
        )
        self.paths = nn.ModuleList(
            DropPath(0.1 * i / (depth - 1)) for i in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.cbam = CBAM(width)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        for layer, path in zip(self.layers, self.paths):
            # Eq. 13 applies DropPath to the weighted sum.
            tokens = path(0.8 * tokens + 0.2 * layer(tokens))
        features = self.norm(tokens).transpose(1, 2).reshape(b, c, h, w)
        return self.cbam(features)


class HiMamba2(nn.Module):
    """Return center logits by default; dense=True preserves every location."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.patch_embed = nn.Sequential(
            MultiScaleModule(in_channels, 192), nn.Dropout2d(0.1)
        )
        self.stage1 = Stage(192, 4, 32, 32)
        self.downsample = nn.Sequential(
            nn.AvgPool2d(2, 2),
            nn.Conv2d(192, 384, 1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )
        self.stage2 = Stage(384, 6, 64, 64)
        self.up = nn.ConvTranspose2d(384, 192, 2, stride=2, bias=False)
        self.refine = nn.Sequential(nn.BatchNorm2d(192), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Conv2d(384, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )
        self.final_norm = nn.LayerNorm(192)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x, *, dense=False):
        h, w = x.shape[-2:]
        if min(h, w) < 2:
            raise ValueError("Both patch dimensions must be at least 2.")
        shallow = self.stage1(self.patch_embed(x))
        deep = self.stage2(self.downsample(shallow))
        # Select output padding for odd patch sizes without creating new weights.
        restored = self.refine(self.up(deep, output_size=(h, w)))
        fused = self.fusion(torch.cat([shallow, restored], dim=1))
        features = self.final_norm(fused.permute(0, 2, 3, 1))
        if not dense:
            features = features[:, h // 2, w // 2]
        logits = self.classifier(features)
        return logits.permute(0, 3, 1, 2).contiguous() if dense else logits


def self_test():
    from importlib.metadata import version

    if not torch.cuda.is_available():
        raise RuntimeError("The official Mamba2 test requires CUDA.")
    print(
        "PyTorch",
        torch.__version__,
        "CUDA",
        torch.version.cuda,
        "mamba-ssm",
        version("mamba-ssm"),
        torch.cuda.get_device_name(0),
    )
    torch.manual_seed(42)
    model = HiMamba2(144, 15).cuda().eval()
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    with torch.no_grad():
        for h, w in [(5, 5), (6, 8), (7, 7), (5, 6)]:
            x = torch.randn(2, 144, h, w, device="cuda")
            dense = model(x, dense=True)
            logits = model(x)
            if dense.shape != (2, 15, h, w) or not torch.isfinite(dense).all():
                raise RuntimeError(f"Invalid dense logits for {h} x {w}")
            torch.testing.assert_close(
                logits, dense[:, :, h // 2, w // 2], atol=1e-4, rtol=1e-4
            )
            print(h, w, "dense and center OK")
    model.train()
    x = torch.randn(4, 144, 7, 7, device="cuda")
    loss = nn.functional.cross_entropy(model(x), torch.arange(4, device="cuda"))
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and (
            param.grad is None or not torch.isfinite(param.grad).all()
        ):
            raise RuntimeError(f"Invalid gradient: {name}")
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    print("HiMamba2 CUDA forward/backward OK", loss.item())


if __name__ == "__main__":
    self_test()
