# Copyright (c) 2026 Jason20155
# SPDX-License-Identifier: MIT
"""MSDANet patch classifier for hyperspectral images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBackbone(nn.Module):
    def __init__(self, in_channels: int, architecture: str = "simple"):
        super(CNNBackbone, self).__init__()
        architectures = {"cnn_msdanet": self._create_msdanet}
        self.features = architectures[architecture](in_channels)
        self._initialize_weights()

    def _create_msdanet(self, in_channels: int) -> nn.Module:

        model = MSDANetBackbone(in_channels=in_channels)
        return model

    def _initialize_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels * 2, channels // reduction),
            nn.BatchNorm1d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(channels // reduction, channels),
            nn.BatchNorm1d(channels),
            nn.Sigmoid(),
        )
        self.freq_attention = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        spatial_out = torch.cat([avg_out, max_out], dim=1)
        spatial_attention = self.fc(spatial_out).view(b, c, 1, 1)
        x_freq = torch.fft.fft2(x, norm="ortho")
        freq_features = torch.mean(torch.abs(x_freq), dim=(2, 3))
        freq_attention = self.freq_attention(freq_features).view(b, c, 1, 1)
        attention = spatial_attention + freq_attention
        return x * attention.expand_as(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv_3 = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.conv_5 = nn.Conv2d(2, 1, kernel_size=5, padding=2)
        self.conv_7 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.bn = nn.BatchNorm2d(3)
        self.act = nn.ReLU(inplace=True)
        self.fusion = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=1), nn.BatchNorm2d(1), nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn_3 = self.conv_3(x_cat)
        attn_5 = self.conv_5(x_cat)
        attn_7 = self.conv_7(x_cat)
        attn = torch.cat([attn_3, attn_5, attn_7], dim=1)
        attn = self.bn(attn)
        attn = self.act(attn)
        attn = self.fusion(attn)
        return x * attn


class DualAttentionBlock(nn.Module):
    def __init__(self, channels):
        super(DualAttentionBlock, self).__init__()
        self.channel_attention = SEModule(channels)
        self.spatial_attention = SpatialAttention()
        self.fusion_weights = nn.Parameter(torch.ones(2))
        self.softmax = nn.Softmax(dim=0)
        self.enhance = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        ca_out = self.channel_attention(x)
        sa_out = self.spatial_attention(x)
        weights = self.softmax(self.fusion_weights)
        out = weights[0] * ca_out + weights[1] * sa_out
        out = self.enhance(out)
        return out


class MultiscaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiscaleBlock, self).__init__()
        mid_channels = out_channels // 4
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_dilation = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.non_local = NonLocalBlock(mid_channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 5, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        bd = self.branch_dilation(x)
        b_nl = self.non_local(b1)
        out = torch.cat([b1, b3, b5, bd, b_nl], dim=1)
        return self.fusion(out)


class NonLocalBlock(nn.Module):
    def __init__(self, in_channels):
        super(NonLocalBlock, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = in_channels // 2
        self.g = nn.Conv2d(self.in_channels, self.inter_channels, kernel_size=1)
        self.theta = nn.Conv2d(self.in_channels, self.inter_channels, kernel_size=1)
        self.phi = nn.Conv2d(self.in_channels, self.inter_channels, kernel_size=1)
        self.W = nn.Sequential(
            nn.Conv2d(self.inter_channels, self.in_channels, kernel_size=1),
            nn.BatchNorm2d(self.in_channels),
        )
        nn.init.constant_(self.W[1].weight, 0)
        nn.init.constant_(self.W[1].bias, 0)

    def forward(self, x):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)
        f_div_C = F.softmax(f, dim=-1)
        y = torch.matmul(f_div_C, g_x)
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y)
        z = W_y + x
        return z


class MSDANetBackbone(nn.Module):
    def __init__(self, in_channels=200):
        super(MSDANetBackbone, self).__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.channel_adjust1 = nn.Conv2d(64, 128, kernel_size=1)
        self.channel_adjust2 = nn.Conv2d(128, 256, kernel_size=1)
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.attention1 = DualAttentionBlock(128)
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.attention2 = DualAttentionBlock(256)
        self.multiscale = MultiscaleBlock(256, 256)
        self.fusion = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.attention3 = DualAttentionBlock(512)
        self.final = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.init_conv(x)
        identity1 = self.channel_adjust1(x)
        x = self.stage1(x)
        x = self.attention1(x)
        x = x + identity1
        identity2 = self.channel_adjust2(x)
        x = self.stage2(x)
        x = self.attention2(x)
        x = x + identity2
        x = self.multiscale(x)
        x = self.fusion(x)
        x = self.attention3(x)
        x = self.final(x)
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


class MSDANet(BaseBackboneModel):
    """Map [batch, bands, height, width] patches to unnormalized class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.5):
        super().__init__(in_channels, num_classes, dropout)
        self.backbone = CNNBackbone(in_channels=in_channels, architecture="cnn_msdanet")
        self.classifier = self._create_classifier(512, num_classes, dropout)
        self._initialize_weights()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MSDANet(in_channels=144, num_classes=15).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 144, 5, 5, device=device))
    assert logits.shape == (2, 15) and torch.isfinite(logits).all()
    print(
        "MSDANet",
        device,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        logits.shape,
        "OK",
    )
