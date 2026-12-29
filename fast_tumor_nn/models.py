"""
fast_tumor_nn/models.py
=======================
Four peer-reviewed, fast, non-SNN medical image segmentation architectures
with multi-task tumor classification and optional clinical/statistical FiLM fusion:

1. NNUNetResSE        (nnU-Net-Lite: Residual SE-UNet + ASPP + Deep Supervision)
2. AttentionUNetPP    (Nested Dense Attention UNet++ with Spatial Attention Gates)
3. EfficientNetCBAM   (ImageNet-Pretrained EfficientNet-B0 + CBAM FPN-UNet)
4. ResNet34TransUNet  (ImageNet-Pretrained ResNet-34 + 2D Transformer Bottleneck + scSE Decoder)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


# =============================================================================
# Shared Building Blocks
# =============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Channel Attention (Hu et al., CVPR 2018)."""
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class SCSEBlock(nn.Module):
    """Concurrent Spatial and Channel Squeeze-and-Excitation (Roy et al., MICCAI 2018)."""
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        self.cSE = SEBlock(ch, reduction)
        self.sSE = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cSE(x) + x * self.sSE(x)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg_out + max_out)
        avg_sp = x.mean(dim=1, keepdim=True)
        max_sp, _ = x.max(dim=1, keepdim=True)
        sp = torch.sigmoid(self.spatial(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sp


class ClinicalFiLM(nn.Module):
    """Feature-wise Linear Modulation (FiLM) conditioning bottleneck features on clinical/statistical covariates."""
    def __init__(self, feat_ch: int, clin_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(clin_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, feat_ch * 2),
        )
        # Initialize near identity so zero clinical vector leaves features untouched
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, clin: Optional[torch.Tensor]) -> torch.Tensor:
        if clin is None:
            return feat
        gb = self.net(clin)
        gamma, beta = gb.chunk(2, dim=-1)
        return feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class ResConvBlock(nn.Module):
    """Residual Conv Block with InstanceNorm2d + LeakyReLU (nnU-Net MRI standard) + optional SE."""
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm2d(out_ch, affine=True))
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.skip(x))


class ASPPModule(nn.Module):
    """Lightweight Atrous Spatial Pyramid Pooling for multi-scale tumor context."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 4
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.InstanceNorm2d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False), nn.InstanceNorm2d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False), nn.InstanceNorm2d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, mid, 1, bias=False), nn.LeakyReLU(0.01, inplace=True))
        self.proj = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        p4 = F.interpolate(self.b4(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), p4], dim=1))


class AttentionGate(nn.Module):
    """Additive Spatial Attention Gate (Oktay et al., Attention U-Net, MIDL 2018)."""
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x = nn.Sequential(nn.Conv2d(f_l, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(f_int, 1, 1, bias=True), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        att = self.psi(self.W_g(g) + self.W_x(x))
        return x * att


# =============================================================================
# Model 1: nnU-Net-Lite (Residual SE-UNet + ASPP + Deep Supervision)
# =============================================================================

class NNUNetResSE(nn.Module):
    """
    Fast nnU-Net-inspired Residual SE-UNet with ASPP bottleneck,
    InstanceNorm2d (robust to MRI scanner contrast shifts), deep supervision,
    clinical FiLM conditioning, and 4-class tumor classification head.
    """
    def __init__(self, in_ch: int = 3, num_classes: int = 4, base: int = 32, clin_dim: int = 12):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 10
        self.enc1 = ResConvBlock(in_ch, c1)
        self.enc2 = ResConvBlock(c1, c2)
        self.enc3 = ResConvBlock(c2, c3)
        self.enc4 = ResConvBlock(c3, c4, dropout=0.1)
        self.pool = nn.MaxPool2d(2)

        self.bot = nn.Sequential(ResConvBlock(c4, c5, dropout=0.15), ASPPModule(c5, c5))
        self.film = ClinicalFiLM(c5, clin_dim)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(c5, 128), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        self.up4 = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.dec4 = ResConvBlock(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = ResConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ResConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ResConvBlock(c1 * 2, c1)

        self.out_head = nn.Conv2d(c1, 1, 1)
        self.ds2 = nn.Conv2d(c2, 1, 1)
        self.ds3 = nn.Conv2d(c3, 1, 1)

    def forward(self, x: torch.Tensor, clin: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.film(self.bot(self.pool(e4)), clin)
        cls_logits = self.cls_head(b)

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        mask_logits = self.out_head(d1)
        out = {"mask_logits": mask_logits, "cls_logits": cls_logits}
        if self.training:
            out["ds_logits"] = [
                F.interpolate(self.ds2(d2), size=(H, W), mode="bilinear", align_corners=False),
                F.interpolate(self.ds3(d3), size=(H, W), mode="bilinear", align_corners=False),
            ]
        return out


# =============================================================================
# Model 2: Attention-UNet++ (Nested Dense Skip Attention U-Net)
# =============================================================================

class AttentionUNetPP(nn.Module):
    """
    Nested Dense Attention U-Net++ (Zhou et al. 2018 + Oktay et al. 2018)
    with additive spatial attention gates on skip pathways and deep supervision.
    """
    def __init__(self, in_ch: int = 3, num_classes: int = 4, base: int = 28, clin_dim: int = 12):
        super().__init__()
        nb = [base, base * 2, base * 4, base * 8, base * 10]
        self.pool = nn.MaxPool2d(2)

        # Encoder backbone
        self.c0_0 = ResConvBlock(in_ch, nb[0])
        self.c1_0 = ResConvBlock(nb[0], nb[1])
        self.c2_0 = ResConvBlock(nb[1], nb[2])
        self.c3_0 = ResConvBlock(nb[2], nb[3], dropout=0.1)
        self.c4_0 = ResConvBlock(nb[3], nb[4], dropout=0.15)

        self.film = ClinicalFiLM(nb[4], clin_dim)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(nb[4], 128), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        # Attention gates for main decoder skips
        self.att3 = AttentionGate(nb[4], nb[3], nb[3] // 2)
        self.att2 = AttentionGate(nb[3], nb[2], nb[2] // 2)
        self.att1 = AttentionGate(nb[2], nb[1], nb[1] // 2)
        self.att0 = AttentionGate(nb[1], nb[0], nb[0] // 2)

        # Nested dense skip blocks
        self.c0_1 = ResConvBlock(nb[0] + nb[1], nb[0], use_se=False)
        self.c1_1 = ResConvBlock(nb[1] + nb[2], nb[1], use_se=False)
        self.c2_1 = ResConvBlock(nb[2] + nb[3], nb[2], use_se=False)
        self.c3_1 = ResConvBlock(nb[3] + nb[4], nb[3])

        self.c0_2 = ResConvBlock(nb[0] * 2 + nb[1], nb[0], use_se=False)
        self.c1_2 = ResConvBlock(nb[1] * 2 + nb[2], nb[1], use_se=False)
        self.c2_2 = ResConvBlock(nb[2] * 2 + nb[3], nb[2])

        self.c0_3 = ResConvBlock(nb[0] * 3 + nb[1], nb[0], use_se=False)
        self.c1_3 = ResConvBlock(nb[1] * 3 + nb[2], nb[1])

        self.c0_4 = ResConvBlock(nb[0] * 4 + nb[1], nb[0])

        self.final1 = nn.Conv2d(nb[0], 1, 1)
        self.final2 = nn.Conv2d(nb[0], 1, 1)
        self.final3 = nn.Conv2d(nb[0], 1, 1)
        self.final4 = nn.Conv2d(nb[0], 1, 1)

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, clin: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x0_0 = self.c0_0(x)
        x1_0 = self.c1_0(self.pool(x0_0))
        x0_1 = self.c0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.c2_0(self.pool(x1_0))
        x1_1 = self.c1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.c0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.c3_0(self.pool(x2_0))
        x2_1 = self.c2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.c1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.c0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))

        x4_0 = self.film(self.c4_0(self.pool(x3_0)), clin)
        cls_logits = self.cls_head(x4_0)

        x3_1 = self.c3_1(torch.cat([self.att3(x4_0, x3_0), self._up(x4_0, x3_0)], dim=1))
        x2_2 = self.c2_2(torch.cat([self.att2(x3_1, x2_0), x2_1, self._up(x3_1, x2_0)], dim=1))
        x1_3 = self.c1_3(torch.cat([self.att1(x2_2, x1_0), x1_1, x1_2, self._up(x2_2, x1_0)], dim=1))
        x0_4 = self.c0_4(torch.cat([self.att0(x1_3, x0_0), x0_1, x0_2, x0_3, self._up(x1_3, x0_0)], dim=1))

        o4 = self.final4(x0_4)
        o3 = self.final3(x0_3)
        o2 = self.final2(x0_2)
        out = {"mask_logits": (o4 * 0.6 + o3 * 0.25 + o2 * 0.15), "cls_logits": cls_logits}
        if self.training:
            out["ds_logits"] = [o3, o2, self.final1(x0_1)]
        return out


# =============================================================================
# Model 3: Pretrained EfficientNet-B0 + CBAM FPN-UNet
# =============================================================================

class DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, attn: str = "cbam"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        if attn == "cbam":
            self.att = CBAMBlock(out_ch)
        elif attn == "scse":
            self.att = SCSEBlock(out_ch)
        else:
            self.att = nn.Identity()

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.att(self.conv(x))


class EfficientNetCBAMUNet(nn.Module):
    """
    Ultra-fast ImageNet-pretrained EfficientNet-B0 encoder paired with
    CBAM-gated multi-scale FPN-UNet decoder + clinical FiLM fusion.
    """
    def __init__(self, num_classes: int = 4, pretrained: bool = True, clin_dim: int = 12):
        super().__init__()
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        enc = tvm.efficientnet_b0(weights=weights).features
        # Multi-scale tap points:
        # s1: idx 0..1 -> 16ch, H/2
        # s2: idx 2    -> 24ch, H/4
        # s3: idx 3    -> 40ch, H/8
        # s4: idx 4..5 -> 112ch, H/16
        # s5: idx 6..8 -> 1280ch, H/32
        self.s1 = nn.Sequential(enc[0], enc[1])
        self.s2 = enc[2]
        self.s3 = enc[3]
        self.s4 = nn.Sequential(enc[4], enc[5])
        self.s5 = nn.Sequential(enc[6], enc[7], enc[8])

        self.bot_proj = nn.Sequential(
            nn.Conv2d(1280, 320, 1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True),
            CBAMBlock(320),
        )
        self.film = ClinicalFiLM(320, clin_dim)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(320, 128), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        self.d4 = DecoderStage(320, 112, 160, attn="cbam")
        self.d3 = DecoderStage(160, 40, 96, attn="cbam")
        self.d2 = DecoderStage(96, 24, 64, attn="cbam")
        self.d1 = DecoderStage(64, 16, 32, attn="cbam")
        self.d0 = nn.Sequential(
            nn.Conv2d(32 + 3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        self.ds2 = nn.Conv2d(64, 1, 1)
        self.ds3 = nn.Conv2d(96, 1, 1)

        # Register ImageNet normalization buffers
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, clin: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        xn = (x - self.im_mean) / self.im_std
        f1 = self.s1(xn)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        f5 = self.s5(f4)

        b = self.film(self.bot_proj(f5), clin)
        cls_logits = self.cls_head(b)

        u4 = self.d4(b, f4)
        u3 = self.d3(u4, f3)
        u2 = self.d2(u3, f2)
        u1 = self.d1(u2, f1)
        u0 = F.interpolate(u1, size=(H, W), mode="bilinear", align_corners=False)
        mask_logits = self.d0(torch.cat([u0, x], dim=1))

        out = {"mask_logits": mask_logits, "cls_logits": cls_logits}
        if self.training:
            out["ds_logits"] = [
                F.interpolate(self.ds2(u2), size=(H, W), mode="bilinear", align_corners=False),
                F.interpolate(self.ds3(u3), size=(H, W), mode="bilinear", align_corners=False),
            ]
        return out


# =============================================================================
# Model 4: Hybrid CNN-Transformer (ResNet34-TransUNet + scSE Decoder)
# =============================================================================

class TransformerBottleneck2D(nn.Module):
    """
    2D Multi-Head Self-Attention Bottleneck (Chen et al., TransUNet 2021).
    Captures long-range global whole-brain context (left/right hemisphere symmetry!).
    """
    def __init__(self, dim: int, num_heads: int = 8, depth: int = 2, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def _build_2d_sincos(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        quarter = dim // 4
        omega = torch.exp(torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, quarter - 1)))
        py = yy.reshape(-1, 1) * omega.reshape(1, -1)
        px = xx.reshape(-1, 1) * omega.reshape(1, -1)
        pe = torch.cat([torch.sin(py), torch.cos(py), torch.sin(px), torch.cos(px)], dim=-1)
        if pe.shape[-1] < dim:
            pe = F.pad(pe, (0, dim - pe.shape[-1]))
        return pe.unsqueeze(0).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        pe = self._build_2d_sincos(H, W, C, x.device, tokens.dtype)
        tokens = self.norm(self.encoder(tokens + pe))
        return tokens.transpose(1, 2).reshape(B, C, H, W)


class ResNet34TransUNet(nn.Module):
    """
    Hybrid CNN-Transformer: ImageNet-pretrained ResNet-34 encoder +
    2-layer 2D Multi-Head Self-Attention Transformer bottleneck +
    scSE-gated U-Net decoder + boundary skip + clinical FiLM fusion.
    """
    def __init__(self, num_classes: int = 4, pretrained: bool = True, clin_dim: int = 12):
        super().__init__()
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        res = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(res.conv1, res.bn1, res.relu)  # 64, H/2
        self.maxpool = res.maxpool
        self.layer1 = res.layer1  # 64, H/4
        self.layer2 = res.layer2  # 128, H/8
        self.layer3 = res.layer3  # 256, H/16
        self.layer4 = res.layer4  # 512, H/32

        self.trans_proj = nn.Sequential(
            nn.Conv2d(512, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.transformer = TransformerBottleneck2D(dim=256, num_heads=8, depth=2, dropout=0.1)
        self.film = ClinicalFiLM(256, clin_dim)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        self.d4 = DecoderStage(256, 256, 192, attn="scse")
        self.d3 = DecoderStage(192, 128, 128, attn="scse")
        self.d2 = DecoderStage(128, 64, 64, attn="scse")
        self.d1 = DecoderStage(64, 64, 32, attn="scse")
        self.d0 = nn.Sequential(
            nn.Conv2d(32 + 3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        self.ds2 = nn.Conv2d(64, 1, 1)
        self.ds3 = nn.Conv2d(128, 1, 1)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, clin: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        xn = (x - self.im_mean) / self.im_std
        s0 = self.stem(xn)           # H/2, 64
        s1 = self.layer1(self.maxpool(s0))  # H/4, 64
        s2 = self.layer2(s1)         # H/8, 128
        s3 = self.layer3(s2)         # H/16, 256
        s4 = self.layer4(s3)         # H/32, 512

        b = self.transformer(self.trans_proj(s4))
        b = self.film(b, clin)
        cls_logits = self.cls_head(b)

        u4 = self.d4(b, s3)
        u3 = self.d3(u4, s2)
        u2 = self.d2(u3, s1)
        u1 = self.d1(u2, s0)
        u0 = F.interpolate(u1, size=(H, W), mode="bilinear", align_corners=False)
        mask_logits = self.d0(torch.cat([u0, x], dim=1))

        out = {"mask_logits": mask_logits, "cls_logits": cls_logits}
        if self.training:
            out["ds_logits"] = [
                F.interpolate(self.ds2(u2), size=(H, W), mode="bilinear", align_corners=False),
                F.interpolate(self.ds3(u3), size=(H, W), mode="bilinear", align_corners=False),
            ]
        return out


def build_model(arch: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    arch = arch.lower()
    if arch == "nnunet_resse":
        return NNUNetResSE(in_ch=3, num_classes=num_classes, base=32)
    elif arch == "attention_unetpp":
        return AttentionUNetPP(in_ch=3, num_classes=num_classes, base=18)
    elif arch == "efficientnet_cbam":
        return EfficientNetCBAMUNet(num_classes=num_classes, pretrained=pretrained)
    elif arch == "resnet34_transunet":
        return ResNet34TransUNet(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown architecture: {arch}")
