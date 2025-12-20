"""
LSConv Module: Light Large-Small Convolution
Adapted from LSNet for low-light image enhancement
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LightLKP(nn.Module):
    """
    Light Large Kernel Perception (LKP) Module
    Generates dynamic weights for small kernel aggregation based on large receptive field.

    Args:
        dim: Input channel dimension
        lks: Large kernel size (default: 5)
        sks: Small kernel size (default: 3)
        groups: Number of groups for weight sharing (default: 4)
        act_type: Activation function type ('relu', 'silu', 'gelu', 'leaky_relu')
    """
    def __init__(self, dim, lks=5, sks=3, groups=4, act_type='silu'):
        super().__init__()
        self.dim = dim
        self.sks = sks
        self.groups = groups

        # Feature transformation
        self.cv1 = nn.Conv2d(dim, dim, 1)

        # Select activation function
        if act_type == 'silu':
            self.act = nn.SiLU(inplace=True)  # Swish activation - smooth and better gradients
        elif act_type == 'gelu':
            self.act = nn.GELU()
        elif act_type == 'leaky_relu':
            self.act = nn.LeakyReLU(0.2, inplace=True)
        else:  # relu
            self.act = nn.ReLU(inplace=True)

        # Large kernel depthwise convolution for "See Large"
        self.dw_conv = nn.Conv2d(dim, dim, lks, padding=lks//2, groups=dim)
        self.bn = nn.BatchNorm2d(dim)

        # Generate weights for small kernel aggregation
        # Output: sks^2 weights per group
        self.cv2 = nn.Conv2d(dim, sks * sks * (dim // groups), kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=dim // groups, num_channels=sks * sks * (dim // groups))

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            w: Dynamic weights [B, C//groups, sks*sks, H, W]
        """
        B, C, H, W = x.shape

        # Large kernel perception
        x = self.act(self.cv1(x))
        x = self.act(self.bn(self.dw_conv(x)))

        # Generate weights
        w = self.norm(self.cv2(x))  # [B, sks*sks * C//groups, H, W]
        w = w.view(B, C // self.groups, self.sks * self.sks, H, W)

        return w


class SKA_Pytorch(nn.Module):
    """
    Small Kernel Aggregation (SKA) Module - Pure PyTorch Implementation
    Performs content-adaptive local feature aggregation using dynamic weights.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x, w):
        """
        Args:
            x: Input features [B, C, H, W]
            w: Dynamic weights [B, C//groups, sks*sks, H, W]
        Returns:
            out: Aggregated features [B, C, H, W]
        """
        B, C, H, W = x.shape
        groups = w.shape[1]
        sks_sq = w.shape[2]
        sks = int(math.sqrt(sks_sq))
        pad = sks // 2

        # Unfold input to sliding windows
        # x_unfold: [B, C*sks*sks, H*W]
        x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        x_unfold = x_pad.unfold(2, sks, 1).unfold(3, sks, 1)  # [B, C, H, W, sks, sks]
        x_unfold = x_unfold.contiguous().view(B, C, H, W, sks * sks)  # [B, C, H, W, sks*sks]
        x_unfold = x_unfold.permute(0, 1, 4, 2, 3)  # [B, C, sks*sks, H, W]

        # Expand weights to match channel dimension
        # w: [B, C//groups, sks*sks, H, W] -> [B, C, sks*sks, H, W]
        repeat_factor = C // groups
        w_expand = w.repeat_interleave(repeat_factor, dim=1)  # [B, C, sks*sks, H, W]

        # Weighted aggregation
        out = (x_unfold * w_expand).sum(dim=2)  # [B, C, H, W]

        return out


class LightLSConv(nn.Module):
    """
    Light Large-Small Convolution Block
    Combines Large Kernel Perception (LKP) and Small Kernel Aggregation (SKA).

    Args:
        dim: Input/output channel dimension
        lks: Large kernel size (default: 5)
        sks: Small kernel size (default: 3)
        groups: Number of groups for weight sharing (default: 4)
        act_type: Activation function type ('relu', 'silu', 'gelu', 'leaky_relu')
    """
    def __init__(self, dim, lks=5, sks=3, groups=4, act_type='silu'):
        super().__init__()
        self.lkp = LightLKP(dim, lks, sks, groups, act_type=act_type)
        self.ska = SKA_Pytorch()
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            out: Output tensor [B, C, H, W] with residual connection
        """
        # Generate dynamic weights from large kernel perception
        w = self.lkp(x)
        # Aggregate features using dynamic weights
        out = self.ska(x, w)
        # BatchNorm + residual
        return self.bn(out) + x


class LSBlock(nn.Module):
    """
    LS Block with FFN
    Complete block structure similar to Transformer: LSConv + FFN

    Args:
        dim: Channel dimension
        mlp_ratio: MLP expansion ratio (default: 4)
        drop_path: Drop path rate (default: 0)
    """
    def __init__(self, dim, mlp_ratio=4., drop_path=0., lks=5, sks=3, groups=4):
        super().__init__()
        self.ls_conv = LightLSConv(dim, lks, sks, groups)

        # FFN
        self.norm = nn.BatchNorm2d(dim)
        self.fc1 = nn.Conv2d(dim, int(dim * mlp_ratio), 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(int(dim * mlp_ratio), dim, 1)

        # Drop path for regularization
        self.drop_path = nn.Identity()  # Simplified, can add DropPath if needed

    def forward(self, x):
        # LSConv (already has residual inside)
        x = self.ls_conv(x)

        # FFN with residual
        identity = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = identity + self.drop_path(x)

        return x


if __name__ == "__main__":
    # Test the modules
    x = torch.randn(2, 16, 64, 64)

    # Test LightLKP
    lkp = LightLKP(16, lks=5, sks=3, groups=4)
    w = lkp(x)
    print(f"LKP output shape: {w.shape}")  # [2, 4, 9, 64, 64]

    # Test SKA_Pytorch
    ska = SKA_Pytorch()
    out = ska(x, w)
    print(f"SKA output shape: {out.shape}")  # [2, 16, 64, 64]

    # Test LightLSConv
    lsconv = LightLSConv(16)
    out = lsconv(x)
    print(f"LSConv output shape: {out.shape}")  # [2, 16, 64, 64]

    # Test LSBlock
    block = LSBlock(16)
    out = block(x)
    print(f"LSBlock output shape: {out.shape}")  # [2, 16, 64, 64]

    # Count parameters
    total_params = sum(p.numel() for p in lsconv.parameters())
    print(f"LightLSConv parameters: {total_params}")
