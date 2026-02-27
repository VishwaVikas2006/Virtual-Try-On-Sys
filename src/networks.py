"""
CP-VTON+ Neural Network Architectures

Implements the exact GMM (Geometric Matching Module) and TOM (Try-On Module)
architectures matching the pre-trained checkpoint structures.

GMM: Two-stream CNN + correlation + TPS regression
TOM: UNet generator with skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


# ========================================================================
# GMM Components
# ========================================================================

class FeatureExtraction(nn.Module):
    """
    Feature extraction CNN for GMM.
    
    Architecture (from checkpoint):
        Conv(in→64, k=4, s=2) → ReLU → BN →
        Conv(64→128, k=4, s=2) → ReLU → BN →
        Conv(128→256, k=4, s=2) → ReLU → BN →
        Conv(256→512, k=4, s=2) → ReLU → BN →
        Conv(512→512, k=3, s=1) → ReLU → BN →
        Conv(512→512, k=3, s=1)
    
    Output: 512-channel feature maps at 1/16 resolution
    """
    
    def __init__(self, input_nc: int, ngf: int = 64):
        super().__init__()
        
        # Build Sequential matching checkpoint indices exactly
        # Pattern: Conv → ReLU → BN (repeated), last conv has no ReLU/BN
        self.model = nn.Sequential(
            # Block 1: input → 64 (downsample)
            nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1),  # 0
            nn.ReLU(True),                                                  # 1
            nn.BatchNorm2d(ngf),                                           # 2
            
            # Block 2: 64 → 128 (downsample)
            nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),   # 3
            nn.ReLU(True),                                                  # 4
            nn.BatchNorm2d(ngf * 2),                                       # 5
            
            # Block 3: 128 → 256 (downsample)
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),  # 6
            nn.ReLU(True),                                                      # 7
            nn.BatchNorm2d(ngf * 4),                                           # 8
            
            # Block 4: 256 → 512 (downsample)
            nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1),  # 9
            nn.ReLU(True),                                                      # 10
            nn.BatchNorm2d(ngf * 8),                                           # 11
            
            # Block 5: 512 → 512 (no downsample)
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=3, stride=1, padding=1),  # 12
            nn.ReLU(True),                                                      # 13
            nn.BatchNorm2d(ngf * 8),                                           # 14
            
            # Block 6: 512 → 512 (no downsample, no activation/norm)
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=3, stride=1, padding=1),  # 15
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FeatureCorrelation(nn.Module):
    """
    Computes correlation between two feature maps.
    
    Given features A (B, C, H, W) and B (B, C, H, W):
    1. L2 normalize along channel dimension
    2. Reshape to (B, C, H*W)
    3. Matrix multiply: A^T @ B → (B, H*W, H*W)
    4. Reshape to (B, H*W, H, W) for conv processing
    """
    
    def forward(self, featureA: torch.Tensor, featureB: torch.Tensor) -> torch.Tensor:
        b, c, h, w = featureA.shape
        
        # Flatten spatial dimensions
        fA = featureA.view(b, c, -1)  # (B, C, H*W)
        fB = featureB.view(b, c, -1)  # (B, C, H*W)
        
        # L2 normalize along channel dimension
        fA = F.normalize(fA, dim=1)
        fB = F.normalize(fB, dim=1)
        
        # Correlation: (B, H*W, H*W)
        corr = torch.bmm(fA.transpose(1, 2), fB)
        
        # Reshape to spatial format: (B, H*W, H, W)
        corr = corr.view(b, h * w, h, w)
        
        return corr


class FeatureRegression(nn.Module):
    """
    Regresses TPS parameters from correlation map.
    
    Architecture (from checkpoint):
        Conv(192→512, k=4, s=2) → BN → ReLU →
        Conv(512→256, k=4, s=2) → BN → ReLU →
        Conv(256→128, k=3, s=1) → BN → ReLU →
        Conv(128→64, k=3, s=1)  → BN → ReLU →
        Flatten → Linear(768→50)
    
    Output: 50 TPS parameters (25 control points × 2 coordinates)
    """
    
    def __init__(self, input_nc: int = 192, output_size: int = 50):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_nc, 512, kernel_size=4, stride=2, padding=1),  # 0
            nn.BatchNorm2d(512),                                            # 1
            nn.ReLU(True),                                                  # 2
            
            nn.Conv2d(512, 256, kernel_size=4, stride=2, padding=1),       # 3
            nn.BatchNorm2d(256),                                            # 4
            nn.ReLU(True),                                                  # 5
            
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),       # 6
            nn.BatchNorm2d(128),                                            # 7
            nn.ReLU(True),                                                  # 8
            
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),        # 9
            nn.BatchNorm2d(64),                                             # 10
            nn.ReLU(True),                                                  # 11
        )
        
        # 64 channels × 4 × 3 spatial = 768
        self.linear = nn.Linear(64 * 4 * 3, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.linear(x)
        return x


# ========================================================================
# TPS (Thin Plate Spline) Grid Generator
# ========================================================================

class TPSGridGen(nn.Module):
    """
    Thin Plate Spline grid generator for cloth warping.
    
    Given predicted control point offsets from GMM, generates a dense
    sampling grid for F.grid_sample to warp the cloth image.
    
    Uses a 5×5 regular grid (25 control points) as reference.
    The TPS kernel and matrices are pre-computed for efficiency.
    """
    
    def __init__(self, out_h: int = 256, out_w: int = 192, grid_size: int = 5):
        super().__init__()
        self.out_h = out_h
        self.out_w = out_w
        self.N = grid_size * grid_size  # 25 control points
        
        # Fixed reference grid points in [-1, 1]
        axis_x = torch.linspace(-1.0, 1.0, grid_size)
        axis_y = torch.linspace(-1.0, 1.0, grid_size)
        grid_y, grid_x = torch.meshgrid(axis_y, axis_x, indexing='ij')
        ref_pts = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)  # (N, 2)
        
        # Pre-compute TPS kernel matrix for reference points
        # K_ij = U(|ref_i - ref_j|) where U(r) = r^2 * log(r)
        K = self._compute_kernel(ref_pts, ref_pts)  # (N, N)
        
        # Build system matrix L = [[K, P], [P^T, 0]]
        P = torch.cat([ref_pts, torch.ones(self.N, 1)], dim=1)  # (N, 3)
        L = torch.zeros(self.N + 3, self.N + 3)
        L[:self.N, :self.N] = K
        L[:self.N, self.N:] = P
        L[self.N:, :self.N] = P.T
        
        # Regularize and invert
        L_inv = torch.inverse(L + 1e-4 * torch.eye(self.N + 3))
        
        # Dense target pixel grid in [-1, 1]
        target_y = torch.linspace(-1.0, 1.0, out_h)
        target_x = torch.linspace(-1.0, 1.0, out_w)
        tg_y, tg_x = torch.meshgrid(target_y, target_x, indexing='ij')
        target_grid = torch.stack([tg_x.flatten(), tg_y.flatten()], dim=1)  # (H*W, 2)
        
        # Pre-compute kernel between target pixels and reference points
        target_K = self._compute_kernel(target_grid, ref_pts)  # (H*W, N)
        target_P = torch.cat([target_grid, torch.ones(out_h * out_w, 1)], dim=1)  # (H*W, 3)
        target_LP = torch.cat([target_K, target_P], dim=1)  # (H*W, N+3)
        
        # Register as buffers (not parameters)
        self.register_buffer('ref_pts', ref_pts)
        self.register_buffer('L_inv', L_inv)
        self.register_buffer('target_LP', target_LP)
    
    def _compute_kernel(self, pts_a: torch.Tensor, pts_b: torch.Tensor) -> torch.Tensor:
        """Compute TPS kernel: U(r) = r^2 * log(r) = 0.5 * d^2 * log(d^2)"""
        # Pairwise squared distances
        diff = pts_a.unsqueeze(1) - pts_b.unsqueeze(0)  # (M, N, 2)
        dist_sq = (diff ** 2).sum(dim=2)  # (M, N)
        
        # TPS kernel with numerical stability
        K = torch.zeros_like(dist_sq)
        mask = dist_sq > 0
        K[mask] = 0.5 * dist_sq[mask] * torch.log(dist_sq[mask] + 1e-10)
        return K
    
    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Generate sampling grid from control point offsets.
        
        Args:
            theta: (B, 50) predicted offsets from GMM
            
        Returns:
            grid: (B, H, W, 2) sampling grid for F.grid_sample
        """
        B = theta.size(0)
        theta = theta.view(B, self.N, 2)  # (B, 25, 2)
        
        # Predicted sampling points = reference + offsets
        source_pts = self.ref_pts.unsqueeze(0) + theta  # (B, N, 2)
        
        # Build right-hand side: [source_pts; zeros]
        rhs = torch.zeros(B, self.N + 3, 2, device=theta.device)
        rhs[:, :self.N] = source_pts
        
        # Solve for TPS coefficients: params = L_inv @ rhs
        params = torch.bmm(
            self.L_inv.unsqueeze(0).expand(B, -1, -1),
            rhs
        )  # (B, N+3, 2)
        
        # Apply TPS to all target pixels: grid = target_LP @ params
        grid = torch.bmm(
            self.target_LP.unsqueeze(0).expand(B, -1, -1),
            params
        )  # (B, H*W, 2)
        
        grid = grid.view(B, self.out_h, self.out_w, 2)
        
        # Clamp to valid range
        grid = grid.clamp(-2.0, 2.0)
        
        return grid


# ========================================================================
# GMM (Geometric Matching Module)
# ========================================================================

class GMM(nn.Module):
    """
    Geometric Matching Module for cloth warping.
    
    Takes person representation (22ch) and cloth mask (1ch),
    predicts TPS parameters to warp the cloth to the body shape.
    
    Architecture:
        extractionA(person_22ch) → features_A (512 × 16 × 12)
        extractionB(cloth_mask_1ch) → features_B (512 × 16 × 12)
        correlation(A, B) → corr_map (192 × 16 × 12)
        regression(corr_map) → theta (50)
        TPS(theta) → sampling_grid (H × W × 2)
        grid_sample(cloth, grid) → warped_cloth
    """
    
    def __init__(self, input_nc_A: int = 22, input_nc_B: int = 1,
                 out_h: int = 256, out_w: int = 192, grid_size: int = 5):
        super().__init__()
        
        self.extractionA = FeatureExtraction(input_nc_A)
        self.extractionB = FeatureExtraction(input_nc_B)
        self.correlation = FeatureCorrelation()
        self.regression = FeatureRegression(
            input_nc=out_h // 16 * out_w // 16,  # 16×12 = 192
            output_size=grid_size * grid_size * 2  # 25 × 2 = 50
        )
        self.tps = TPSGridGen(out_h, out_w, grid_size)
    
    def forward(self, inputA: torch.Tensor, inputB: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            inputA: Person representation (B, 22, H, W)
            inputB: Cloth mask (B, 1, H, W)
            
        Returns:
            theta: TPS parameters (B, 50)
            grid: Sampling grid (B, H, W, 2)
        """
        # Extract features
        featureA = self.extractionA(inputA)  # (B, 512, 16, 12)
        featureB = self.extractionB(inputB)  # (B, 512, 16, 12)
        
        # Compute correlation
        corr = self.correlation(featureA, featureB)  # (B, 192, 16, 12)
        
        # Regress TPS parameters
        theta = self.regression(corr)  # (B, 50)
        
        # Generate sampling grid
        grid = self.tps(theta)  # (B, H, W, 2)
        
        return theta, grid


# ========================================================================
# TOM Components (UNet Generator)
# ========================================================================

class UnetSkipConnectionBlock(nn.Module):
    """
    UNet skip connection block for TOM generator.
    
    Recursively nested structure matching checkpoint:
    - Outermost: Conv_down → submodule → ReLU → Upsample → Conv_up
    - Middle: LeakyReLU → Conv_down → InstanceNorm → submodule → ReLU → Upsample → Conv_up
    - Innermost: LeakyReLU → Conv_down → ReLU → Upsample → Conv_up
    
    Non-outermost blocks concatenate input with output (skip connection).
    """
    
    def __init__(self, outer_nc: int, inner_nc: int, input_nc: int = None,
                 submodule: nn.Module = None, outermost: bool = False,
                 innermost: bool = False):
        super().__init__()
        self.outermost = outermost
        
        if input_nc is None:
            input_nc = outer_nc
        
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1)
        
        if innermost:
            upconv = nn.Conv2d(inner_nc, outer_nc, kernel_size=3, stride=1, padding=1)
            model = [
                nn.LeakyReLU(0.2, True),   # 0
                downconv,                    # 1
                nn.ReLU(True),              # 2
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 3
                upconv,                      # 4
            ]
        elif outermost:
            upconv = nn.Conv2d(inner_nc * 2, outer_nc, kernel_size=3, stride=1, padding=1)
            model = [
                downconv,                    # 0
                submodule,                   # 1
                nn.ReLU(True),              # 2
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 3
                upconv,                      # 4
            ]
        else:
            upconv = nn.Conv2d(inner_nc * 2, outer_nc, kernel_size=3, stride=1, padding=1)
            model = [
                nn.LeakyReLU(0.2, True),    # 0
                downconv,                    # 1
                nn.InstanceNorm2d(inner_nc), # 2 (no learnable params)
                submodule,                   # 3
                nn.ReLU(True),              # 4
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 5
                upconv,                      # 6
            ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.outermost:
            return self.model(x)
        else:
            # Skip connection: concatenate input with model output
            return torch.cat([x, self.model(x)], dim=1)


class UnetGenerator(nn.Module):
    """
    UNet Generator (TOM - Try-On Module).
    
    6-level UNet with skip connections.
    Input: 26 channels (agnostic + warped cloth + cloth mask + pose + shape)
    Output: 4 channels (3 RGB rendered + 1 composition mask)
    
    Architecture from checkpoint:
        Encoder: 26→64→128→256→512→512→512
        Decoder: 512→512→512→256→128→64→4
        Skip connections at each level (except outermost)
    """
    
    def __init__(self, input_nc: int = 26, output_nc: int = 4, ngf: int = 64):
        super().__init__()
        
        # Build from innermost to outermost
        # Level 5 (innermost): 512 → 512
        unet_block = UnetSkipConnectionBlock(
            outer_nc=512, inner_nc=512, innermost=True
        )
        
        # Level 4: 512 → 512
        unet_block = UnetSkipConnectionBlock(
            outer_nc=512, inner_nc=512, submodule=unet_block
        )
        
        # Level 3: 256 → 512
        unet_block = UnetSkipConnectionBlock(
            outer_nc=256, inner_nc=512, submodule=unet_block
        )
        
        # Level 2: 128 → 256
        unet_block = UnetSkipConnectionBlock(
            outer_nc=128, inner_nc=256, submodule=unet_block
        )
        
        # Level 1: 64 → 128
        unet_block = UnetSkipConnectionBlock(
            outer_nc=64, inner_nc=128, submodule=unet_block
        )
        
        # Level 0 (outermost): input_nc → 64, output → output_nc
        self.model = UnetSkipConnectionBlock(
            outer_nc=output_nc, inner_nc=64, input_nc=input_nc,
            submodule=unet_block, outermost=True
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ========================================================================
# Tests
# ========================================================================

def test_architectures():
    """Verify architectures match checkpoint structures."""
    print("Testing GMM architecture...")
    gmm = GMM(input_nc_A=22, input_nc_B=1)
    
    # Check parameter count
    gmm_params = sum(p.numel() for p in gmm.parameters())
    print(f"  GMM parameters: {gmm_params:,} (expected: 19,063,424)")
    
    # Test forward pass
    inputA = torch.randn(1, 22, 256, 192)
    inputB = torch.randn(1, 1, 256, 192)
    with torch.no_grad():
        theta, grid = gmm(inputA, inputB)
    print(f"  theta shape: {theta.shape} (expected: [1, 50])")
    print(f"  grid shape: {grid.shape} (expected: [1, 256, 192, 2])")
    
    print("\nTesting TOM architecture...")
    tom = UnetGenerator(input_nc=26, output_nc=4)
    
    tom_params = sum(p.numel() for p in tom.parameters())
    print(f"  TOM parameters: {tom_params:,} (expected: 21,350,276)")
    
    # Test forward pass
    input_tom = torch.randn(1, 26, 256, 192)
    with torch.no_grad():
        output = tom(input_tom)
    print(f"  output shape: {output.shape} (expected: [1, 4, 256, 192])")
    
    return gmm_params == 19063424, tom_params == 21350276


if __name__ == "__main__":
    gmm_ok, tom_ok = test_architectures()
    print(f"\nGMM architecture match: {'OK' if gmm_ok else 'MISMATCH'}")
    print(f"TOM architecture match: {'OK' if tom_ok else 'MISMATCH'}")
