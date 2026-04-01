import torch
import numpy as np

def calculate_psnr(img1, img2):
    """
    img1, img2: Tensor [B, C, H, W], range [0, 1]
    """
    mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
    psnr = 10 * torch.log10(1.0 / mse)
    return torch.mean(psnr).item()