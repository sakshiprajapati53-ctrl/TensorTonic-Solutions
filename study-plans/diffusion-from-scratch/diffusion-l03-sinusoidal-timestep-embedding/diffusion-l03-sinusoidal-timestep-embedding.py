import torch
import math

def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float) -> torch.Tensor:
    """
    Returns the float32 sinusoidal embedding of shape (B, dim).
"""
    half = dim//2
    a = -math.log(max_period)*torch.arange(half,dtype=torch.float32)/half
    f = torch.exp(a)
    args = timesteps[:, None].float() * f[None, :]
    e = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        e = torch.cat([e, torch.zeros_like(e[:, :1])], dim=-1)
    return e
