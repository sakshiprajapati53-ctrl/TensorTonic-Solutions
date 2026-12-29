import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 1. Identify which program (block) is executing along the 1D grid
    pid = tl.program_id(axis=0)

    # 2. Calculate the contiguous memory offsets this block will handle
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 3. Create a boolean mask to prevent out-of-bounds memory access on the tail block
    mask = offsets < n

    # 4. Load data from global memory (DRAM) into registers using the mask
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    # 6. Write the result back to global memory using the same mask
    tl.store(out_ptr + offsets, out, mask=mask)


def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch vector_add_kernel on the provided tensors.
    """
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)