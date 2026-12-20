import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start_idx = pid*BLOCK_SIZE
    idx = start_idx+tl.arange(0,BLOCK_SIZE)
    mask = idx<n
    x = tl.load(x_ptr+idx, mask=mask)
    y = tl.load(y_ptr+idx, mask=mask)
    out = x+y
    tl.store(out_ptr+idx, out, mask=mask)
    
    pass


def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch vector_add_kernel on the provided tensors.
    """
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)