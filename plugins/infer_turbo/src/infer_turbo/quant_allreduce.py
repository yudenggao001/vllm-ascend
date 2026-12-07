# SPDX-License-Identifier: Apache-2.0
import torch
import torch.distributed as dist

TP_SIZE = 2
MIN_NUMEL = 8 * 1024 * 1024
# Each contribution fits in [-63, 63], so a two-rank INT8 SUM cannot overflow.
MAX_CODE = 127 // TP_SIZE


def quantized_tp2_sum_(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """In-place SUM for a nonempty BF16 matrix (or a batch of matrices) on two ranks."""
    matrix = tensor.reshape(-1, tensor.shape[-1])
    maxima = torch.linalg.vector_norm(matrix, ord=float("inf"), dim=0).float()
    # Turn local NaN into +inf before MAX, independent of the backend's NaN ordering.
    maxima.nan_to_num_(nan=float("inf"), posinf=float("inf"))
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
    # Eager only. Both ranks see the same maxima and take the same collective.
    if not torch.isfinite(maxima).all().item():
        dist.all_reduce(tensor, group=group)
        return tensor

    scale = maxima.div_(MAX_CODE).clamp_min_(torch.finfo(torch.float32).tiny)
    codes = (matrix.float() / scale).round_().clamp_(-MAX_CODE, MAX_CODE).to(torch.int8)
    dist.all_reduce(codes, group=group)
    tensor.copy_((codes.float() * scale).reshape(tensor.shape))
    return tensor
