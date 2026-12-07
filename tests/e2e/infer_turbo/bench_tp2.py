# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=2 on Atlas A2."""

import os
from time import perf_counter

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from infer_turbo.distributed.device_communicators.quant_allreduce import MIN_NUMEL, TP_SIZE, quantized_tp2_sum_
from infer_turbo.platform import TURBO_COMMUNICATOR
from vllm.plugins import load_general_plugins

from vllm_ascend.platform import NPUPlatform


def latency_ms(op, sample, group, iterations=20):
    buffer = torch.empty_like(sample)
    for _ in range(3):
        op(buffer.copy_(sample), group)
    torch.npu.synchronize()
    dist.barrier(group=group)
    torch.npu.synchronize()
    started = perf_counter()
    for _ in range(iterations):
        op(buffer.copy_(sample), group)
    torch.npu.synchronize()
    elapsed = torch.tensor([(perf_counter() - started) * 1000 / iterations], device=sample.device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
    return elapsed.item()


def bf16_sum_(tensor, group):
    dist.all_reduce(tensor, group=group)
    return tensor


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    load_general_plugins()
    assert NPUPlatform.get_device_communicator_cls() == TURBO_COMMUNICATOR
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        assert dist.get_world_size(group) == TP_SIZE
        rank = dist.get_rank(group)
        torch.manual_seed(123 + rank)
        sample = torch.randn((MIN_NUMEL // 4096, 4096), device="npu", dtype=torch.bfloat16)
        expected = bf16_sum_(sample.clone(), group)
        actual = quantized_tp2_sum_(sample.clone(), group)
        error = (actual.float() - expected.float()).abs().max().item()
        # Unit-variance input: account for both INT8 rounding errors and BF16 rounding.
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.1)
        baseline_ms = latency_ms(bf16_sum_, sample, group)
        quantized_ms = latency_ms(quantized_tp2_sum_, sample, group)
        if rank == 0:
            print(f"TP2 BF16={baseline_ms:.2f} ms INT8={quantized_ms:.2f} ms max_abs_error={error:.4g}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
