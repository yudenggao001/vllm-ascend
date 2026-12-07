# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from datetime import timedelta
from importlib.metadata import distribution
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from infer_turbo.quant_allreduce import MAX_CODE, quantized_tp2_sum_


def run_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        group = dist.group.WORLD
        # Exercise opposite signs, saturation at the positive and negative bounds,
        # a zero channel and a non-contiguous input. Different rank maxima require MAX.
        values = torch.tensor([[1.25, 5, -5, 0], [-3, 2, -2, 0]], dtype=torch.bfloat16)
        if rank:
            values[0, 0] = -4
        values = values.T.contiguous().T
        baseline = values.float()
        dist.all_reduce(baseline, group=group)
        limits = values.float().abs().amax(dim=0)
        dist.all_reduce(limits, op=dist.ReduceOp.MAX, group=group)
        result = quantized_tp2_sum_(values, group)
        assert result is values and result.dtype == torch.bfloat16
        # Two rounding errors plus the final BF16 cast.
        assert ((result.float() - baseline).abs() <= limits / MAX_CODE + baseline.abs() / 128).all()
        assert torch.equal(result[0, 1:], torch.tensor([10, -10, 0], dtype=torch.bfloat16))

        values.zero_()
        values.fill_(rank + 1)
        if rank:
            values[0, 0] = float("nan")
            values[0, 1] = float("inf")
        expected = values.clone()
        dist.all_reduce(expected, group=group)
        torch.testing.assert_close(quantized_tp2_sum_(values, group), expected, equal_nan=True, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


class TestTurboWheel(unittest.TestCase):
    def test_installed_entry_point(self):
        (entry,) = distribution("infer_turbo").entry_points.select(group="vllm.general_plugins", name="infer_turbo")
        self.assertEqual(entry.load().__module__, "infer_turbo.plugin")

    def test_two_rank_sum(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "store").as_uri()
            mp.spawn(run_rank, args=(rendezvous,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
