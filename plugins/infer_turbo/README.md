# infer_turbo

Incremental wheel for vLLM Ascend 0.30.0. Build in the repository root:

```sh
python -m pip install build
python -m build --wheel --outdir dist plugins/infer_turbo
```

On every worker with the official vLLM and vLLM Ascend 0.30.0 packages installed:

```sh
python -m pip install --no-index ./infer_turbo-0.1.0-py3-none-any.whl
python -m pip check
```

Restart the engine and workers. vLLM discovers the general plugin automatically.
If your deployment sets `VLLM_PLUGINS`, append `infer_turbo` to the existing list.
To roll back, uninstall `infer_turbo` on every worker and restart.

## Quantized AllReduce example

This example targets the ordinary TP communicator on Atlas A2 with TP=2 and
`--enforce-eager`. Contiguous or strided BF16 tensors of rank two or higher
with at least 8,388,608 elements (16 MiB) select the quantized path. Use
identical worker configurations. Each rank logs its first eligible call.
Fused MatMul/AllReduce and calls made directly to HCCL bypass this plugin.

A small FP32 MAX collective establishes a common scale per last-dimension
channel. The main SUM communicates INT8. Bounding each rank's rounded code
to 63 prevents overflow; the result is dequantized into the input buffer.
Non-finite channels trigger ordinary BF16 SUM for the whole call. This check
synchronizes the host in eager mode. Quantization is lossy. The extra MAX,
conversion kernels and host synchronization can outweigh communication savings.

For a baseline on the same model, pass
`--additional-config '{"infer_turbo_quant_allreduce":false}'` (merge this key
with your existing config) or uninstall the wheel. Compare accuracy, throughput
and latency on the same hardware, tensor shapes and serving workload.
The size threshold is an initial example setting, not a measured crossover.

## Verification

Run the following with the wheel installed, from outside the checkout. Replace
`REPO` with the absolute path to this repository:

```sh
python REPO/tests/ut/infer_turbo/test_quant_allreduce.py
torchrun --standalone --nproc-per-node=2 REPO/tests/e2e/infer_turbo/bench_tp2.py
```

The CPU test uses two Gloo ranks. The benchmark requires two Atlas A2 NPUs,
uses HCCL and reports baseline and quantized collective latency plus error.
For serving validation run the same BF16 model twice with TP=2 in eager mode,
with and without the example enabled; use a sufficiently large prefill to see
the selection message on both workers. Check model-level accuracy separately.
