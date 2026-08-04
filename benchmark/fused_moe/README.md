# FusedMoE Benchmark

Benchmark blockwise FP8 FusedMoE kernels across HPC-Ops and optional comparison backends.

## Overview

- Operator: SM90 blockwise FP8 FusedMoE
- Providers:
  - `HPC-Ops`
  - `vLLM Triton`
  - `vLLM CUTLASS`
  - `SGLang`
- Timing unit: microseconds per operator call
- Timing mode:
  - `--timing nsys`: release-style timing using `nsys`, CUDA Graph replay, NVTX `step` ranges, and median latency from NVTX GPU projected duration. The worker does not synchronize inside each timed step.
- Default models: `qwen3-235b`, `hunyuan-v3`, `deepseek-v3`
- Default modes:
  - `TP=8 EP=1`: tensor-parallel shape, full expert set visible to the measured rank.
  - `TP=1 EP=8`: expert-parallel shape, one local EP rank is measured.

vLLM and SGLang are optional comparison providers. If a provider cannot be
imported or initialized in the local environment, the benchmark prints a warning
and continues with the remaining providers.

## Environment

For stable results, provide all three checkout roots explicitly:

```bash
export HPCOPS_ROOT=/workspace/hpc_cp_bench
export VLLM_ROOT=/workspace/vllm
export SGLANG_ROOT=/workspace/sglang
```

The HPC-Ops provider constructs production-layout blockwise FP8 activations,
weights, and scales locally before entering the measured range. Optional
comparison providers retain their own tensor builders and quantization paths.

## Usage

TP sweep:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py \
  --tp 8 --ep 1 \
  --providers hpcops vllm vllm_cutlass sglang \
  --csv fused_moe_tp8_ep1.csv \
  --jsonl fused_moe_tp8_ep1.jsonl
```

EP sweep:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py \
  --tp 1 --ep 8 \
  --providers hpcops vllm vllm_cutlass sglang \
  --csv fused_moe_tp1_ep8.csv \
  --jsonl fused_moe_tp1_ep8.jsonl
```

Smoke test:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py \
  --tp 8 --ep 1 \
  --models qwen3-235b \
  --bs 4 \
  --providers hpcops vllm \
  --gpu 0
```

Custom shape:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py \
  --model-shape custom:128:8:4096:1536 \
  --models custom \
  --bs 4 16 64 \
  --providers hpcops
```

DeepSeek-V4 FP8 TP4 production shape with clipped-SwiGLU:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py \
  --model-shape deepseek-v4-fp8:256:6:4096:2048 \
  --models deepseek-v4-fp8 \
  --tp 4 --ep 1 \
  --bs 8192 6656 \
  --activation-clamp 10.0 \
  --providers hpcops
```

The HPC-Ops provider prebuilds dynamic per-token 1x128 activation scales and
128x128 weight scales, then times `hpc.fuse_moe_blockwise` with a preallocated
output tensor. Input quantization and output allocation are intentionally
outside the measured range to match the production fused-MoE call boundary.
Nonzero `--activation-clamp` is restricted to HPC-Ops-only runs until the other
providers implement the same clipped-SwiGLU semantics. HPC-Ops cells whose
hidden or per-rank intermediate dimension is not 128-aligned are reported as
unsupported instead of invoking the kernel.

The benchmark auto-discovers the local HPC-Ops build. To use a specific checkout
for an optional provider, pass the root explicitly or set the corresponding
environment variable:

```bash
python3 benchmark/fused_moe/benchmark_fuse_moe.py --vllm-root /path/to/vllm ...
python3 benchmark/fused_moe/benchmark_fuse_moe.py --sglang-root /path/to/sglang ...
```

## Modes

- `tp8_ep1`: tensor parallelism only. `intermediate_per_rank = intermediate / TP`, experts are not partitioned.
- `tp1_ep8`: expert parallelism only. `experts_per_rank = experts / EP`, routing is sampled within the local expert set.
- `avg/group`: average routed tokens per local expert group, computed as `bs * topk / experts_per_rank`.

Default batch sizes can be overridden with `--bs`, or by replacing the preset
lists with `--tp-batches` and `--ep-batches`. Timing controls are exposed as
`--warmup`, `--iters`, `--nsys-attempts`, and `--nsys-timeout`.

## Output Fields

- `model`: benchmark model shape.
- `bs`: kernel-visible token count on the measured rank.
- `backend`: provider key (`hpcops`, `vllm`, `vllm_cutlass`, `sglang`).
- `median_us`: median latency extracted from NVTX `step` ranges.
- `mean_us`: mean latency of the same samples.
- `n_samples`: number of timed samples.
- `avg_per_group`: average routed tokens per local expert group.
- `error`: provider error for this row, if any.

Default batch sizes:

| Mode | Batch sizes |
|---|---|
| `TP=8 EP=1` | `4 16 32 64 128 256 512 1024 2048 4096 8192 16384` |
| `TP=1 EP=8` | `4 8 16 32 64 128 256 512 1024 2048` |

Default model shapes:

| Model | Experts | topk | Hidden | Intermediate |
|---|---:|---:|---:|---:|
| `qwen3-235b` | 128 | 8 | 4096 | 1536 |
| `hunyuan-v3` | 192 | 8 | 4096 | 1536 |
| `deepseek-v3` | 256 | 8 | 7168 | 2048 |
