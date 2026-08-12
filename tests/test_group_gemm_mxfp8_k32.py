import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc

MARLIN_CALIBRATED_REL_L2 = 4.22e-2
MARLIN_CALIBRATED_ONE_MINUS_COSINE = 8.5e-4


def quant_mxfp8_k32(x):
    m, k = x.shape
    groups = k // 32
    blocked = x.float().view(m, groups, 32)
    amax = blocked.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.floor(torch.log2(amax)).clamp(-127, 127)
    scale_byte = torch.clamp(exponent + 127, 0, 254).to(torch.uint8)
    scale = torch.exp2(exponent)
    q = (blocked / scale[..., None]).view(m, k).to(torch.float8_e4m3fn)
    return q, scale_byte


def make_inputs(num_group: int, n: int, k: int, seqlens_list: list[int], seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    seqlens = torch.tensor(seqlens_list, dtype=torch.int32, device="cuda")
    cu = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seqlens]), dim=0
    ).to(torch.int32)
    total = int(cu[-1].item())
    x = torch.randn((total, k), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    w = torch.randn((num_group, n, k), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    groups = k // 32
    x_scale = torch.randint(120, 134, (total, groups), dtype=torch.uint8, device="cuda")
    w_scale = torch.randint(120, 134, (num_group, n, groups), dtype=torch.uint8, device="cuda")
    return x, x_scale, w, w_scale, seqlens, cu


def ref_group_gemm_mxfp8_k32(x, x_scale, w, w_scale, seqlens, cu):
    total, k = x.shape
    _, n, _ = w.shape
    out = torch.empty((total, n), dtype=torch.bfloat16, device="cuda")
    groups = k // 32
    for e in range(w.shape[0]):
        start = int(cu[e].item())
        end = int(cu[e + 1].item())
        if start == end:
            continue
        acc = torch.zeros((end - start, n), dtype=torch.float32, device="cuda")
        for g in range(groups):
            xa = x[start:end, g * 32 : (g + 1) * 32].float()
            wb = w[e, :, g * 32 : (g + 1) * 32].float()
            dot = xa @ wb.t()
            scale_exp = (
                x_scale[start:end, g].to(torch.int32)[:, None]
                + w_scale[e, :, g].to(torch.int32)[None, :]
                - 254
            )
            acc += torch.ldexp(dot, scale_exp)
        out[start:end] = acc.to(torch.bfloat16)
    return out


def assert_marlin_calibrated_close(out, ref):
    assert torch.isfinite(out).all()
    assert torch.isfinite(ref).all()
    out_f = out.float().flatten()
    ref_f = ref.float().flatten()
    diff = out_f - ref_f
    rel_l2 = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref_f)
    cosine = torch.dot(out_f, ref_f) / (torch.linalg.vector_norm(out_f) * torch.linalg.vector_norm(ref_f))
    assert rel_l2.item() <= MARLIN_CALIBRATED_REL_L2
    assert (1.0 - cosine.item()) <= MARLIN_CALIBRATED_ONE_MINUS_COSINE


@pytest.fixture(scope="module")
def minimax_m3_weights():
    gen = torch.Generator(device="cuda").manual_seed(20260814)
    gate_w = torch.randn(
        (128, 384, 6144),
        dtype=torch.float16,
        device="cuda",
        generator=gen,
    ).to(torch.float8_e4m3fn)
    gate_ws = torch.randint(
        120,
        134,
        (128, 384, 192),
        dtype=torch.uint8,
        device="cuda",
    )
    down_w = torch.randn(
        (128, 6144, 192),
        dtype=torch.float16,
        device="cuda",
        generator=gen,
    ).to(torch.float8_e4m3fn)
    down_ws = torch.randint(
        120,
        134,
        (128, 6144, 6),
        dtype=torch.uint8,
        device="cuda",
    )
    return gate_w, gate_ws, down_w, down_ws


def make_fused_workspaces(num_tokens: int, topk: int = 4, num_experts: int = 128):
    routed_rows = num_tokens * topk
    routing_bytes = ((2 * routed_rows + 2 * num_experts + 1) * 4 + 15) & ~15
    grouped_bytes = routed_rows * (6144 + 192)
    gate_bytes = routed_rows * 384 * 2
    workspace13 = torch.empty(
        (routing_bytes + grouped_bytes + gate_bytes + 1) // 2,
        dtype=torch.bfloat16,
        device="cuda",
    )
    scratch = workspace13.view(torch.uint8).flatten()
    offset = 0

    def take(num_bytes, dtype, shape):
        nonlocal offset
        result = scratch[offset : offset + num_bytes].view(dtype).view(shape)
        offset += num_bytes
        return result

    row_indices = take(routed_rows * 4, torch.int32, (routed_rows,))
    topk_pos = take(routed_rows * 4, torch.int32, (num_tokens, topk))
    seqlens = take(num_experts * 4, torch.int32, (num_experts,))
    cu_seqlens = take(
        (num_experts + 1) * 4,
        torch.int32,
        (num_experts + 1,),
    )
    offset = (offset + 15) & ~15
    grouped_start = offset
    grouped_hidden = take(
        routed_rows * 6144,
        torch.float8_e4m3fn,
        (routed_rows, 6144),
    )
    grouped_hidden_scale = take(
        routed_rows * 192,
        torch.uint8,
        (routed_rows, 192),
    )
    gate_output = take(
        routed_rows * 384 * 2,
        torch.bfloat16,
        (routed_rows, 384),
    )
    activated_output = scratch[
        grouped_start : grouped_start + routed_rows * 192
    ].view(
        torch.float8_e4m3fn
    ).view(routed_rows, 192)
    activated_scale = scratch[
        grouped_start + routed_rows * 192 : grouped_start + routed_rows * 198
    ].view(routed_rows, 6)
    assert grouped_hidden.data_ptr() % 16 == 0
    assert grouped_hidden_scale.data_ptr() % 16 == 0
    assert gate_output.data_ptr() % 16 == 0
    assert offset <= scratch.numel()

    down_output = torch.empty(
        (routed_rows, 6144),
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = torch.empty(
        (num_tokens, 6144),
        dtype=torch.bfloat16,
        device="cuda",
    )
    return {
        "output": output,
        "row_indices": row_indices,
        "topk_pos": topk_pos,
        "seqlens": seqlens,
        "cu_seqlens": cu_seqlens,
        "grouped_hidden": grouped_hidden,
        "grouped_hidden_scale": grouped_hidden_scale,
        "gate_output": gate_output,
        "activated_output": activated_output,
        "activated_scale": activated_scale,
        "down_output": down_output,
    }


def make_topk_ids(num_tokens: int, pattern: str) -> torch.Tensor:
    if pattern == "balanced":
        token = torch.arange(num_tokens, dtype=torch.int32, device="cuda")[:, None]
        slot = torch.arange(4, dtype=torch.int32, device="cuda")[None, :]
        return (token * 4 + slot) % 128
    if pattern == "hot":
        return torch.arange(4, dtype=torch.int32, device="cuda").repeat(
            num_tokens, 1
        )
    if pattern == "iid":
        gen = torch.Generator(device="cuda").manual_seed(20260815 + num_tokens)
        return torch.randint(
            0,
            128,
            (num_tokens, 4),
            dtype=torch.int32,
            device="cuda",
            generator=gen,
        )
    raise ValueError(f"unknown routing pattern: {pattern}")


def test_mxfp8_k32_moe_routing_cache():
    topk_ids = torch.tensor([[0, 2], [1, 0], [2, 3]], dtype=torch.int32, device="cuda")
    cache = hpc.build_mxfp8_k32_moe_routing_cache(topk_ids, num_experts=4)

    assert cache.routed_rows == 6
    assert cache.num_experts == 4
    assert torch.equal(cache.seqlens.cpu(), torch.tensor([2, 1, 2, 1], dtype=torch.int32))
    assert torch.equal(cache.cu_seqlens.cpu(), torch.tensor([0, 2, 3, 5, 6], dtype=torch.int32))
    expected_topk_pos = torch.tensor([[0, 3], [2, 1], [4, 5]], dtype=torch.int32)
    assert torch.equal(cache.topk_pos.cpu(), expected_topk_pos)


def test_fuse_moe_mxfp8_k32_candidate_matches_manual_chain():
    num_tokens = 5
    topk = 2
    num_experts = 4
    gen = torch.Generator(device="cuda").manual_seed(20260812)

    hidden_q = torch.randn((num_tokens, 6144), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    hidden_scale = torch.randint(120, 134, (num_tokens, 192), dtype=torch.uint8, device="cuda")
    gate_w = torch.randn((num_experts, 384, 6144), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    gate_ws = torch.randint(120, 134, (num_experts, 384, 192), dtype=torch.uint8, device="cuda")
    down_w = torch.randn((num_experts, 6144, 192), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    down_ws = torch.randint(120, 134, (num_experts, 6144, 6), dtype=torch.uint8, device="cuda")
    topk_ids = torch.tensor([[0, 2], [1, 0], [2, 3], [3, 1], [0, 1]], dtype=torch.int32, device="cuda")
    topk_weights = torch.softmax(
        torch.randn((num_tokens, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1
    )

    cache = hpc.build_mxfp8_k32_moe_routing_cache(topk_ids, num_experts)
    grouped_hidden = hidden_q.index_select(0, cache.token_order)
    grouped_hidden_scale = hidden_scale.index_select(0, cache.token_order)
    gate = hpc.group_gemm_mxfp8_k32_candidate(
        grouped_hidden, grouped_hidden_scale, gate_w, gate_ws, cache.seqlens, cache.cu_seqlens
    )
    activated_q, activated_scale = hpc.swigluoai_mxfp8_k32_quant(gate)
    down = hpc.group_gemm_mxfp8_k32_candidate(
        activated_q, activated_scale, down_w, down_ws, cache.seqlens, cache.cu_seqlens
    )
    manual = hpc.reduce(down, cache.topk_pos, topk_weights)

    out = hpc.fuse_moe_mxfp8_k32_candidate(
        hidden_q, hidden_scale, gate_w, gate_ws, down_w, down_ws, cache, topk_weights
    )
    assert torch.equal(out.cpu().view(torch.int16), manual.cpu().view(torch.int16))


def test_fuse_moe_mxfp8_k32_bf16_candidate_matches_prequantized_path():
    num_tokens = 7
    topk = 2
    num_experts = 4
    gen = torch.Generator(device="cuda").manual_seed(20260813)

    hidden = torch.randn((num_tokens, 6144), dtype=torch.bfloat16, device="cuda", generator=gen) / 10
    hidden_q, hidden_scale = quant_mxfp8_k32(hidden)
    gate_w = torch.randn((num_experts, 384, 6144), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    gate_ws = torch.randint(120, 134, (num_experts, 384, 192), dtype=torch.uint8, device="cuda")
    down_w = torch.randn((num_experts, 6144, 192), dtype=torch.float16, device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    down_ws = torch.randint(120, 134, (num_experts, 6144, 6), dtype=torch.uint8, device="cuda")
    topk_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 3], [3, 1], [0, 1], [2, 0], [3, 2]],
        dtype=torch.int32,
        device="cuda",
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1
    )

    cache = hpc.build_mxfp8_k32_moe_routing_cache(topk_ids, num_experts)
    ref = hpc.fuse_moe_mxfp8_k32_candidate(
        hidden_q, hidden_scale, gate_w, gate_ws, down_w, down_ws, cache, topk_weights
    )
    out = hpc.fuse_moe_mxfp8_k32_bf16_candidate(
        hidden, gate_w, gate_ws, down_w, down_ws, topk_ids, topk_weights
    )
    assert_marlin_calibrated_close(out, ref)


@pytest.mark.parametrize(
    "num_tokens,pattern",
    [(16, "balanced"), (64, "hot"), (8192, "iid")],
)
def test_fuse_moe_mxfp8_k32_bf16_out_production_workspace(
    minimax_m3_weights,
    num_tokens,
    pattern,
):
    gate_w, gate_ws, down_w, down_ws = minimax_m3_weights
    gen = torch.Generator(device="cuda").manual_seed(20260816 + num_tokens)
    hidden = torch.randn(
        (num_tokens, 6144),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    ) / 10
    topk_ids = make_topk_ids(num_tokens, pattern)
    topk_weights = torch.softmax(
        torch.randn(
            (num_tokens, 4),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        ),
        dim=-1,
    )
    workspaces = make_fused_workspaces(num_tokens)
    workspaces["seqlens"].fill_(12345)

    ref = hpc.fuse_moe_mxfp8_k32_bf16_candidate(
        hidden,
        gate_w,
        gate_ws,
        down_w,
        down_ws,
        topk_ids,
        topk_weights,
    )
    out = hpc.fuse_moe_mxfp8_k32_bf16_candidate_out(
        hidden,
        gate_w,
        gate_ws,
        down_w,
        down_ws,
        topk_ids,
        topk_weights,
        **workspaces,
    )

    assert out is workspaces["output"]
    assert int(workspaces["seqlens"].sum().item()) == num_tokens * 4
    assert_marlin_calibrated_close(out, ref)


def test_fuse_moe_mxfp8_k32_bf16_out_skips_invalid_routes(
    minimax_m3_weights,
):
    gate_w, gate_ws, down_w, down_ws = minimax_m3_weights
    num_tokens = 16
    hidden = torch.randn(
        (num_tokens, 6144),
        dtype=torch.bfloat16,
        device="cuda",
    ) / 10
    topk_ids = make_topk_ids(num_tokens, "balanced")
    topk_ids[-1].fill_(-1)
    topk_weights = torch.full(
        (num_tokens, 4),
        0.25,
        dtype=torch.float32,
        device="cuda",
    )
    workspaces = make_fused_workspaces(num_tokens)

    out = hpc.fuse_moe_mxfp8_k32_bf16_candidate_out(
        hidden,
        gate_w,
        gate_ws,
        down_w,
        down_ws,
        topk_ids,
        topk_weights,
        **workspaces,
    )

    assert torch.equal(
        workspaces["topk_pos"][-1],
        torch.full((4,), -1, dtype=torch.int32, device="cuda"),
    )
    assert int(workspaces["seqlens"].sum().item()) == (num_tokens - 1) * 4
    assert torch.count_nonzero(out[-1]).item() == 0
    assert torch.isfinite(out).all()


def test_fuse_moe_mxfp8_k32_bf16_out_cuda_graph_replay(
    minimax_m3_weights,
):
    gate_w, gate_ws, down_w, down_ws = minimax_m3_weights
    num_tokens = 64
    hidden = torch.randn(
        (num_tokens, 6144),
        dtype=torch.bfloat16,
        device="cuda",
    ) / 10
    topk_ids = make_topk_ids(num_tokens, "balanced")
    topk_weights = torch.full(
        (num_tokens, 4),
        0.25,
        dtype=torch.float32,
        device="cuda",
    )
    workspaces = make_fused_workspaces(num_tokens)

    for _ in range(3):
        hpc.fuse_moe_mxfp8_k32_bf16_candidate_out(
            hidden,
            gate_w,
            gate_ws,
            down_w,
            down_ws,
            topk_ids,
            topk_weights,
            **workspaces,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hpc.fuse_moe_mxfp8_k32_bf16_candidate_out(
            hidden,
            gate_w,
            gate_ws,
            down_w,
            down_ws,
            topk_ids,
            topk_weights,
            **workspaces,
        )

    hidden.copy_(torch.randn_like(hidden) / 10)
    topk_ids.copy_(make_topk_ids(num_tokens, "hot"))
    graph.replay()
    torch.cuda.synchronize()
    ref = hpc.fuse_moe_mxfp8_k32_bf16_candidate(
        hidden,
        gate_w,
        gate_ws,
        down_w,
        down_ws,
        topk_ids,
        topk_weights,
    )
    assert_marlin_calibrated_close(workspaces["output"], ref)


@pytest.mark.parametrize("n,k", [(384, 6144), (6144, 192)])
def test_group_gemm_mxfp8_k32_correctness(n, k):
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=4, n=n, k=k, seqlens_list=[3, 0, 5, 1], seed=n + k
    )
    hpc.validate_mxfp8_k32_scale_codes(xs, ws)
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    rel = torch.linalg.vector_norm((out.float() - ref.float()).flatten()) / torch.linalg.vector_norm(
        ref.float().flatten()
    )
    assert torch.isfinite(out).all()
    assert rel.item() < 3e-3


@pytest.mark.parametrize("n,k", [(384, 6144), (6144, 192)])
def test_group_gemm_mxfp8_k32_candidate_marlin_calibrated_tolerance(n, k):
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=4, n=n, k=k, seqlens_list=[3, 0, 5, 1], seed=17 + n + k
    )
    hpc.validate_mxfp8_k32_scale_codes(xs, ws)
    out = hpc.group_gemm_mxfp8_k32_candidate(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    assert_marlin_calibrated_close(out, ref)


def test_group_gemm_mxfp8_k32_candidate_down_m16_bm8_boundaries():
    seqlens_list = [0, 1, 7, 8, 9, 15, 16, 8] + [0] * 120
    assert sum(seqlens_list) == 64
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=128, n=6144, k=192, seqlens_list=seqlens_list, seed=20260812
    )
    hpc.validate_mxfp8_k32_scale_codes(xs, ws)
    out = hpc.group_gemm_mxfp8_k32_candidate(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    assert_marlin_calibrated_close(out, ref)


def test_group_gemm_mxfp8_k32_k192_six_scale_groups():
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=2, n=6144, k=192, seqlens_list=[2, 2], seed=123
    )
    xs[:] = torch.tensor([120, 121, 122, 123, 124, 125], dtype=torch.uint8, device="cuda")
    ws[:] = torch.arange(120, 126, dtype=torch.uint8, device="cuda").view(1, 1, 6)
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-3, atol=3e-2)


@pytest.mark.parametrize("n,k", [(6144, 192), (384, 6144)])
def test_group_gemm_mxfp8_k32_adversarial_bitpattern(n, k):
    num_group = 4
    seqlens = torch.tensor([1, 0, 2, 5], dtype=torch.int32, device="cuda")
    cu = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seqlens]), dim=0
    ).to(torch.int32)
    total = int(cu[-1].item())
    groups = k // 32

    base = torch.ones((total, groups, 32), dtype=torch.float32, device="cuda")
    signs = torch.where(
        torch.arange(32, device="cuda") % 2 == 0,
        torch.ones((), device="cuda"),
        -torch.ones((), device="cuda"),
    )
    base[1::2] *= signs
    x = base.reshape(total, k).to(torch.float8_e4m3fn)

    w_base = torch.ones((num_group, n, groups, 32), dtype=torch.float32, device="cuda")
    w_base[:, 1::3] *= signs
    w = w_base.reshape(num_group, n, k).to(torch.float8_e4m3fn)

    scale_codes = torch.tensor([0, 1, 120, 127, 253, 254], dtype=torch.uint8, device="cuda")
    xs = scale_codes[torch.arange(total * groups, device="cuda") % scale_codes.numel()].reshape(
        total, groups
    )
    ws = scale_codes[
        (torch.arange(num_group * n * groups, device="cuda") * 5) % scale_codes.numel()
    ].reshape(num_group, n, groups)

    hpc.validate_mxfp8_k32_scale_codes(xs, ws)
    hpc.validate_mxfp8_k32_metadata(seqlens, cu, total)
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    assert torch.equal(out.cpu().view(torch.int16), ref.cpu().view(torch.int16))


def test_group_gemm_mxfp8_k32_graph_and_output():
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=2, n=384, k=6144, seqlens_list=[2, 2], seed=456
    )
    output = torch.empty((x.shape[0], w.shape[1]), dtype=torch.bfloat16, device="cuda")
    hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu, output=output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu, output=output)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("avg", [8, 16, 17, 64, 65])
@pytest.mark.parametrize("n,k", [(384, 6144), (6144, 192)])
def test_group_gemm_mxfp8_k32_dispatch_coverage(avg, n, k):
    seqlens_list = [avg, avg, 0, 2 * avg]
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=4, n=n, k=k, seqlens_list=seqlens_list, seed=avg + n
    )
    hpc.validate_mxfp8_k32_metadata(seqlens, cu, x.shape[0])
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    rel = torch.linalg.vector_norm((out.float() - ref.float()).flatten()) / torch.linalg.vector_norm(
        ref.float().flatten()
    )
    assert rel.item() < 3e-3


def test_group_gemm_mxfp8_k32_metadata_validator():
    seqlens = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    bad_cu = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="differences"):
        hpc.validate_mxfp8_k32_metadata(seqlens, bad_cu, 3)


def test_group_gemm_mxfp8_k32_rejects_scale_255_in_setup():
    scale = torch.tensor([254, 255], dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="255"):
        hpc.validate_mxfp8_k32_scale_codes(scale)


def test_group_gemm_mxfp8_k32_sanitizer_smoke():
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=2, n=384, k=6144, seqlens_list=[1, 1], seed=789
    )
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    assert out.shape == (2, 384)
