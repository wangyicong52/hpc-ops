import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import pytest
import torch

import hpc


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


def test_group_gemm_mxfp8_k32_k192_six_scale_groups():
    x, xs, w, ws, seqlens, cu = make_inputs(
        num_group=2, n=6144, k=192, seqlens_list=[2, 2], seed=123
    )
    xs[:] = torch.tensor([120, 121, 122, 123, 124, 125], dtype=torch.uint8, device="cuda")
    ws[:] = torch.arange(120, 126, dtype=torch.uint8, device="cuda").view(1, 1, 6)
    out = hpc.group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    ref = ref_group_gemm_mxfp8_k32(x, xs, w, ws, seqlens, cu)
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-3, atol=3e-2)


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


@pytest.mark.parametrize("avg", [8, 16, 32, 48, 64])
@pytest.mark.parametrize("n,k", [(384, 6144), (6144, 192)])
def test_group_gemm_mxfp8_k32_dispatch_coverage(avg, n, k):
    seqlens_list = [avg, avg, 0, max(1, avg // 2)]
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
