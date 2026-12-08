"""
Tests for the prepared SM90 all-gather matmul (prepare_all_gather_matmul on Hopper).

Run with pytest (uses every visible GPU, at least two):
    pytest tests/comm/test_all_gather_matmul_sm90.py -vv -s

Run standalone:
    python tests/comm/test_all_gather_matmul_sm90.py --correctness
    python tests/comm/test_all_gather_matmul_sm90.py --benchmark [--k 8192] [--n 1280,1024,4096]
"""

import argparse
import random

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flashinfer.comm import prepare_all_gather_matmul
from flashinfer.utils import get_compute_capability


def _setup(rank: int, world_size: int, port: int):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    return device, dist.group.WORLD


def _reference(inp, w, group):
    world_size = dist.get_world_size(group)
    gathered = torch.empty(
        (world_size * inp.shape[0], inp.shape[1]), device=inp.device, dtype=inp.dtype
    )
    dist.all_gather_into_tensor(gathered, inp, group=group)
    return gathered @ w


def _weight(k, n, k_major, device, dtype):
    if k_major:
        # The .t() view of a contiguous [N, K] parameter, as linear layers hold it.
        return (torch.randn(n, k, device=device, dtype=dtype) / k**0.5).t()
    return torch.randn(k, n, device=device, dtype=dtype) / k**0.5


def _check(out, ref):
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def _correctness(rank, world_size, port, dtype):
    device, group = _setup(rank, world_size, port)
    torch.manual_seed(1234 + rank)
    k = 8192
    max_rows = 2048
    for n, k_major in ((1280, True), (1024, True), (4096, True), (1536, False)):
        w = _weight(k, n, k_major, device, dtype)
        launcher = prepare_all_gather_matmul(
            torch.empty(max_rows, k, device=device, dtype=dtype),
            w,
            group,
            max_rows=max_rows,
        )
        # Eager: shard sizes below, at and above a tile, not tile multiples, and
        # pushed in one or several chunks (the last one partial).
        for m in (1, 4, 37, 64, 65, 128, 200, 640, 1024, 1500, max_rows):
            for _ in range(3):
                inp = torch.randn(m, k, device=device, dtype=dtype)
                _check(launcher(inp), _reference(inp, w, group))
        # Captured: replays see new inputs, and interleave with eager launches.
        for m in (8, 256, 777, 1100):
            static_inp = torch.randn(m, k, device=device, dtype=dtype)
            launcher(static_inp)  # warm up the Triton compile outside capture
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = launcher(static_inp)
            for _ in range(3):
                static_inp.copy_(torch.randn(m, k, device=device, dtype=dtype))
                graph.replay()
                _check(static_out, _reference(static_inp, w, group))
                eager_inp = torch.randn(m // 2 + 1, k, device=device, dtype=dtype)
                _check(launcher(eager_inp), _reference(eager_inp, w, group))
        if rank == 0:
            print(f"SM90 all-gather matmul N={n} k_major={k_major}: passed")
    # A launcher bound to a larger capacity than the prepared scratch grows it
    # eagerly, but not after a capture pinned it.
    with pytest.raises(RuntimeError, match="pinned"):
        prepare_all_gather_matmul(
            torch.empty(1, k, device=device, dtype=dtype),
            _weight(k, 1024, True, device, dtype),
            group,
            max_rows=4 * max_rows,
        )
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="needs at least 2 CUDA devices"
)
@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda:0"))[0] != 9,
    reason="the SM90 route runs only on Hopper",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_prepared_all_gather_matmul_sm90(dtype):
    port = random.randint(30000, 60000)
    world_size = torch.cuda.device_count()
    mp.spawn(_correctness, args=(world_size, port, dtype), nprocs=world_size, join=True)


def _benchmark(rank, world_size, port, k, ns, ms):
    device, group = _setup(rank, world_size, port)
    dtype = torch.bfloat16
    iters, warmup = 30, 5

    def timed(fn):
        for _ in range(warmup):
            fn()
        dist.barrier(group)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iters):
                fn()
        dist.barrier(group)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        t = torch.tensor([start.elapsed_time(end) * 1e3 / iters], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
        return t.item()

    max_m = max(ms)
    for n in ns:
        w = _weight(k, n, True, device, dtype)
        launcher = prepare_all_gather_matmul(
            torch.empty(max_m, k, device=device, dtype=dtype), w, group, max_rows=max_m
        )
        for m in ms:
            inp = torch.randn(m, k, device=device, dtype=dtype)
            gathered = torch.empty(world_size * m, k, device=device, dtype=dtype)
            t_fused = timed(lambda: launcher(inp))
            t_ag = timed(
                lambda: dist.all_gather_into_tensor(gathered, inp, group=group)
            )
            t_mm = timed(lambda: gathered @ w)
            if rank == 0:
                tflops = 2 * world_size * m * n * k / (t_fused * 1e-6) / 1e12
                print(
                    f"N={n:5d} M/rank={m:5d}: fused {t_fused:8.1f} us ({tflops:5.0f} TFLOP/s) | "
                    f"NCCL AG {t_ag:8.1f} + cuBLAS {t_mm:8.1f} = {t_ag + t_mm:8.1f} us | "
                    f"speedup {(t_ag + t_mm) / t_fused:4.2f}x"
                )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--n", default="1280,1024,4096")
    parser.add_argument("--m", default="64,128,256,512,1024,2048")
    args = parser.parse_args()
    world_size = torch.cuda.device_count()
    port = random.randint(30000, 60000)
    if args.correctness:
        for dtype in (torch.bfloat16, torch.float16):
            mp.spawn(
                _correctness,
                args=(world_size, port, dtype),
                nprocs=world_size,
                join=True,
            )
            port += 1
    if args.benchmark:
        mp.spawn(
            _benchmark,
            args=(
                world_size,
                port,
                args.k,
                [int(v) for v in args.n.split(",")],
                [int(v) for v in args.m.split(",")],
            ),
            nprocs=world_size,
            join=True,
        )
