"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Hopper (SM90) prepared all-gather matmul.

Push-wait all-gather matmul for one NVLink-connected NCCL group, built for
sequence-parallel tensor parallelism: each rank holds a ``[M, K]`` token shard,
and every rank computes ``all_gather(inp) @ w`` (``[world_size * M, N]`` in the
group's rank order) without waiting for the whole gather.

One launch is:

1. a copy of the local shard into this rank's own scratch slot, then a
   symmetric-memory barrier, both on the caller's stream: past the barrier,
   every peer has finished reading its scratch from the previous launch;
2. copy-engine pushes to every peer, each peer on its own side stream: the
   local shard is copied into the peer's symmetric scratch slot of this rank in
   up to ``_MAX_CHUNKS`` row chunks, and after each chunk a stream memory
   operation sets that chunk's readiness flag on the peer;
3. a persistent Triton GEMM on the caller's stream over the scratch. It
   computes the local rows while the pushes are in flight, then the peers'
   rows chunk by chunk as their flags are set (an acquire spin on the flag,
   which a copy engine sets, so no SM is needed to make progress);
4. joining the side streams and clearing the flags.

Every shard is read from the scratch, so the GEMM has one pipelined K loop.

The scratch (``world_size x pitch x K``) and the flags are allocated once per
(device, process group, dtype, ``K``) and shared by every launcher of that
group, sized for the largest ``max_rows`` prepared. Everything after
``prepare_all_gather_matmul_sm90`` is asynchronous and CUDA-graph capturable:
no allocation besides the output, no collective, no host synchronization. The
copies, flag writes and flag clear are copy-engine work and the barrier and
GEMM are kernels, so replays of a captured launch interleave with eager ones.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# Shard rows are padded to this granule in the scratch.
_ROW_GRANULE = 128
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit
def _tile_coords(tile, tiles_m, tiles_n, GROUP_M: tl.constexpr):
    """Grouped (L2-friendly) order of the tiles of one shard."""
    tiles_in_group = GROUP_M * tiles_n
    group = tile // tiles_in_group
    first_m = group * GROUP_M
    group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    pid_m = first_m + (tile % tiles_in_group) % group_m
    pid_n = (tile % tiles_in_group) // group_m
    return pid_m, pid_n


@triton.jit(do_not_specialize=["M", "CHUNK_TILES_M", "NUM_CHUNKS"])
def _sm90_all_gather_matmul_kernel(
    a_desc,
    b_desc,
    out_desc,
    flags_ptr,
    M,
    N,
    K,
    CHUNK_TILES_M,
    NUM_CHUNKS,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    PEERS: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    B_K_MAJOR: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Persistent over the tiles of all shards: the local shard first, then
    the peers' shards chunk by chunk (chunk 0 of peers ``RANK - 1``,
    ``RANK - 2``, ..., then chunk 1, ...), in the order the pushes land. A
    program waits for a chunk's flag before its first tile of that chunk."""
    pid = tl.program_id(axis=0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    local_tiles = tiles_m * tiles_n
    chunk_tiles = CHUNK_TILES_M * tiles_n
    total_tiles = local_tiles + NUM_CHUNKS * (WORLD_SIZE - 1) * chunk_tiles
    k_tiles = tl.cdiv(K, BLOCK_K)
    dtype = out_desc.dtype
    waited = pid * 0 - 1  # last (chunk, peer) slot whose flag this program saw
    for tile_id in range(pid, total_tiles, NUM_PROGRAMS):
        if tile_id < local_tiles:
            peer = tile_id * 0 + RANK
            pid_m, pid_n = _tile_coords(tile_id, tiles_m, tiles_n, GROUP_M)
        else:
            t = tile_id - local_tiles
            slot = t // chunk_tiles
            chunk = slot // PEERS
            peer = (RANK - 1 - slot % PEERS + WORLD_SIZE) % WORLD_SIZE
            pid_m, pid_n = _tile_coords(
                t % chunk_tiles, CHUNK_TILES_M, tiles_n, GROUP_M
            )
            pid_m += chunk * CHUNK_TILES_M
            if slot != waited:
                # A copy engine sets the flag once the chunk landed.
                flag = flags_ptr + peer * MAX_CHUNKS + chunk
                while tl.atomic_add(flag, 0, sem="acquire", scope="sys") == 0:
                    pass
                waited = slot
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        # The last chunk can end before its last tile row.
        if off_m < M:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ki in tl.range(0, k_tiles, num_stages=NUM_STAGES):
                a = a_desc.load([peer, off_m, ki * BLOCK_K]).reshape(BLOCK_M, BLOCK_K)
                if B_K_MAJOR:
                    b = b_desc.load([off_n, ki * BLOCK_K]).T
                else:
                    b = b_desc.load([ki * BLOCK_K, off_n])
                acc = tl.dot(a, b, acc)
            out_desc.store(
                [peer, off_m, off_n], acc.to(dtype).reshape(1, BLOCK_M, BLOCK_N)
            )


@dataclass(frozen=True)
class _KernelConfig:
    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_stages: int
    num_warps: int


def _kernel_config(m: int, n: int) -> _KernelConfig:
    """Tile shape by shard rows and output width.
    ``FLASHINFER_SM90_AG_MATMUL_CONFIG`` (``BM,BN,BK,GROUP_M,STAGES,WARPS``)
    overrides it, for tuning."""
    override = os.environ.get("FLASHINFER_SM90_AG_MATMUL_CONFIG")
    if override:
        return _KernelConfig(*(int(v) for v in override.split(",")))
    block_m, warps = (64, 4) if m <= 64 else (128, 8)
    # Narrow outputs have few column tiles: 128-wide tiles fill more SMs.
    if n % 256 == 0 and n > 2048:
        return _KernelConfig(block_m, 256, 64, 8, 3, warps)
    return _KernelConfig(block_m, 128, 64, 8, 4, warps)


# Peers push their shard in at most this many row chunks, each with its own
# flag, so the GEMM starts on a peer's rows before its whole shard landed.
_MAX_CHUNKS = 8
# Smallest chunk worth its own copy and flag;
# ``FLASHINFER_SM90_AG_MATMUL_MIN_CHUNK_ROWS`` overrides it, for tuning.
_MIN_CHUNK_ROWS = 512


def _chunking(m: int, block_m: int) -> tuple[int, int]:
    """(tile rows per chunk, number of chunks) of an ``m``-row shard."""
    min_rows = int(
        os.environ.get("FLASHINFER_SM90_AG_MATMUL_MIN_CHUNK_ROWS", _MIN_CHUNK_ROWS)
    )
    chunks = max(1, min(_MAX_CHUNKS, m // min_rows))
    chunk_tiles_m = triton.cdiv(triton.cdiv(m, chunks), block_m)
    return chunk_tiles_m, triton.cdiv(m, chunk_tiles_m * block_m)


@dataclass
class _Workspace:
    """Per (device, group, dtype, K) symmetric scratch and flags.

    ``scratch[p]`` receives peer ``p``'s shard; ``flags[p]`` is set once it
    landed. Peers' views are resolved once.
    """

    rank: int
    world_size: int
    k: int
    dtype: torch.dtype
    pitch: int
    scratch: torch.Tensor
    scratch_handle: Any
    flags: torch.Tensor
    flags_handle: Any
    # Peer p's scratch slot for this rank's shard, and peer p's flags.
    peer_slots: list = field(default_factory=list)
    peer_flags: list = field(default_factory=list)
    streams: list = field(default_factory=list)
    # Set by a captured launch: captured graphs bake the scratch addresses.
    pinned: bool = False


_WORKSPACES: dict[tuple, _Workspace] = {}


def _group_max(value: int, group: dist.ProcessGroup, device: torch.device) -> int:
    t = torch.tensor([value], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return int(t.item())


def _workspace(
    group: dist.ProcessGroup,
    device: torch.device,
    dtype: torch.dtype,
    k: int,
    rows: int,
) -> _Workspace:
    """The group's workspace with room for ``rows`` rows per shard.

    Collective when it is created or grown: every rank of ``group`` must call
    it, in the same order, with the same ``rows`` decision.
    """
    key = (device.index, group.group_name, dtype, k)
    ws = _WORKSPACES.get(key)
    pitch = triton.cdiv(_group_max(rows, group, device), _ROW_GRANULE) * _ROW_GRANULE
    if ws is not None and ws.pitch >= pitch:
        return ws
    if ws is not None and ws.pinned:
        raise RuntimeError(
            f"SM90 all-gather matmul scratch is pinned at {ws.pitch} rows by a "
            f"captured CUDA graph; prepare max_rows >= {rows} before capturing"
        )
    if not symm_mem.is_symm_mem_enabled_for_group(group.group_name):
        symm_mem.enable_symm_mem_for_group(group.group_name)
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    scratch = symm_mem.empty((world_size, pitch, k), dtype=dtype, device=device)
    scratch_handle = symm_mem.rendezvous(scratch, group.group_name)
    # uint32: the copy engines set the flags with stream_write_value32_.
    # flags[p * _MAX_CHUNKS + c]: chunk c of peer p's shard landed.
    flags = symm_mem.empty(
        (world_size * _MAX_CHUNKS,), dtype=torch.uint32, device=device
    )
    flags.zero_()
    flags_handle = symm_mem.rendezvous(flags, group.group_name)
    peer_slots: list = []
    peer_flags: list = []
    for peer in range(world_size):
        if peer == rank:
            peer_slots.append(None)
            peer_flags.append(None)
            continue
        peer_scratch = scratch_handle.get_buffer(peer, (world_size, pitch, k), dtype)
        peer_slots.append(peer_scratch[rank])
        peer_flags.append(
            flags_handle.get_buffer(peer, (world_size * _MAX_CHUNKS,), torch.uint32)
        )
    torch.cuda.synchronize(device)
    # Every rank's flags are zero before any rank pushes.
    dist.barrier(group)
    ws = _Workspace(
        rank=rank,
        world_size=world_size,
        k=k,
        dtype=dtype,
        pitch=pitch,
        scratch=scratch,
        scratch_handle=scratch_handle,
        flags=flags,
        flags_handle=flags_handle,
        peer_slots=peer_slots,
        peer_flags=peer_flags,
        streams=[torch.cuda.Stream(device=device) for _ in range(world_size - 1)],
    )
    _WORKSPACES[key] = ws
    return ws


def _check_operands(inp: torch.Tensor, w: torch.Tensor) -> tuple[int, bool]:
    """``(N, B is K-major)`` for a logical ``[K, N]`` weight."""
    if inp.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"SM90 all-gather matmul supports bf16/fp16, got {inp.dtype}")
    if w.dtype != inp.dtype:
        raise ValueError("inp and w must have the same dtype")
    if inp.ndim != 2 or w.ndim != 2 or w.shape[0] != inp.shape[1]:
        raise ValueError(
            f"expected inp [M, K] and w [K, N], got {tuple(inp.shape)} and "
            f"{tuple(w.shape)}"
        )
    k, n = int(w.shape[0]), int(w.shape[1])
    if k % 64 != 0 or n % 64 != 0:
        raise ValueError(f"K and N must be multiples of 64, got K={k}, N={n}")
    if w.stride(0) == 1 and w.stride(1) == k:
        return n, True  # w.t() of a contiguous [N, K] parameter
    if w.is_contiguous():
        return n, False
    raise ValueError(
        "w must be contiguous [K, N] or the .t() view of a contiguous [N, K]"
    )


def _launch(
    ws: _Workspace,
    inp: torch.Tensor,
    w: torch.Tensor,
    n: int,
    b_k_major: bool,
    out: torch.Tensor,
    num_sms: int,
) -> None:
    m, k = int(inp.shape[0]), int(inp.shape[1])
    world_size, rank = ws.world_size, ws.rank
    if torch.cuda.is_current_stream_capturing():
        ws.pinned = True
    cfg = _kernel_config(m, n)
    chunk_tiles_m, num_chunks = _chunking(m, cfg.block_m)
    chunk_rows = chunk_tiles_m * cfg.block_m
    main = torch.cuda.current_stream()
    # The own slot is read only by this rank's GEMMs, which run in stream order.
    ws.scratch[rank, :m].copy_(inp)
    # Peers have consumed their previous scratch and cleared their flags.
    ws.scratch_handle.barrier(channel=0)
    for i, shift in enumerate(range(1, world_size)):
        peer = (rank + shift) % world_size
        stream = ws.streams[i]
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            for chunk in range(num_chunks):
                rows = slice(chunk * chunk_rows, min(m, (chunk + 1) * chunk_rows))
                ws.peer_slots[peer][rows].copy_(inp[rows])
                torch.ops.symm_mem.stream_write_value32_(
                    ws.peer_flags[peer], rank * _MAX_CHUNKS + chunk, 1
                )
    a = TensorDescriptor(
        ws.scratch,
        [world_size, m, k],
        [ws.pitch * k, k, 1],
        [1, cfg.block_m, cfg.block_k],
    )
    if b_k_major:
        b = TensorDescriptor.from_tensor(w.t(), [cfg.block_n, cfg.block_k])
    else:
        b = TensorDescriptor.from_tensor(w, [cfg.block_k, cfg.block_n])
    c = TensorDescriptor(
        out, [world_size, m, n], [m * n, n, 1], [1, cfg.block_m, cfg.block_n]
    )
    tiles_n = triton.cdiv(n, cfg.block_n)
    tiles = (
        triton.cdiv(m, cfg.block_m) + (world_size - 1) * num_chunks * chunk_tiles_m
    ) * tiles_n
    grid = min(num_sms, tiles)
    _sm90_all_gather_matmul_kernel[(grid,)](
        a,
        b,
        c,
        ws.flags,
        m,
        n,
        k,
        chunk_tiles_m,
        num_chunks,
        RANK=rank,
        WORLD_SIZE=world_size,
        PEERS=max(world_size - 1, 1),
        MAX_CHUNKS=_MAX_CHUNKS,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        GROUP_M=cfg.group_m,
        NUM_PROGRAMS=grid,
        B_K_MAJOR=b_k_major,
        NUM_STAGES=cfg.num_stages,
        num_warps=cfg.num_warps,
    )
    for stream in ws.streams:
        main.wait_stream(stream)
    ws.flags.zero_()


@dataclass
class Sm90AllGatherMatmul:
    """A prepared launcher: bound weight and group, at most ``max_rows`` rows
    per shard. ``launcher(inp)`` returns ``all_gather(inp) @ w``."""

    group: dist.ProcessGroup = field(repr=False)
    weight: torch.Tensor = field(repr=False)
    n: int
    b_k_major: bool
    max_rows: int
    device: torch.device
    dtype: torch.dtype
    workspace: _Workspace = field(repr=False)
    num_sms: int
    verbose: bool = False

    def __call__(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if inp.device != self.device or inp.dtype != self.dtype:
            raise ValueError("prepared all-gather matmul input device/dtype changed")
        if inp.ndim != 2 or int(inp.shape[1]) != self.workspace.k:
            raise ValueError(
                f"prepared all-gather matmul input must be [M, {self.workspace.k}]"
            )
        if not inp.is_contiguous():
            # A strided copy would take an SM that the spinning GEMM may hold.
            raise ValueError("prepared all-gather matmul input must be contiguous")
        m = int(inp.shape[0])
        if m > self.max_rows:
            raise ValueError(
                f"prepared all-gather matmul takes at most {self.max_rows} rows, got {m}"
            )
        world_size = self.workspace.world_size
        if out is None:
            out = torch.empty(
                (world_size * m, self.n), dtype=self.dtype, device=self.device
            )
        elif out.shape != (world_size * m, self.n) or not out.is_contiguous():
            raise ValueError("out must be a contiguous [world_size * M, N] tensor")
        if m == 0:
            return out
        _launch(
            self.workspace, inp, self.weight, self.n, self.b_k_major, out, self.num_sms
        )
        if self.verbose and self.workspace.rank == 0:
            print(
                f"SM90 all-gather matmul: world_size={world_size}, M={m}/"
                f"{self.max_rows}, K={self.workspace.k}, N={self.n}"
            )
        return out


def prepare_all_gather_matmul_sm90(
    inp: torch.Tensor,
    w: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    max_rows: Optional[int] = None,
    verbose: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind ``w`` (logical ``[K, N]``: contiguous, or the ``.t()`` view of a
    contiguous ``[N, K]`` parameter) and ``group``, and size the group's
    symmetric scratch for ``max_rows`` rows per shard (default
    ``inp.shape[0]``).

    Collective: every rank of ``group`` prepares its launchers in the same
    order. Prepare every launcher eagerly before capturing a CUDA graph that
    calls one.
    """
    if not inp.is_cuda or torch.cuda.get_device_capability(inp.device)[0] != 9:
        raise ValueError("the SM90 all-gather matmul needs a Hopper (SM90) device")
    n, b_k_major = _check_operands(inp, w)
    rows = int(inp.shape[0]) if max_rows is None else int(max_rows)
    if rows < inp.shape[0]:
        raise ValueError(f"max_rows={rows} is smaller than inp's {inp.shape[0]} rows")
    ws = _workspace(group, inp.device, inp.dtype, int(inp.shape[1]), rows)
    return Sm90AllGatherMatmul(
        group=group,
        weight=w,
        n=n,
        b_k_major=b_k_major,
        max_rows=rows,
        device=inp.device,
        dtype=inp.dtype,
        workspace=ws,
        num_sms=torch.cuda.get_device_properties(inp.device).multi_processor_count,
        verbose=verbose,
    )


__all__ = ["Sm90AllGatherMatmul", "prepare_all_gather_matmul_sm90"]
