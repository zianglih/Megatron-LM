#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Benchmark ChunkedOptimizerStateOffloader across precision-aware FP32, BF16, and scaled FP16.

Supports single-GPU and multi-GPU (``torchrun --nproc_per_node=8``) full-node PCIe/DDR5
contention benchmarks, plus end-to-end Megatron ``DistributedOptimizer`` ``step()``,
``state_dict()``, and ``load_state_dict_without_device_cast()`` timing.

Example usage:
    # 1. Single-GPU large-shard + many-tensor sweep:
    python3 tools/benchmark_chunked_offload_precision_aware.py \
        --workload large_shards --iters 10 --warmup 3

    # 2. 8-GPU full-node contention sweep:
    torchrun --nproc_per_node=8 tools/benchmark_chunked_offload_precision_aware.py \
        --workload large_shards --iters 10 --warmup 3

    # 3. Many-tensor stress test (exposes per-parameter & scale transfer overhead):
    torchrun --nproc_per_node=8 tools/benchmark_chunked_offload_precision_aware.py \
        --workload many_tensors --iters 10 --warmup 3

    # 4. End-to-end Megatron DistributedOptimizer step + checkpoint state_dict benchmark:
    torchrun --nproc_per_node=8 tools/benchmark_chunked_offload_precision_aware.py \
        --workload dist_opt --iters 10 --warmup 3
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import pathlib
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist

try:
    from transformer_engine.pytorch.optimizers import FusedAdam
except ImportError as exc:
    raise RuntimeError(
        "This benchmark requires Transformer Engine's precision-aware FusedAdam."
    ) from exc

from megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload import (
    ChunkedOptimizerStateOffloader,
)

MIB = 1024**2
GIB = 1024**3

DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

ALL_MODES = (
    ("bf16_rem", "bf16", "bf16", True),
    ("fp16_rem", "fp16", "fp16", True),
    ("fp32_rem", "fp32", "fp32", True),
    ("bf16_fp32m", "bf16", "bf16", False),
    ("fp16_fp32m", "fp16", "fp16", False),
    ("fp32_fp32m", "fp32", "fp32", False),
)
MODE_BY_NAME = {name: (m_dt, v_dt, rem) for name, m_dt, v_dt, rem in ALL_MODES}


@dataclass
class BenchResult:
    workload: str
    mode: str
    exp_avg_dtype: str
    exp_avg_sq_dtype: str
    store_param_remainders: bool
    world_size: int
    num_tensors: int
    total_params_per_gpu: int
    num_chunks: int
    chunk_size_mb: int
    offload_state_bytes_per_gpu: int
    step_median_ms: float
    step_mean_ms: float
    step_min_ms: float
    step_p95_ms: float
    full_cycle_median_ms: float
    full_cycle_mean_ms: float
    full_cycle_min_ms: float
    full_cycle_p95_ms: float
    eff_bidir_bw_gbs_per_gpu: float
    eff_bidir_bw_gbs_node: float
    static_hbm_mib: float
    peak_hbm_alloc_mib: float
    peak_hbm_reserved_mib: float
    staging_delta_mib: float
    pinned_state_mib: float
    pinned_scale_mib: float
    gpu_scale_count: int
    cpu_scale_count: int
    prefetch_cpu_ms: float
    step_subset_cpu_ms: float
    d2h_cpu_ms: float
    compute_gpu_ms: float
    sync_ckpt_ms: float
    dist_state_dict_ms: float | None
    load_state_dict_ms: float | None


def _parse_cpulist(cpulist: str) -> set[int]:
    cpus: set[int] = set()
    for part in cpulist.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _bind_to_gpu_numa(local_rank: int) -> int | None:
    """Pin process CPU affinity and memory allocation policy to the GPU's local NUMA node."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        pci_by_idx: dict[int, str] = {}
        for line in out.splitlines():
            if "," not in line:
                continue
            idx_s, bus = [x.strip() for x in line.split(",", 1)]
            parts = bus.lower().split(":")
            pci_by_idx[int(idx_s)] = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        phys_idx = int(visible.split(",")[local_rank]) if visible else local_rank
        bus_id = pci_by_idx.get(phys_idx)
        if not bus_id:
            return None
        numa_path = pathlib.Path(f"/sys/bus/pci/devices/{bus_id}/numa_node")
        if not numa_path.is_file():
            return None
        numa_node = int(numa_path.read_text().strip())
        if numa_node < 0:
            return None
        cpulist_path = pathlib.Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        if cpulist_path.is_file():
            cpus = _parse_cpulist(cpulist_path.read_text().strip())
            if cpus:
                os.sched_setaffinity(0, cpus)
        try:
            libnuma = ctypes.CDLL("libnuma.so.1")
            if libnuma.numa_available() >= 0:
                libnuma.numa_set_preferred(ctypes.c_int(numa_node))
        except OSError:
            pass
        return numa_node
    except Exception:
        return None


def _init_dist(bind_numa: bool = True) -> tuple[int, int, int, int | None]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        numa_node = _bind_to_gpu_numa(local_rank) if bind_numa else None
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, numa_node
    numa_node = _bind_to_gpu_numa(0) if bind_numa else None
    torch.cuda.set_device(0)
    return 0, 1, 0, numa_node


def _barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def _max_across_ranks(value: float, world_size: int, device: torch.device) -> float:
    if world_size == 1:
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _count_state_and_scales(
    inner: Any, params: list[torch.Tensor]
) -> tuple[float, float, int, int]:
    state_bytes = 0
    scale_cpu_bytes = 0
    gpu_scales = 0
    cpu_scales = 0
    for p in params:
        for val in inner.state.get(p, {}).values():
            if isinstance(val, torch.Tensor) and val.device.type == "cpu":
                state_bytes += val.numel() * val.element_size()
    scales_map = getattr(inner, "_scales", None)
    if isinstance(scales_map, dict):
        for p in params:
            p_scales = scales_map.get(p)
            if not isinstance(p_scales, dict):
                continue
            for val in p_scales.values():
                if not isinstance(val, torch.Tensor):
                    continue
                if val.is_cuda:
                    gpu_scales += 1
                else:
                    cpu_scales += 1
                    scale_cpu_bytes += val.numel() * val.element_size()
    return state_bytes / MIB, scale_cpu_bytes / MIB, gpu_scales, cpu_scales


def _build_synthetic_workload(
    workload: str,
    device: torch.device,
    exp_avg_dtype: torch.dtype,
    exp_avg_sq_dtype: torch.dtype,
    store_param_remainders: bool,
    chunk_size_mb: int,
    num_tensors_override: int | None,
    elems_per_tensor_override: int | None,
) -> tuple[list[torch.nn.Parameter], FusedAdam, ChunkedOptimizerStateOffloader]:
    if workload == "large_shards":
        # 64 x 33,030,144 ~= 2.11B params/GPU (Kimi-K3 routed-expert shape 3*3584*3072),
        # yielding ~12.6 GiB/GPU (101 GiB/node on 8 GPUs) at 6 B/param and ~48-80 chunks @ 256 MB.
        num_tensors = num_tensors_override or 64
        elems_per_tensor = elems_per_tensor_override or (3 * 3584 * 3072)
    elif workload == "many_tensors":
        # 1,024 distinct tensors per GPU (537M params/GPU -> ~13-25 chunks of ~40-80 tensors/chunk),
        # specifically stressing per-parameter Python / DMA / scale handling overhead.
        num_tensors = num_tensors_override or 1024
        elems_per_tensor = elems_per_tensor_override or (512 * 1024)
    else:
        raise ValueError(f"Unsupported synthetic workload: {workload}")

    torch.manual_seed(42)
    params = []
    for idx in range(num_tensors):
        p = torch.nn.Parameter(
            torch.randn(elems_per_tensor, dtype=torch.bfloat16, device=device) * 0.02
        )
        # Mix tiny (1e-7) and normal gradients so TE per-tensor FP16 scales actively update.
        grad_scale = 1e-7 if (idx % 2 == 0) else 1e-3
        p.decoupled_grad = (
            torch.randn(elems_per_tensor, dtype=torch.float32, device=device) * grad_scale
        )
        params.append(p)

    # Split into 2 param groups (weight decay + no weight decay) like Megatron.
    param_groups = [
        {"params": params[0::2], "weight_decay": 0.0},
        {"params": params[1::2], "weight_decay": 0.0},
    ]
    optimizer = FusedAdam(
        param_groups,
        lr=1e-4,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=0.0,
        adam_w_mode=True,
        master_weights=True,
        master_weight_dtype=torch.float32,
        exp_avg_dtype=exp_avg_dtype,
        exp_avg_sq_dtype=exp_avg_sq_dtype,
        use_decoupled_grad=True,
        store_param_remainders=store_param_remainders,
    )
    master_dtype = torch.int16 if store_param_remainders else torch.float32
    offloader = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=(),
        chunk_size_bytes=chunk_size_mb * MIB,
        offload_fraction=1.0,
        state_dtypes=(exp_avg_dtype, exp_avg_sq_dtype),
        optimizer_owned_master_dtypes={p: master_dtype for p in params},
    )
    return params, optimizer, offloader


def _build_dist_opt_workload(
    device: torch.device,
    world_size: int,
    exp_avg_dtype: torch.dtype,
    exp_avg_sq_dtype: torch.dtype,
    store_param_remainders: bool,
    chunk_size_mb: int,
    dist_opt_layers: int,
    dist_opt_hidden: int,
) -> tuple[Any, Any, ChunkedOptimizerStateOffloader, list[torch.Tensor]]:
    from megatron.core import parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.transformer import TransformerConfig

    if not mpu.model_parallel_is_initialized():
        mpu.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    class _BlockMLP(torch.nn.Module):
        def __init__(self, num_layers: int, hidden: int):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(num_layers)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(42)
    base_model = _BlockMLP(dist_opt_layers, dist_opt_hidden).to(device=device, dtype=torch.bfloat16)
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, overlap_grad_reduce=False, use_distributed_optimizer=True
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, base_model
    )

    # Populate realistic multi-scale main_grad directly on DDP buffers (skips fwd/bwd cost).
    for idx, p in enumerate(model.parameters()):
        if hasattr(p, "main_grad"):
            scale = 1e-7 if (idx % 2 == 0) else 1e-3
            p.main_grad.copy_(torch.randn_like(p.main_grad) * scale)

    opt_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-4,
        min_lr=0.0,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_eps=1e-8,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        main_params_dtype=torch.float32,
        exp_avg_dtype=exp_avg_dtype,
        exp_avg_sq_dtype=exp_avg_sq_dtype,
        store_param_remainders=store_param_remainders,
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_chunk_size_mb=chunk_size_mb,
        optimizer_state_offload_fraction=1.0,
    )
    opt_config.validate()
    chained_opt = get_megatron_optimizer(opt_config, [model])
    dist_opt = chained_opt.chained_optimizers[0]
    offloader = dist_opt._optimizer_state_offloader
    assert offloader is not None
    inner_params = [p for g in offloader.optimizer.param_groups for p in g["params"]]
    return model, dist_opt, offloader, inner_params


def _run_one_mode(
    workload: str,
    mode: str,
    rank: int,
    world_size: int,
    device: torch.device,
    chunk_size_mb: int,
    warmup: int,
    iters: int,
    num_tensors_override: int | None,
    elems_per_tensor_override: int | None,
    dist_opt_layers: int,
    dist_opt_hidden: int,
    measure_ckpt: bool,
) -> BenchResult:
    m_str, v_str, store_rem = MODE_BY_NAME[mode]
    m_dt = DTYPE_MAP[m_str]
    v_dt = DTYPE_MAP[v_str]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    dist_opt = None
    model = None
    if workload == "dist_opt":
        model, dist_opt, offloader, inner_params = _build_dist_opt_workload(
            device=device,
            world_size=world_size,
            exp_avg_dtype=m_dt,
            exp_avg_sq_dtype=v_dt,
            store_param_remainders=store_rem,
            chunk_size_mb=chunk_size_mb,
            dist_opt_layers=dist_opt_layers,
            dist_opt_hidden=dist_opt_hidden,
        )
        inner = offloader.optimizer
    else:
        inner_params, inner, offloader = _build_synthetic_workload(
            workload=workload,
            device=device,
            exp_avg_dtype=m_dt,
            exp_avg_sq_dtype=v_dt,
            store_param_remainders=store_rem,
            chunk_size_mb=chunk_size_mb,
            num_tensors_override=num_tensors_override,
            elems_per_tensor_override=elems_per_tensor_override,
        )

    total_params = sum(p.numel() for p in inner_params)
    master_itemsize = 2 if store_rem else 4
    bytes_per_param = m_dt.itemsize + v_dt.itemsize + master_itemsize
    offload_state_bytes = total_params * bytes_per_param

    def _run_step() -> tuple[float, float]:
        _barrier(world_size)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if dist_opt is not None:
            dist_opt.step()
            dist_opt.offload_optimizer_state_for_forward()
        else:
            offloader.step()
            offloader.offload_for_forward()
        torch.cuda.current_stream(device).synchronize()
        t_step = (time.perf_counter() - t0) * 1000.0
        offloader._d2h_stream.synchronize()
        torch.cuda.synchronize(device)
        t_full = (time.perf_counter() - t0) * 1000.0
        return t_step, t_full

    # Warmup (first step lazily allocates moments & pins CPU buffers).
    for _ in range(warmup):
        _run_step()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    static_hbm_mib = torch.cuda.memory_allocated(device) / MIB
    torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    full_times_ms: list[float] = []
    for _ in range(iters):
        t_step, t_full = _run_step()
        # Score by slowest rank per iteration (critical path in distributed training).
        step_times_ms.append(_max_across_ranks(t_step, world_size, device))
        full_times_ms.append(_max_across_ranks(t_full, world_size, device))

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / MIB

    # Sub-phase breakdown (1 instrumented steady-state step: CPU enqueue + GPU compute events).
    prefetch_cpu_ms = 0.0
    step_subset_cpu_ms = 0.0
    d2h_cpu_ms = 0.0
    compute_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    orig_prefetch = offloader._prefetch_state
    orig_step_subset = offloader._step_subset
    orig_d2h = offloader._schedule_state_d2h

    def _timed_prefetch(chunk):
        nonlocal prefetch_cpu_ms
        t0 = time.perf_counter()
        out = orig_prefetch(chunk)
        prefetch_cpu_ms += (time.perf_counter() - t0) * 1000.0
        return out

    def _timed_step_subset(*args, **kwargs):
        nonlocal step_subset_cpu_ms
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev_start.record()
        out = orig_step_subset(*args, **kwargs)
        ev_end.record()
        step_subset_cpu_ms += (time.perf_counter() - t0) * 1000.0
        compute_events.append((ev_start, ev_end))
        return out

    def _timed_d2h(params):
        nonlocal d2h_cpu_ms
        t0 = time.perf_counter()
        out = orig_d2h(params)
        d2h_cpu_ms += (time.perf_counter() - t0) * 1000.0
        return out

    offloader._prefetch_state = _timed_prefetch  # type: ignore[method-assign]
    offloader._step_subset = _timed_step_subset  # type: ignore[method-assign]
    offloader._schedule_state_d2h = _timed_d2h  # type: ignore[method-assign]
    try:
        _run_step()
    finally:
        offloader._prefetch_state = orig_prefetch  # type: ignore[method-assign]
        offloader._step_subset = orig_step_subset  # type: ignore[method-assign]
        offloader._schedule_state_d2h = orig_d2h  # type: ignore[method-assign]

    compute_gpu_ms = sum(s.elapsed_time(e) for s, e in compute_events)
    prefetch_cpu_ms = _max_across_ranks(prefetch_cpu_ms, world_size, device)
    step_subset_cpu_ms = _max_across_ranks(step_subset_cpu_ms, world_size, device)
    d2h_cpu_ms = _max_across_ranks(d2h_cpu_ms, world_size, device)
    compute_gpu_ms = _max_across_ranks(compute_gpu_ms, world_size, device)

    # Check state & scale placement during training (after step, before synchronize_for_checkpoint).
    pinned_state_mib, pinned_scale_mib, gpu_scale_count, cpu_scale_count = _count_state_and_scales(
        inner, inner_params
    )

    # Optional checkpoint boundary timing (synchronize_for_checkpoint, dist_opt.state_dict,
    # load_state_dict_without_device_cast).
    _barrier(world_size)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    offloader.synchronize_for_checkpoint()
    torch.cuda.synchronize(device)
    sync_ckpt_ms = _max_across_ranks((time.perf_counter() - t0) * 1000.0, world_size, device)

    dist_state_dict_ms: float | None = None
    load_state_dict_ms: float | None = None
    if measure_ckpt:
        if dist_opt is not None:
            _barrier(world_size)
            t0 = time.perf_counter()
            sd = dist_opt.state_dict()
            dist_state_dict_ms = _max_across_ranks(
                (time.perf_counter() - t0) * 1000.0, world_size, device
            )
            del sd
        if workload in ("many_tensors", "dist_opt"):
            _barrier(world_size)
            inner_sd = inner.state_dict()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            offloader.load_state_dict_without_device_cast(inner_sd)
            torch.cuda.synchronize(device)
            load_state_dict_ms = _max_across_ranks(
                (time.perf_counter() - t0) * 1000.0, world_size, device
            )
            del inner_sd

    step_med = statistics.median(step_times_ms)
    full_med = statistics.median(full_times_ms)
    # Bidirectional transfer volume per GPU: H2D + D2H = 2 * offload_state_bytes.
    eff_bw_per_gpu = (2.0 * offload_state_bytes / 1e9) / (full_med / 1000.0)

    res = BenchResult(
        workload=workload,
        mode=mode,
        exp_avg_dtype=m_str,
        exp_avg_sq_dtype=v_str,
        store_param_remainders=store_rem,
        world_size=world_size,
        num_tensors=len(inner_params),
        total_params_per_gpu=total_params,
        num_chunks=len(offloader.chunks),
        chunk_size_mb=chunk_size_mb,
        offload_state_bytes_per_gpu=offload_state_bytes,
        step_median_ms=round(step_med, 3),
        step_mean_ms=round(statistics.mean(step_times_ms), 3),
        step_min_ms=round(min(step_times_ms), 3),
        step_p95_ms=round(_percentile(step_times_ms, 95), 3),
        full_cycle_median_ms=round(full_med, 3),
        full_cycle_mean_ms=round(statistics.mean(full_times_ms), 3),
        full_cycle_min_ms=round(min(full_times_ms), 3),
        full_cycle_p95_ms=round(_percentile(full_times_ms, 95), 3),
        eff_bidir_bw_gbs_per_gpu=round(eff_bw_per_gpu, 2),
        eff_bidir_bw_gbs_node=round(eff_bw_per_gpu * world_size, 2),
        static_hbm_mib=round(static_hbm_mib, 1),
        peak_hbm_alloc_mib=round(peak_alloc_mib, 1),
        peak_hbm_reserved_mib=round(peak_reserved_mib, 1),
        staging_delta_mib=round(peak_alloc_mib - static_hbm_mib, 1),
        pinned_state_mib=round(pinned_state_mib, 1),
        pinned_scale_mib=round(pinned_scale_mib, 3),
        gpu_scale_count=gpu_scale_count,
        cpu_scale_count=cpu_scale_count,
        prefetch_cpu_ms=round(prefetch_cpu_ms, 3),
        step_subset_cpu_ms=round(step_subset_cpu_ms, 3),
        d2h_cpu_ms=round(d2h_cpu_ms, 3),
        compute_gpu_ms=round(compute_gpu_ms, 3),
        sync_ckpt_ms=round(sync_ckpt_ms, 3),
        dist_state_dict_ms=None if dist_state_dict_ms is None else round(dist_state_dict_ms, 3),
        load_state_dict_ms=None if load_state_dict_ms is None else round(load_state_dict_ms, 3),
    )

    del offloader, inner, inner_params, dist_opt, model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _print_table(results: list[BenchResult]) -> None:
    hdr = (
        f"{'mode':11s} {'chunks':>6s} {'state/GPU':>10s} | "
        f"{'step_med':>9s} {'full_med':>9s} {'full_p95':>9s} | "
        f"{'BW/GPU':>7s} {'BW_node':>8s} | "
        f"{'stg_HBM':>8s} {'gpu_sc':>6s} {'cpu_sc':>6s} | "
        f"{'pref_cpu':>8s} {'step_cpu':>8s} {'d2h_cpu':>8s} {'kern_gpu':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r.mode:11s} {r.num_chunks:6d} {r.offload_state_bytes_per_gpu/GIB:8.2f}Gi | "
            f"{r.step_median_ms:7.2f}ms {r.full_cycle_median_ms:7.2f}ms {r.full_cycle_p95_ms:7.2f}ms | "
            f"{r.eff_bidir_bw_gbs_per_gpu:6.1f}G {r.eff_bidir_bw_gbs_node:7.1f}G | "
            f"{r.staging_delta_mib:6.0f}Mi {r.gpu_scale_count:6d} {r.cpu_scale_count:6d} | "
            f"{r.prefetch_cpu_ms:6.2f}ms {r.step_subset_cpu_ms:6.2f}ms {r.d2h_cpu_ms:6.2f}ms {r.compute_gpu_ms:6.2f}ms"
        )
    if any(r.dist_state_dict_ms is not None or r.load_state_dict_ms is not None for r in results):
        print("\nCheckpoint & state_dict boundary timings:")
        for r in results:
            print(
                f"  {r.mode:11s}: sync_for_ckpt={r.sync_ckpt_ms:.2f}ms"
                + (
                    f", dist_state_dict={r.dist_state_dict_ms:.2f}ms"
                    if r.dist_state_dict_ms is not None
                    else ""
                )
                + (
                    f", load_state_dict_no_cast={r.load_state_dict_ms:.2f}ms"
                    if r.load_state_dict_ms is not None
                    else ""
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload", choices=("large_shards", "many_tensors", "dist_opt"), default="large_shards"
    )
    parser.add_argument(
        "--modes",
        default=",".join(name for name, *_ in ALL_MODES),
        help="Comma-separated list of modes to benchmark.",
    )
    parser.add_argument("--chunk-size-mb", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--num-tensors", type=int, default=None)
    parser.add_argument("--elems-per-tensor", type=int, default=None)
    parser.add_argument("--dist-opt-layers", type=int, default=64)
    parser.add_argument("--dist-opt-hidden", type=int, default=4096)
    parser.add_argument("--measure-ckpt", action="store_true")
    parser.add_argument(
        "--no-bind-numa",
        action="store_true",
        help="Disable automatic GPU-local NUMA CPU/memory pinning.",
    )
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--label", type=str, default="")
    args = parser.parse_args()

    rank, world_size, local_rank, numa_node = _init_dist(bind_numa=not args.no_bind_numa)
    device = torch.device(f"cuda:{local_rank}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODE_BY_NAME:
            raise ValueError(f"Unknown mode {m!r}; expected one of {sorted(MODE_BY_NAME)}")

    if rank == 0:
        props = torch.cuda.get_device_properties(device)
        print(
            f"=== label={args.label or 'run'} workload={args.workload} "
            f"world_size={world_size} gpu={props.name} rank0_numa={numa_node} "
            f"chunk_mb={args.chunk_size_mb} warmup={args.warmup} iters={args.iters} ==="
        )

    results: list[BenchResult] = []
    for mode in modes:
        res = _run_one_mode(
            workload=args.workload,
            mode=mode,
            rank=rank,
            world_size=world_size,
            device=device,
            chunk_size_mb=args.chunk_size_mb,
            warmup=args.warmup,
            iters=args.iters,
            num_tensors_override=args.num_tensors,
            elems_per_tensor_override=args.elems_per_tensor,
            dist_opt_layers=args.dist_opt_layers,
            dist_opt_hidden=args.dist_opt_hidden,
            measure_ckpt=args.measure_ckpt,
        )
        results.append(res)

    if rank == 0:
        _print_table(results)
        if args.output_json:
            payload = {
                "label": args.label,
                "workload": args.workload,
                "world_size": world_size,
                "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "results": [asdict(r) for r in results],
            }
            with open(args.output_json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
