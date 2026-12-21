#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Single-node (1–8 GPU) training and checkpoint-save memory benchmark for chunked offload.

Models a reduced-scale GLM-5-like MoE layout with non-power-of-two expert matrices
(``hidden_size=6144``, ``moe_ffn_hidden_size=2048``, SwiGLU ``fc1=(4096, 6144)`` and
``fc2=(6144, 2048)`` -> ``48 MiB`` and ``24 MiB`` per 2-byte optimizer state tensor) using
real Megatron ``DistributedDataParallel``, ``DistributedOptimizer``, TE precision-aware
``FusedAdam``, ``ChunkedOptimizerStateOffloader``, and ``torch_dist`` ``dp_reshardable``
checkpoint saving.

Measures:
  1. Steady-state training step time (forward + backward + chunked optimizer step + offload)
     to confirm no performance regression.
  2. Process RSS and node-wide host RAM after step-0 optimizer offload (quantifying exact
     pinned-buffer savings vs. PyTorch ``CachingHostAllocator`` power-of-two rounding).
  3. Peak process RSS / VmHWM and node-wide host RAM during ``sharded_state_dict()`` and
     ``dist_checkpointing.save()`` (quantifying streaming save-time unscaling savings vs.
     eager full-model FP32 unscaling).
  4. Checkpoint save wall time and optional bit-exact reload verification.

Example usage:
    # 8-GPU single-node benchmark (A/B on base vs. PR):
    torchrun --nproc_per_node=8 --master_addr=127.0.0.1 \
        tools/benchmark_chunked_offload_save_memory.py \
        --num-layers 16 --experts-per-rank 8 --warmup 2 --iters 5 --verify-load
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load as dist_ckpt_load
from megatron.core.dist_checkpointing import save as dist_ckpt_save
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig

MIB = 1024**2
GIB = 1024**3

DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def _read_proc_status_kb(field: str) -> int:
    prefix = f"{field}:"
    with open("/proc/self/status", encoding="utf-8") as status_file:
        for line in status_file:
            if line.startswith(prefix):
                return int(line.split()[1])
    return 0


def _read_rss_gib() -> float:
    return _read_proc_status_kb("VmRSS") * 1024 / GIB


def _read_hwm_gib() -> float:
    return _read_proc_status_kb("VmHWM") * 1024 / GIB


def _read_node_mem_used_gib() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    total_gib = total_kb * 1024 / GIB
    used_gib = (total_kb - avail_kb) * 1024 / GIB
    return used_gib, total_gib


def _pin_rank_to_gpu_numa(local_rank: int) -> None:
    try:
        pci_bus = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={local_rank}",
                    "--query-gpu=pci.bus_id",
                    "--format=csv,noheader",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .lower()
        )
        # Normalize 00000000:bb:dd.f -> 0000:bb:dd.f if needed.
        if len(pci_bus.split(":")[0]) == 8:
            pci_bus = pci_bus[4:]
        numa_path = pathlib.Path(f"/sys/bus/pci/devices/{pci_bus}/numa_node")
        if not numa_path.exists():
            return
        numa_node = int(numa_path.read_text(encoding="utf-8").strip())
        if numa_node < 0:
            return
        cpulist_path = pathlib.Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        if cpulist_path.exists():
            cpus: set[int] = set()
            for part in cpulist_path.read_text(encoding="utf-8").strip().split(","):
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    cpus.update(range(int(lo), int(hi) + 1))
                elif part:
                    cpus.add(int(part))
            if cpus:
                os.sched_setaffinity(0, cpus)
        try:
            libnuma = ctypes.CDLL("libnuma.so.1")
            libnuma.numa_set_preferred(ctypes.c_int(numa_node))
        except OSError:
            pass
    except Exception:
        pass


class _PeakMemorySampler:
    """Background sampler tracking peak process RSS and node-wide used RAM."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_gib = 0.0
        self.peak_node_used_gib = 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = _read_rss_gib()
            node_used, _ = _read_node_mem_used_gib()
            if rss > self.peak_rss_gib:
                self.peak_rss_gib = rss
            if node_used > self.peak_node_used_gib:
                self.peak_node_used_gib = node_used
            self._stop.wait(self._interval_s)

    def __enter__(self) -> "_PeakMemorySampler":
        self.peak_rss_gib = _read_rss_gib()
        self.peak_node_used_gib, _ = _read_node_mem_used_gib()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        rss = _read_rss_gib()
        node_used, _ = _read_node_mem_used_gib()
        if rss > self.peak_rss_gib:
            self.peak_rss_gib = rss
        if node_used > self.peak_node_used_gib:
            self.peak_node_used_gib = node_used


class _ReducedMoeModel(MegatronModule):
    """Simplified MoE-shaped BF16 model matching GLM-5 routed-expert parameter shapes."""

    def __init__(
        self,
        config: TransformerConfig,
        num_layers: int,
        experts_per_rank: int,
        hidden_size: int,
        moe_ffn_hidden_size: int,
    ) -> None:
        super().__init__(config)
        self.num_layers = num_layers
        self.experts_per_rank = experts_per_rank
        # One small dense projection so the dense DistributedOptimizer in ChainedOptimizer
        # is non-empty (mirroring real MoE models with both dense and routed-expert params).
        self.dense_proj = torch.nn.Linear(
            hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
        )
        self.layers = torch.nn.ModuleList()
        for _ in range(num_layers):
            experts = torch.nn.ModuleList()
            for _ in range(experts_per_rank):
                expert = torch.nn.Module()
                expert.linear_fc1 = torch.nn.Linear(
                    hidden_size, 2 * moe_ffn_hidden_size, bias=False, dtype=torch.bfloat16
                )
                expert.linear_fc2 = torch.nn.Linear(
                    moe_ffn_hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
                )
                # Mark as expert-parallel params so each rank owns distinct routed experts
                # (mirroring EP=world_size, EDP=1 where each rank holds its full expert shards).
                expert.linear_fc1.weight.allreduce = False
                expert.linear_fc2.weight.allreduce = False
                experts.append(expert)
            self.layers.append(experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dense_proj(x)
        # Route tokens across all local experts in each layer so every expert receives
        # non-zero multi-scale gradients and non-trivial FP16 moment scales.
        for layer_idx, experts in enumerate(self.layers):
            expert_out = torch.zeros_like(h)
            for exp_idx, expert in enumerate(experts):
                gate_up = expert.linear_fc1(h)
                gate, up = gate_up.chunk(2, dim=-1)
                act = torch.nn.functional.silu(gate) * up
                scale = 1e-2 if (layer_idx + exp_idx) % 2 == 0 else 1.0
                expert_out = expert_out + (scale / self.experts_per_rank) * expert.linear_fc2(act)
            h = h + 0.05 * expert_out
        return h


@dataclass
class BenchSummary:
    mode: str
    world_size: int
    num_layers: int
    experts_per_rank: int
    hidden_size: int
    moe_ffn_hidden_size: int
    chunk_size_mb: int
    params_per_rank: int
    logical_offload_gib_per_rank: float
    rss_before_opt_gib: float
    rss_after_offload_gib: float
    rss_offload_delta_gib: float
    rss_after_sharded_sd_gib: float
    rss_sharded_sd_delta_gib: float
    rss_peak_during_save_gib: float
    rss_save_spike_gib: float
    vm_hwm_after_save_gib: float
    node_used_before_opt_gib: float
    node_used_after_offload_gib: float
    node_used_peak_during_save_gib: float
    node_save_spike_gib: float
    train_step_median_ms: float
    train_step_p95_ms: float
    opt_step_median_ms: float
    opt_step_p95_ms: float
    sharded_sd_ms: float
    save_wall_ms: float
    save_total_ms: float
    verify_load_ok: bool | None


def _all_reduce_max(val: float) -> float:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return val
    t = torch.tensor([val], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _build_model_and_optimizer(
    args: argparse.Namespace, moment_dtype: torch.dtype, seed: int
) -> tuple[DistributedDataParallel, object]:
    torch.manual_seed(seed)
    tf_config = TransformerConfig(
        num_layers=1,
        hidden_size=args.hidden_size,
        num_attention_heads=1,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    raw_model = _ReducedMoeModel(
        tf_config,
        num_layers=args.num_layers,
        experts_per_rank=args.experts_per_rank,
        hidden_size=args.hidden_size,
        moe_ffn_hidden_size=args.moe_ffn_hidden_size,
    ).cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, grad_reduce_in_fp32=True, overlap_grad_reduce=False
    )
    ddp_model = DistributedDataParallel(tf_config, ddp_config, raw_model)
    opt_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-4,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        main_params_dtype=torch.float32,
        exp_avg_dtype=moment_dtype,
        exp_avg_sq_dtype=moment_dtype,
        store_param_remainders=True,
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_chunk_size_mb=args.chunk_size_mb,
        optimizer_state_offload_fraction=1.0,
    )
    optimizer = get_megatron_optimizer(opt_config, [ddp_model])
    return ddp_model, optimizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moment-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--experts-per-rank", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=6144)
    parser.add_argument("--moe-ffn-hidden-size", type=int, default=2048)
    parser.add_argument("--batch-tokens", type=int, default=64)
    parser.add_argument("--chunk-size-mb", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--verify-load", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    _pin_rank_to_gpu_numa(local_rank)
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    else:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29507")
        dist.init_process_group(
            backend="nccl", rank=0, world_size=1, device_id=torch.device("cuda", local_rank)
        )

    # Set EP=world_size so each rank owns its full expert parameters (EDP=1), matching
    # the 4-node EP=32 / 8-node EP=64 GLM-5 training topology.
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=world_size,
    )

    moment_dtype = DTYPE_MAP[args.moment_dtype]
    ddp_model, optimizer = _build_model_and_optimizer(args, moment_dtype, seed=42 + rank)
    dist_opt = optimizer.chained_optimizers[-1]

    params_per_rank = sum(p.numel() for p in ddp_model.parameters())
    # Exact logical offloaded bytes per rank (sum over all chained DistributedOptimizers):
    # each optimizer shard owns int16 remainder (2B) + 2 moments (2 * moment_dtype.itemsize).
    owned_params_per_rank = sum(
        p.numel()
        for child_opt in optimizer.chained_optimizers
        for group in child_opt.optimizer.param_groups
        for p in group["params"]
    )
    logical_offload_bytes = owned_params_per_rank * (2 + 2 * moment_dtype.itemsize)
    logical_offload_gib = logical_offload_bytes / GIB

    torch.cuda.synchronize()
    dist.barrier()
    gc.collect()
    rss_before_opt = _all_reduce_max(_read_rss_gib())
    node_before_opt, node_total = _read_node_mem_used_gib()

    def _run_train_step(step_idx: int) -> tuple[float, float]:
        torch.manual_seed(1000 + step_idx * 31 + rank)
        x = torch.randn(args.batch_tokens, args.hidden_size, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        dist.barrier()
        t_full_start = time.perf_counter()

        optimizer.zero_grad()
        out = ddp_model(x)
        loss = (out.float() ** 2).mean()
        loss.backward()

        torch.cuda.synchronize()
        t_opt_start = time.perf_counter()
        optimizer.step()
        optimizer.offload_optimizer_state_for_forward()
        optimizer.synchronize_optimizer_state_for_checkpoint()
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        full_ms = _all_reduce_max((t_end - t_full_start) * 1000.0)
        opt_ms = _all_reduce_max((t_end - t_opt_start) * 1000.0)
        return full_ms, opt_ms

    # Warmup steps (step 0 allocates canonical pinned CPU optimizer state).
    for w in range(args.warmup):
        _run_train_step(w)

    dist.barrier()
    gc.collect()
    rss_after_offload = _all_reduce_max(_read_rss_gib())
    node_after_offload, _ = _read_node_mem_used_gib()

    # Timed steady-state training steps.
    train_step_times_ms: list[float] = []
    opt_step_times_ms: list[float] = []
    for it in range(args.iters):
        full_ms, opt_ms = _run_train_step(args.warmup + it)
        train_step_times_ms.append(full_ms)
        opt_step_times_ms.append(opt_ms)

    # Measure sharded_state_dict() + sync torch_dist dp_reshardable checkpoint save.
    owns_ckpt_dir = args.ckpt_dir is None
    if rank == 0:
        ckpt_dir_str = (
            tempfile.mkdtemp(prefix="mcore_offload_save_bench_") if owns_ckpt_dir else args.ckpt_dir
        )
        os.makedirs(ckpt_dir_str, exist_ok=True)
    else:
        ckpt_dir_str = ""
    ckpt_dir_list = [ckpt_dir_str]
    dist.broadcast_object_list(ckpt_dir_list, src=0)
    ckpt_dir = pathlib.Path(ckpt_dir_list[0])

    metadata = {"distrib_optim_sharding_type": "dp_reshardable"}
    model_sd = ddp_model.sharded_state_dict()

    dist.barrier()
    gc.collect()
    rss_pre_save = _all_reduce_max(_read_rss_gib())
    node_pre_save, _ = _read_node_mem_used_gib()

    with _PeakMemorySampler(interval_s=0.02) as sampler:
        t_sd_start = time.perf_counter()
        opt_sd = optimizer.sharded_state_dict(model_sd, is_loading=False, metadata=metadata)
        dist.barrier()
        t_sd_end = time.perf_counter()
        rss_after_sd = _all_reduce_max(_read_rss_gib())

        t_save_start = time.perf_counter()
        dist_ckpt_save(opt_sd, ckpt_dir)
        dist.barrier()
        t_save_end = time.perf_counter()

        del opt_sd
        gc.collect()

    rss_peak_save = _all_reduce_max(sampler.peak_rss_gib)
    vm_hwm_after_save = _all_reduce_max(_read_hwm_gib())
    node_peak_save = sampler.peak_node_used_gib

    sharded_sd_ms = _all_reduce_max((t_sd_end - t_sd_start) * 1000.0)
    save_wall_ms = _all_reduce_max((t_save_end - t_save_start) * 1000.0)
    save_total_ms = _all_reduce_max((t_save_end - t_sd_start) * 1000.0)

    # Also add a quick verify_load helper: align weights so int16 remainders match cleanly.
    verify_ok: bool | None = None
    if args.verify_load:
        # Sample-verify bit-exact FP32 checkpoint content on disk by loading into an FP32-moment
        # optimizer on the first 2 routed-expert parameters (fast & avoids doubling host RAM).
        sample_params = list(dist_opt.model_param_group_index_map.keys())[:2]
        expected_sample = {}
        for mp in sample_params:
            tens = dist_opt._get_main_param_and_optimizer_states(mp)
            expected_sample[dist_opt._param_name(mp)] = {
                k: v.detach().cpu().clone() for k, v in tens.items() if k != "step"
            }

        # Free source model/optimizer before building fresh FP32-moment destination.
        del ddp_model, optimizer, dist_opt, model_sd
        gc.collect()
        torch.cuda.empty_cache()

        dst_model, dst_opt = _build_model_and_optimizer(args, torch.float32, seed=42 + rank)
        dst_dist_opt = dst_opt.chained_optimizers[-1]
        load_template = dst_opt.sharded_state_dict(
            dst_model.sharded_state_dict(), is_loading=True, metadata=metadata
        )
        dst_opt.load_state_dict(dist_ckpt_load(load_template, ckpt_dir))
        verify_ok = True
        for mp in dst_dist_opt.model_param_group_index_map:
            name = dst_dist_opt._param_name(mp)
            if name not in expected_sample:
                continue
            loaded = dst_dist_opt._get_main_param_and_optimizer_states(mp)
            for k, exp in expected_sample[name].items():
                if not torch.equal(loaded[k].detach().cpu(), exp):
                    verify_ok = False
                    raise AssertionError(f"Bit-exact checkpoint reload mismatch on {name}.{k}")
        del dst_model, dst_opt, dst_dist_opt, load_template
        gc.collect()

    dist.barrier()
    if owns_ckpt_dir and rank == 0:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    train_sorted = sorted(train_step_times_ms)
    opt_sorted = sorted(opt_step_times_ms)
    p95_idx = min(len(train_sorted) - 1, int(0.95 * len(train_sorted)))

    summary = BenchSummary(
        mode=f"{args.moment_dtype}_rem",
        world_size=world_size,
        num_layers=args.num_layers,
        experts_per_rank=args.experts_per_rank,
        hidden_size=args.hidden_size,
        moe_ffn_hidden_size=args.moe_ffn_hidden_size,
        chunk_size_mb=args.chunk_size_mb,
        params_per_rank=params_per_rank,
        logical_offload_gib_per_rank=round(logical_offload_gib, 3),
        rss_before_opt_gib=round(rss_before_opt, 3),
        rss_after_offload_gib=round(rss_after_offload, 3),
        rss_offload_delta_gib=round(rss_after_offload - rss_before_opt, 3),
        rss_after_sharded_sd_gib=round(rss_after_sd, 3),
        rss_sharded_sd_delta_gib=round(rss_after_sd - rss_pre_save, 3),
        rss_peak_during_save_gib=round(rss_peak_save, 3),
        rss_save_spike_gib=round(rss_peak_save - rss_pre_save, 3),
        vm_hwm_after_save_gib=round(vm_hwm_after_save, 3),
        node_used_before_opt_gib=round(node_before_opt, 2),
        node_used_after_offload_gib=round(node_after_offload, 2),
        node_used_peak_during_save_gib=round(node_peak_save, 2),
        node_save_spike_gib=round(node_peak_save - node_pre_save, 2),
        train_step_median_ms=round(statistics.median(train_step_times_ms), 2),
        train_step_p95_ms=round(train_sorted[p95_idx], 2),
        opt_step_median_ms=round(statistics.median(opt_step_times_ms), 2),
        opt_step_p95_ms=round(opt_sorted[p95_idx], 2),
        sharded_sd_ms=round(sharded_sd_ms, 2),
        save_wall_ms=round(save_wall_ms, 2),
        save_total_ms=round(save_total_ms, 2),
        verify_load_ok=verify_ok,
    )

    if rank == 0:
        print(
            f"\n=== Chunked Offload Training & Checkpoint-Save Benchmark ({summary.mode}, "
            f"{world_size} GPUs, {args.num_layers}L x {args.experts_per_rank}E/rank, "
            f"H={args.hidden_size}, F_moe={args.moe_ffn_hidden_size}) ==="
        )
        print(
            f"Params/rank: {params_per_rank:,} ({params_per_rank / 1e9:.3f}B) | "
            f"Logical CPU opt state: {logical_offload_gib:.2f} GiB/rank "
            f"({logical_offload_gib * world_size:.2f} GiB/node) | Node RAM: {node_total:.1f} GiB"
        )
        print(
            f"Per-rank RSS (max): before_opt={summary.rss_before_opt_gib:.2f} GiB -> "
            f"after_offload={summary.rss_after_offload_gib:.2f} GiB "
            f"(+{summary.rss_offload_delta_gib:.2f} GiB, "
            f"{summary.rss_offload_delta_gib / logical_offload_gib:.3f}x logical)"
        )
        print(
            f"Per-rank Save RSS:  after_sharded_sd={summary.rss_after_sharded_sd_gib:.2f} GiB "
            f"(+{summary.rss_sharded_sd_delta_gib:.2f} GiB) | "
            f"peak_save={summary.rss_peak_during_save_gib:.2f} GiB "
            f"(spike +{summary.rss_save_spike_gib:.2f} GiB) | "
            f"VmHWM={summary.vm_hwm_after_save_gib:.2f} GiB"
        )
        print(
            f"Node RAM used:      before_opt={summary.node_used_before_opt_gib:.1f} GiB -> "
            f"after_offload={summary.node_used_after_offload_gib:.1f} GiB -> "
            f"peak_save={summary.node_used_peak_during_save_gib:.1f} GiB "
            f"(save spike +{summary.node_save_spike_gib:.1f} GiB)"
        )
        print(
            f"Timing (slowest rank): train_step med={summary.train_step_median_ms:.2f} ms "
            f"(p95={summary.train_step_p95_ms:.2f} ms) | "
            f"opt_step+offload med={summary.opt_step_median_ms:.2f} ms "
            f"(p95={summary.opt_step_p95_ms:.2f} ms)"
        )
        print(
            f"Checkpoint Save:    sharded_sd={summary.sharded_sd_ms:.2f} ms | "
            f"save={summary.save_wall_ms:.2f} ms | total={summary.save_total_ms:.2f} ms | "
            f"verify_load={summary.verify_load_ok}"
        )
        print("JSON_RESULT:", json.dumps(asdict(summary)))
        if args.json_out:
            pathlib.Path(args.json_out).write_text(
                json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8"
            )

    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
