"""Host planning/DMA with a weight event independent of CPU output readiness."""

from __future__ import annotations

import logging

import torch
import torch_npu

from .cpu_moe_calibration import calibrate_cpu_moe
from .host_transfer_policy import planner_cost_units

_LOG = logging.getLogger(__name__)


class HostTransferContext:
    """Pinned mapping and DMA completion event owned by one graph site."""

    def __init__(self, transfer):
        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.layer.log2phy, device="cpu", pin_memory=True)
        self.ready = torch_npu.npu.ExternalEvent()
        if not self.ready.npu_event:
            raise RuntimeError("Host DMA requires value-based ExternalEvent support")

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.layer.log2phy, non_blocking=True)


class HostExpertTransfer:
    def __init__(self, manager, layer, backend, *, calibration_cache=None):
        self.layer = layer
        self.manager = manager
        self.layer_idx = manager.moe_layers.index(layer)
        # Also covers draft layers attached after the manager's finalization.
        manager._prepare_expert_h2d_layer(layer, self.layer_idx)
        costs = None
        if calibration_cache is not None:
            plan = manager._prepared_expert_h2d.get(self.layer_idx)
            if plan is None or not plan.fields:
                raise RuntimeError("CPU MoE calibration requires prepared expert weight and scale sources")
            config = backend.config
            key = (config.hidden_size, config.intermediate_size, config.top_k,
                   tuple(sizes[0] for _, _, sizes, _ in plan.fields))
            costs = calibration_cache.get(key)
            if costs is None:
                costs = calibrate_cpu_moe(
                    backend, plan, manager._get_h2d_transport(), manager._expert_dma_stream, layer.log2phy.device,
                )
                calibration_cache[key] = costs
                _LOG.info(
                    "CPU MoE cost calibration for layer %s: one expert=%.3f us, "
                    "one expert/two tokens=%.3f us, additional route=%.3f us, one H2D expert=%.3f us",
                    config.layer_idx, costs.first_route_ns / 1000, costs.two_routes_ns / 1000,
                    costs.extra_route_ns / 1000, costs.copy_expert_ns / 1000,
                )
        from _vllm_ascend_lrc import NativeHostPlanner

        cpu = manager.offload_config.cpu_moe
        self.native_dma_cpu = cpu.startup_affinity.dma_cpu
        first, extra, copy, fixed = planner_cost_units(cpu, costs)
        lrc = manager.cache_policy
        if lrc is not None and not hasattr(lrc, "_native"):
            raise ValueError("Native CPU dispatch requires C++ LRC when cache policy is enabled")
        self.native_planner = NativeHostPlanner(
            manager.num_total_experts, manager.num_device_experts_for_layer(self.layer_idx),
            self.layer_idx, first, first + copy, cpu.balance_max_transfers,
            getattr(lrc, "_native", None), [0.0] * manager.num_total_experts, fixed, extra,
        )

    def context(self):
        return HostTransferContext(self)


def attach_host_transfers(manager):
    """Called after weights/hot preload are final, before warmup/capture."""
    cpu = manager.offload_config.cpu_moe
    if not cpu.enabled:
        return
    if manager.ep_size != 1 or manager.enable_multi_card:
        raise ValueError("Host hybrid DMA currently requires single-card execution")
    from .h2d_transfer import TorchCopyH2DTransport

    transport = manager._get_h2d_transport()
    if not isinstance(transport, TorchCopyH2DTransport):
        raise ValueError("Host hybrid DMA requires h2d_backend=torch")
    manager._expert_dma_stream = torch_npu.npu.SyncLaunchStream(device=torch.npu.current_device())
    calibration_cache = {}
    for layer in manager.moe_layers:
        executor = getattr(layer, "_hybrid_expert_executor", None)
        if executor is not None:
            executor.backend._host_transfer = HostExpertTransfer(
                manager, layer, executor.backend,
                calibration_cache=calibration_cache,
            )
            if manager.offload_config.expert_prefetch_enabled:
                from .native_prefetch import NativeRouteState
                executor.backend._host_transfer.native_prefetch = NativeRouteState(executor.backend._host_transfer)
