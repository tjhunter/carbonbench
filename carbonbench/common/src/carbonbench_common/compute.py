"""Compute-backend selection for CarbonBench training and inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import torch

Backend = Literal["mps", "cuda", "cpu"]

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ComputeTarget:
    """A consistent backend configuration for Lightning and inference."""

    backend: Backend
    devices: int
    strategy: str = "auto"

    @property
    def inference_device(self) -> str:
        """Return the device used by post-training inference."""
        return "cuda:0" if self.backend == "cuda" else self.backend

    @property
    def world_size(self) -> int:
        """Return the number of training processes for this target."""
        return self.devices

    def lightning_kwargs(self) -> dict[str, str | int]:
        """Return explicit PyTorch Lightning accelerator settings."""
        return {
            "accelerator": self.backend,
            "devices": self.devices,
            "strategy": self.strategy,
        }


def resolve_compute_target(
    *,
    cuda_devices: int = 1,
    allow_mps: bool = True,
) -> ComputeTarget:
    """Select a working MPS, CUDA, or CPU target in that order.

    MPS and CPU are single-device targets. CUDA uses up to ``cuda_devices`` and
    preserves the existing DDP strategy for multi-GPU training. A small forward
    and backward operation verifies each accelerator before it is selected.
    """
    if cuda_devices < 1:
        raise ValueError("cuda_devices must be at least one")

    if allow_mps and torch.backends.mps.is_available():
        if _device_works("mps"):
            target = ComputeTarget(backend="mps", devices=1)
            _log_selection(target)
            return target
        _LOGGER.warning("MPS is available but failed its compute probe; trying CUDA")
    elif not allow_mps and torch.backends.mps.is_available():
        _LOGGER.info("MPS is disabled for this workload; trying CUDA")

    if torch.cuda.is_available():
        if _device_works("cuda:0"):
            available_devices = torch.cuda.device_count()
            selected_devices = min(cuda_devices, available_devices)
            if selected_devices < cuda_devices:
                _LOGGER.warning(
                    "Requested %s CUDA devices but only %s are available",
                    cuda_devices,
                    available_devices,
                )
            strategy = "auto" if selected_devices == 1 else "ddp_find_unused_parameters_false"
            target = ComputeTarget(
                backend="cuda",
                devices=selected_devices,
                strategy=strategy,
            )
            _log_selection(target)
            return target
        _LOGGER.warning("CUDA is available but failed its compute probe; using CPU")

    target = ComputeTarget(backend="cpu", devices=1)
    _log_selection(target)
    return target


def _device_works(device_name: str) -> bool:
    try:
        value = torch.ones((2, 2), device=device_name, requires_grad=True)
        (value @ value).sum().backward()
        if device_name == "mps":
            torch.mps.synchronize()
        elif device_name.startswith("cuda"):
            torch.cuda.synchronize()
    except (NotImplementedError, OSError, RuntimeError):
        _LOGGER.debug("Compute probe failed for %s", device_name, exc_info=True)
        return False
    return True


def _log_selection(target: ComputeTarget) -> None:
    _LOGGER.info(
        "Selected %s backend with %s device(s) for training and %s for inference",
        target.backend,
        target.devices,
        target.inference_device,
    )
