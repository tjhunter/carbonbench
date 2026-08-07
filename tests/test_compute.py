"""Tests for compute-backend selection."""

import unittest
from unittest.mock import patch

from carbonbench_common.compute import ComputeTarget, resolve_compute_target


class ComputeTargetTests(unittest.TestCase):
    """Verify backend priority, fallback, and Lightning settings."""

    def test_mps_is_preferred_and_single_device(self) -> None:
        """A working MPS backend takes priority and never uses DDP."""
        with (
            patch(
                "carbonbench_common.compute.torch.backends.mps.is_available",
                return_value=True,
            ),
            patch("carbonbench_common.compute._device_works", return_value=True),
        ):
            target = resolve_compute_target(cuda_devices=4)

        assert target == ComputeTarget(backend="mps", devices=1)
        assert target.inference_device == "mps"
        assert target.lightning_kwargs() == {
            "accelerator": "mps",
            "devices": 1,
            "strategy": "auto",
        }

    def test_cuda_uses_available_devices(self) -> None:
        """CUDA preserves multi-device training and caps unavailable devices."""
        with (
            patch(
                "carbonbench_common.compute.torch.backends.mps.is_available",
                return_value=False,
            ),
            patch(
                "carbonbench_common.compute.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "carbonbench_common.compute.torch.cuda.device_count",
                return_value=2,
            ),
            patch("carbonbench_common.compute._device_works", return_value=True),
        ):
            target = resolve_compute_target(cuda_devices=4)

        assert target == ComputeTarget(
            backend="cuda",
            devices=2,
            strategy="ddp_find_unused_parameters_false",
        )
        assert target.inference_device == "cuda:0"

    def test_failed_accelerators_fall_back_to_cpu(self) -> None:
        """Failed MPS and CUDA probes produce a safe CPU target."""
        with (
            patch(
                "carbonbench_common.compute.torch.backends.mps.is_available",
                return_value=True,
            ),
            patch(
                "carbonbench_common.compute.torch.cuda.is_available",
                return_value=True,
            ),
            patch("carbonbench_common.compute._device_works", return_value=False),
        ):
            target = resolve_compute_target()

        assert target == ComputeTarget(backend="cpu", devices=1)
        assert target.inference_device == "cpu"

    def test_mps_can_be_disabled_for_an_incompatible_workload(self) -> None:
        """Workload compatibility can force the MPS-to-CUDA fallback."""
        with (
            patch(
                "carbonbench_common.compute.torch.backends.mps.is_available",
                return_value=True,
            ),
            patch(
                "carbonbench_common.compute.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "carbonbench_common.compute.torch.cuda.device_count",
                return_value=1,
            ),
            patch("carbonbench_common.compute._device_works", return_value=True),
        ):
            target = resolve_compute_target(allow_mps=False)

        assert target == ComputeTarget(backend="cuda", devices=1)

    def test_invalid_cuda_device_count_is_rejected(self) -> None:
        """At least one requested CUDA device is required."""
        error_message = None
        try:
            resolve_compute_target(cuda_devices=0)
        except ValueError as error:
            error_message = str(error)

        assert error_message is not None
        assert "at least one" in error_message


if __name__ == "__main__":
    unittest.main()
