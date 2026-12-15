"""Whether this host can actually run CUDA kernels, for test skip gates.

``torch.cuda.is_available()`` is True whenever a driver and a device are
visible, even when the installed Torch build ships no kernels for that
GPU's architecture. Every kernel then fails with "no kernel image is
available for execution on the device", so a GPU test gated on
``is_available()`` fails instead of skipping. This probe launches one tiny
kernel once per test process and gates on the result.

Importable from test modules because pytest puts this directory (the one
holding the root ``conftest.py``) on ``sys.path``.
"""

from __future__ import annotations

import torch


def _cuda_runs_kernels() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        (torch.ones(1, device="cuda") + 1).cpu()
    except RuntimeError:  # torch.AcceleratorError subclasses RuntimeError
        return False
    return True


CUDA_RUNS_KERNELS: bool = _cuda_runs_kernels()
