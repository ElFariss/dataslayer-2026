"""Shared low-contention runtime configuration for 4-vCPU / 16GiB RAM / 1GiB shm containers."""

from __future__ import annotations

import os


def configure_threads(num_threads: int = 1) -> None:
    """Set OpenMP/MKL/PyTorch threads and file_system shm sharing before heavy work."""
    val = str(num_threads)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, val)
    import torch

    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass


def worker_init_fn(_worker_id: int) -> None:
    """Keep DataLoader worker processes strictly single-threaded."""
    import torch

    torch.set_num_threads(1)
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass
