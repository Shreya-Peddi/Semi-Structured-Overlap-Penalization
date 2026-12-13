"""Shared paths and hardware-agnostic device/accelerator detection for mFAR.

Automatically detects available accelerators (Apple MPS, NVIDIA CUDA, or CPU)
without hardcoding hardware specifics. Keeps mFAR's repository and Poetry
environment isolated from the main retrieval environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import torch

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    DATASET_DIR,
    INDEX_DIR,
    RESULTS_DIR,
    MODEL_DIR,
    CACHE_DIR,
    MAX_DOCS,
    create_project_directories,
)

# Default location for the cloned microsoft/multifield-adaptive-retrieval repo.
# Relative overrides are resolved inside the baselines directory.
_mfar_repo_override = os.environ.get("MFAR_REPO_DIR")
if _mfar_repo_override:
    _mfar_repo_path = Path(_mfar_repo_override)
    if not _mfar_repo_path.is_absolute():
        _mfar_repo_path = PROJECT_ROOT / _mfar_repo_path
else:
    _mfar_repo_path = PROJECT_ROOT / "multifield-adaptive-retrieval"
MFAR_REPO_DIR = _mfar_repo_path.resolve()

MFAR_REPO_URL = "https://github.com/microsoft/multifield-adaptive-retrieval.git"
TREC_EVAL_REPO_URL = "https://github.com/usnistgov/trec_eval.git"
TREC_EVAL_SRC_DIR = PROJECT_ROOT / ".tools" / "trec_eval"
TREC_EVAL_BIN_DIR = PROJECT_ROOT / ".tools" / "bin"


@dataclass(frozen=True)
class HardwareConfig:
    """Resolved accelerator configuration for PyTorch and PyTorch Lightning."""
    backend: str          # "mps" | "cuda" | "cpu"
    accelerator: str      # Lightning Trainer accelerator: "mps" | "gpu" | "cpu"
    devices: int          # Number of devices (1 for MPS/CPU, count or 1 for CUDA)
    strategy: str         # "auto" (or "ddp" only when multi-GPU CUDA is explicitly used)
    precision: str        # "32-true" for MPS/CPU safety, "16-mixed" or "32-true" for CUDA
    num_gpus_flag: int    # Value passed to mFAR CLI --num_gpus


def detect_hardware(force_cpu: bool = False) -> HardwareConfig:
    """Detect the best available accelerator on the current machine."""
    if not force_cpu:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return HardwareConfig(
                backend="mps",
                accelerator="mps",
                devices=1,
                strategy="auto",
                precision="32-true",
                num_gpus_flag=1,
            )
        if torch.cuda.is_available():
            gpu_count = max(1, torch.cuda.device_count())
            return HardwareConfig(
                backend="cuda",
                accelerator="gpu",
                devices=1,
                strategy="auto",
                precision="32-true",
                num_gpus_flag=1,
            )
    return HardwareConfig(
        backend="cpu",
        accelerator="cpu",
        devices=1,
        strategy="auto",
        precision="32-true",
        num_gpus_flag=0,
    )


@dataclass(frozen=True)
class MfarDatasetPaths:
    dataset: str
    data_dir: Path
    corpus_dir: Path
    query_dir: Path
    index_dir: Path
    temp_dir: Path
    model_dir: Path
    results_dir: Path

    @property
    def corpus_file(self) -> Path:
        for candidate in (self.corpus_dir / "corpus", self.corpus_dir / "corpus.tsv"):
            if candidate.exists():
                return candidate
        return self.corpus_dir / "corpus"

    @property
    def qres_file(self) -> Path:
        return self.results_dir / "additional_0.qres"

    @property
    def best_txt(self) -> Path:
        return self.model_dir / "best.txt"


def get_mfar_paths(dataset: str) -> MfarDatasetPaths:
    if dataset not in ("prime", "mag"):
        raise ValueError(f"Unsupported dataset: {dataset!r}. Expected 'prime' or 'mag'.")
    create_project_directories()
    data_dir = DATASET_DIR / f"mfar_{dataset}"
    paths = MfarDatasetPaths(
        dataset=dataset,
        data_dir=data_dir,
        corpus_dir=data_dir / "corpus",
        query_dir=data_dir / "queries",
        index_dir=INDEX_DIR / f"mfar_{dataset}",
        temp_dir=CACHE_DIR / f"mfar_{dataset}",
        model_dir=MODEL_DIR / f"mfar_{dataset}",
        results_dir=RESULTS_DIR / f"mfar_{dataset}",
    )
    for folder in (
        paths.data_dir,
        paths.corpus_dir,
        paths.query_dir,
        paths.index_dir,
        paths.temp_dir,
        paths.model_dir,
        paths.results_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)
    return paths
