"""Shared configuration for the baseline experiments, excluding mFAR training.

Run commands from the baselines directory.
The default device is MPS on Apple Silicon when available, otherwise CUDA,
otherwise CPU.
"""
from pathlib import Path
import torch

# This directory is the baselines folder
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_DIR = DATA_DIR / "datasets"
INDEX_DIR = DATA_DIR / "indexes"
EMBEDDING_DIR = DATA_DIR / "embeddings"
RUN_DIR = DATA_DIR / "runs"
RESULTS_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"

MAX_DOCS = 2000
TOP_K = 100
EVAL_K = 10
RRF_K = 60

CONTRIEVER_MODEL_NAME = "facebook/contriever"
CONTRIEVER_MAX_LENGTH = 512
CONTRIEVER_BATCH_SIZE = 8

PRIME_FIELDS_FILE = DATASET_DIR / "prime_field_schema.pkl"
MAG_FIELDS = [
    "abstract",
    "author___affiliated_with___institution",
    "paper___cites___paper",
    "paper___has_topic___field_of_study",
    "title",
]

def get_device() -> torch.device:
    """Prefer Apple MPS, then NVIDIA CUDA, then CPU."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def create_project_directories() -> None:
    for path in (
        DATASET_DIR, INDEX_DIR, EMBEDDING_DIR, RUN_DIR,
        RESULTS_DIR, MODEL_DIR, CACHE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    for dataset in ("prime", "mag", "mfar_prime", "mfar_mag"):
        (DATASET_DIR / dataset).mkdir(parents=True, exist_ok=True)
