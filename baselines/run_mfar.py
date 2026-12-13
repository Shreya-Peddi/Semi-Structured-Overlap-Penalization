"""Hardware-adaptive mFAR training and test evaluation.

Automatically selects the best available accelerator on the host system
(Apple MPS, NVIDIA CUDA GPU, or CPU), patches upstream mFAR's hardcoded
`accelerator="gpu"` / `DDPStrategy` calls so they respect the active runtime
device, runs training with the notebook's hyperparameters, records `best.txt`,
and evaluates on the test split to generate `additional_0.qres`.

Usage:
    python run_mfar.py
    python run_mfar.py --dataset prime --max-epochs 1   # quick smoke test
    python run_mfar.py --dataset prime --eval-only      # evaluate existing checkpoint
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

from mfar_config import (
    MFAR_REPO_DIR,
    TREC_EVAL_BIN_DIR,
    HardwareConfig,
    detect_hardware,
    get_mfar_paths,
)
from prepare_mfar import ensure_mfar_repo, ensure_poetry_available, ensure_trec_eval


PATCH_MARKER = "# [LOCAL_HARDWARE_ADAPTIVE_PATCH]"


def patch_mfar_for_dynamic_device() -> None:
    """Patch mfar commands and modeling files for single-device/local execution.

    Wraps `Trainer.__init__` before `if __name__ == "__main__":` so `accelerator`,
    `devices`, `strategy`, and `precision` are set dynamically without editing
    multiline `Trainer(...)` argument blocks, guards `DistributedSampler`,
    `torch.distributed.get_rank()`, `torch.distributed.get_world_size()`,
    and `torch.distributed.barrier()` when `torch.distributed` is not
    initialized, provides single-process fallbacks in `gather_all_embeddings`
    when `use_multi_gpu` is False, and routes hardcoded `.cuda()` calls onto
    the active device (`MFAR_ACCELERATOR` / MPS / CPU).
    """
    target_files = [
        MFAR_REPO_DIR / "mfar" / "commands" / "train.py",
        MFAR_REPO_DIR / "mfar" / "commands" / "mask_fields.py",
        MFAR_REPO_DIR / "mfar" / "modeling" / "contrastive.py",
        MFAR_REPO_DIR / "mfar" / "modeling" / "losses.py",
    ]

    helper_snippet = f"""{PATCH_MARKER}
import os as _mfar_os
import torch as _mfar_torch

def _mfar_is_dist_ready():
    return (
        hasattr(_mfar_torch, "distributed")
        and _mfar_torch.distributed.is_available()
        and _mfar_torch.distributed.is_initialized()
    )

def _mfar_get_rank():
    return _mfar_torch.distributed.get_rank() if _mfar_is_dist_ready() else 0

def _mfar_get_world_size():
    return _mfar_torch.distributed.get_world_size() if _mfar_is_dist_ready() else 1

def _mfar_barrier(*args, **kwargs):
    if _mfar_is_dist_ready():
        return _mfar_torch.distributed.barrier(*args, **kwargs)

def _resolve_mfar_device():
    accel = _mfar_os.environ.get("MFAR_ACCELERATOR", "").strip().lower()
    if not accel:
        if hasattr(_mfar_torch.backends, "mps") and _mfar_torch.backends.mps.is_available():
            accel = "mps"
        elif _mfar_torch.cuda.is_available():
            accel = "cuda"
        else:
            accel = "cpu"
    if accel in ("gpu", "cuda") and _mfar_torch.cuda.is_available():
        return _mfar_torch.device("cuda")
    if accel == "mps" and hasattr(_mfar_torch.backends, "mps") and _mfar_torch.backends.mps.is_available():
        return _mfar_torch.device("mps")
    return _mfar_torch.device("cpu")

def _resolve_lightning_trainer_kwargs():
    dev = _resolve_mfar_device()
    accel = "gpu" if dev.type == "cuda" else dev.type
    devices = int(_mfar_os.environ.get("MFAR_DEVICES", "1"))
    strategy = _mfar_os.environ.get("MFAR_STRATEGY", "auto").strip() or "auto"
    precision = _mfar_os.environ.get("MFAR_PRECISION", "32-true").strip() or "32-true"
    return {{
        "accelerator": accel,
        "devices": devices,
        "strategy": strategy,
        "precision": precision,
    }}

def _apply_dynamic_trainer_init(trainer_cls):
    if getattr(trainer_cls, "_mfar_dynamic_wrapped", False):
        return
    orig_init = trainer_cls.__init__
    def _wrapped_init(self, *args, **kwargs):
        hw_kwargs = _resolve_lightning_trainer_kwargs()
        kwargs["accelerator"] = hw_kwargs["accelerator"]
        kwargs["devices"] = hw_kwargs["devices"]
        kwargs["strategy"] = hw_kwargs["strategy"]
        kwargs["precision"] = hw_kwargs["precision"]
        return orig_init(self, *args, **kwargs)
    _wrapped_init._mfar_dynamic_wrapped = True
    trainer_cls.__init__ = _wrapped_init
"""

    for path in target_files:
        if not path.exists():
            raise FileNotFoundError(f"Expected mFAR file not found: {path}")

        backup = path.with_suffix(path.suffix + ".orig")
        if not backup.exists():
            shutil.copy2(path, backup)

        # Always start from clean original source so re-runs never double-patch or keep bad edits
        clean_source = backup.read_text(encoding="utf-8")

        lines = clean_source.splitlines(keepends=True)
        insert_idx = 0
        for i, line in enumerate(lines):
            if line.startswith("import ") or line.startswith("from "):
                insert_idx = i + 1
        lines.insert(insert_idx, "\n" + helper_snippet + "\n")
        patched = "".join(lines)

        # Guard DistributedSampler, get_rank(), get_world_size(), and barrier() when uninitialized
        patched = re.sub(
            r"DistributedSampler\(([^)]+)\)",
            r"(DistributedSampler(\1) if _mfar_is_dist_ready() else None)",
            patched,
        )
        patched = re.sub(
            r"torch\.distributed\.get_rank\(\)",
            "_mfar_get_rank()",
            patched,
        )
        patched = re.sub(
            r"torch\.distributed\.get_world_size\(\)",
            "_mfar_get_world_size()",
            patched,
        )
        patched = re.sub(
            r"torch\.distributed\.barrier\(",
            "_mfar_barrier(",
            patched,
        )

        # Replace hardcoded .cuda(...) and torch.cuda.* calls with active device across all targets
        patched = re.sub(
            r"\.cuda\([^)]*\)",
            ".to(_resolve_mfar_device())",
            patched,
        )
        patched = re.sub(
            r"torch\.cuda\.device_count\(\)",
            "(1 if _resolve_mfar_device().type != 'cpu' else 0)",
            patched,
        )

        # Ensure single-process fallback variables exist in gather_all_embeddings when use_multi_gpu is False
        if path.name == "losses.py":
            patched = patched.replace(
                "            flattened_query_ids = list(chain(*all_query_ids))\n",
                (
                    "            flattened_query_ids = list(chain(*all_query_ids))\n"
                    "        else:\n"
                    "            def _unflatten(val):\n"
                    "                obj = pickle.loads(val) if isinstance(val, (bytes, bytearray)) else val\n"
                    "                return list(obj) if isinstance(obj, (list, tuple)) else [obj]\n"
                    "            flattened_queries = _unflatten(queries)\n"
                    "            flattened_pos_docs = _unflatten(pos_docs)\n"
                    "            flattened_neg_docs = _unflatten(neg_docs)\n"
                    "            flattened_query_ids = _unflatten(query_ids)\n"
                ),
                1,
            )

        hook = (
            "\nif 'Trainer' in globals():\n"
            "    _apply_dynamic_trainer_init(Trainer)\n"
            "elif 'pl' in globals() and hasattr(pl, 'Trainer'):\n"
            "    _apply_dynamic_trainer_init(pl.Trainer)\n"
        )
        main_guard = 'if __name__ == "__main__":'
        if main_guard in patched:
            patched = patched.replace(main_guard, hook + "\n" + main_guard, 1)
        else:
            patched = patched + hook

        path.write_text(patched, encoding="utf-8")
        print(f"Patched {path.relative_to(MFAR_REPO_DIR)} (backup saved at {backup.name})")


def select_best_checkpoint(model_dir: Path) -> str:
    """Ensure `best.txt` points to the checkpoint with lowest `valid_loss`."""
    best_txt = model_dir / "best.txt"
    if best_txt.exists():
        chosen = best_txt.read_text(encoding="utf-8").strip()
        if chosen and (model_dir / Path(chosen).name).exists():
            # Normalize to filename so both relative and full paths work
            filename = Path(chosen).name
            best_txt.write_text(filename, encoding="utf-8")
            return filename

    ckpts = sorted(model_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found in {model_dir}.")

    scored = []
    for ckpt in ckpts:
        match = re.search(r"valid_loss=([0-9]+(?:\.[0-9]+)?)", ckpt.name)
        if match:
            scored.append((float(match.group(1)), ckpt.name))

    if scored:
        _loss, best_name = min(scored, key=lambda x: x[0])
    else:
        best_name = ckpts[-1].name

    best_txt.write_text(best_name, encoding="utf-8")
    return best_name


def build_subprocess_env(hw: HardwareConfig, results_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["MLFLOW_LOCAL_PATH"] = str(results_dir)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    # Allow PyTorch MPS to fall back to CPU for any individual op not yet implemented on Metal
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env["MFAR_ACCELERATOR"] = hw.accelerator
    env["MFAR_DEVICES"] = str(hw.devices)
    env["MFAR_STRATEGY"] = hw.strategy
    env["MFAR_PRECISION"] = hw.precision
    # Ensure locally compiled trec_eval is on PATH
    existing_path = env.get("PATH", "")
    env["PATH"] = f"{TREC_EVAL_BIN_DIR}:{existing_path}"
    return env


def run_mfar_for_dataset(
    dataset: str,
    hw: HardwareConfig,
    max_epochs: int = 10,
    patience: int = 3,
    eval_only: bool = False,
) -> Path:
    paths = get_mfar_paths(dataset)
    poetry = ensure_poetry_available()

    if not paths.corpus_file.exists():
        raise FileNotFoundError(
            f"Missing mFAR corpus at {paths.corpus_file}. "
            f"Run `python prepare_mfar.py --dataset {dataset}` first."
        )

    env = build_subprocess_env(hw, paths.results_dir)

    if not eval_only:
        print(
            f"Training mFAR ({dataset.upper()}) | backend={hw.backend} "
            f"accelerator={hw.accelerator} strategy={hw.strategy}"
        )
        train_cmd = [
            poetry, "run", "python", "-m", "mfar.commands.train",
            "--corpus", str(paths.corpus_dir),
            "--queries", str(paths.query_dir),
            "--lexical-index", str(paths.index_dir),
            "--temp-dir", str(paths.temp_dir),
            "--out", str(paths.model_dir),
            "--encoder_lr", "1e-5",
            "--weights_lr", "1e-1",
            "--train-batch-size", "1",
            "--dev-batch-size", "1",
            "--field_names", "all_dense",
            "--trec_val_freq", "0",
            "--dataset_name", dataset,
            "--logger", "mlflow_local",
            "--num_gpus", str(hw.num_gpus_flag),
            "--freeze_encoder", "True",
            "--max_epochs", str(max_epochs),
            "--patience", str(patience),
        ]
        subprocess.run(train_cmd, cwd=str(MFAR_REPO_DIR), env=env, check=True)

    best_ckpt = select_best_checkpoint(paths.model_dir)
    print(f"Selected best checkpoint for {dataset.upper()}: {best_ckpt}")

    print(f"Evaluating mFAR ({dataset.upper()}) on test partition...")
    eval_cmd = [
        poetry, "run", "python", "-m", "mfar.commands.mask_fields",
        "--corpus", str(paths.corpus_dir),
        "--queries", str(paths.query_dir),
        "--lexical-index", str(paths.index_dir),
        "--temp-dir", str(paths.temp_dir),
        "--out", str(paths.results_dir),
        "--field_names", "all_dense",
        "--dataset_name", dataset,
        "--logger", "mlflow_local",
        "--num_gpus", str(hw.num_gpus_flag),
        "--checkpoint_dir", str(paths.model_dir),
        "--additional_partition", "test",
        "--debug", "True",
    ]
    subprocess.run(eval_cmd, cwd=str(MFAR_REPO_DIR), env=env, check=True)

    if not paths.qres_file.exists():
        raise RuntimeError(
            f"Evaluation finished but expected output was not found: {paths.qres_file}"
        )
    print(f"Generated mFAR test predictions: {paths.qres_file}")
    return paths.qres_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate mFAR locally using automatic GPU/MPS/CPU detection."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=("prime", "mag"),
        default=("prime", "mag"),
        help="One or more datasets to run (default: prime mag).",
    )
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the best existing checkpoint in data/models/mfar_<dataset>/.",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Force CPU execution even if MPS or CUDA is available.",
    )
    args = parser.parse_args()

    hw = detect_hardware(force_cpu=args.force_cpu)
    print(
        f"Detected hardware -> backend={hw.backend}, accelerator={hw.accelerator}, "
        f"devices={hw.devices}, strategy={hw.strategy}"
    )

    ensure_mfar_repo(install_deps=True)
    ensure_trec_eval()
    patch_mfar_for_dynamic_device()

    datasets = tuple(dataset for dataset in ("prime", "mag") if dataset in args.dataset)
    for ds in datasets:
        print(f"\n{'=' * 18} RUNNING mFAR: {ds.upper()} {'=' * 18}")
        run_mfar_for_dataset(
            dataset=ds,
            hw=hw,
            max_epochs=args.max_epochs,
            patience=args.patience,
            eval_only=args.eval_only,
        )


if __name__ == "__main__":
    main()