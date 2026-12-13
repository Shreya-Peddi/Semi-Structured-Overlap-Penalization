# Baselines (Local Execution Guide)

This runs the full STaRK-Prime and STaRK-MAG retrieval benchmark pipeline locally and automatically uses whichever accelerator is available on your machine (**Apple Silicon MPS**, **NVIDIA CUDA GPU**, or **CPU**).

## Project Structure

```text
.
|-- config.py            # Shared project paths & automatic device detection (MPS -> CUDA -> CPU)
|-- retrieval.py         # BM25, BM25F (PyTerrier), Contriever (flat & multi-field), RRF, and metrics
|-- run_experiments.py   # Runs all baselines, loads mFAR predictions, computes RRF & CSV tables
|-- mfar_config.py       # mFAR paths & hardware-agnostic Lightning accelerator detection
|-- prepare_mfar.py      # Clones mFAR, builds trec_eval, converts Prime/MAG corpora, queries, & BM25S indexes
|-- run_mfar.py          # Patches mFAR for dynamic GPU/MPS/CPU, trains models, and generates additional_0.qres
|-- data/                # Auto-created local storage
    |-- datasets/        # STaRK raw data + mfar_prime/ and mfar_mag/ TREC corpora & queries
    |-- indexes/         # Terrier BM25F and mFAR BM25S indexes
    |-- embeddings/      # Cached Contriever document & field embeddings
    |-- models/          # Trained mFAR checkpoints (mfar_prime/ and mfar_mag/)
    |-- runs/            # Saved per-system and RRF ranking runs (.pkl)
    |-- results/         # mFAR additional_0.qres outputs and final comparison CSVs
    |-- cache/           # Temporary mFAR working files
```

---

## Prerequisites

1. **Python 3.11** - mFAR requires Python `>=3.10,<3.12`. `prepare_mfar.py` automatically selects Python 3.11 for mFAR's Poetry environment when available.
2. **Java (JDK 11 or 17+)** - required by `python-terrier` for BM25F indexing:
   - macOS (Homebrew): `brew install openjdk@17` (and configure `JAVA_HOME` / JVM symlink if needed for `jnius`)
   - Linux (Ubuntu/Debian): `sudo apt-get install default-jdk`
3. **C/C++ Build Tools & Git** - required to compile `trec_eval` locally (`xcode-select --install` on macOS, `build-essential` on Linux).

---

## 1. Environment Setup

Create and activate your main virtual environment:

```bash
# macOS/Linux with Python 3.11
# For Windows or Linux use the corresponding Python 3.11 and virtual-environment commands.
python3.11 -m venv --clear .venv
source .venv/bin/activate
pip install --upgrade pip


# Install PyTorch (automatically supports Apple MPS on macOS or CUDA/CPU on Linux/Windows)
pip install torch transformers accelerate scikit-learn rank-bm25 stark-qa==1.1.0 PyTDC langchain-text-splitters python-terrier "pandas<3" "numpy<2" "setuptools<81" tqdm

# Install Poetry 1.8.4 for the isolated mFAR environment
pip install poetry==1.8.4
```

---

## 2. Step-by-Step Execution

Run all commands from the baselines folder with `.venv` activated.

### Step 1: Generate Local mFAR Artifacts (Corpora, Queries, Qrels, BM25S Indexes)

This generates the exact 2,000-document TREC corpora, train/val/test query & qrel splits, and BM25S lexical indexes locally for both datasets:

By default, commands in all three execution steps run both the STaRK-Prime and STaRK-MAG datasets. To run only one, add `--dataset prime` or `--dataset mag` to the command..

```bash
python prepare_mfar.py
```

### Step 2: Train and Evaluate mFAR Locally

`run_mfar.py` automatically detects your GPU (`mps` on Apple Silicon, `gpu` on NVIDIA CUDA, or `cpu`), patches mFAR's hardcoded `DDPStrategy`/`gpu` settings, trains the model (`max_epochs=10`, `patience=3`, `freeze_encoder=True`), selects the lowest-`valid_loss` checkpoint into `best.txt`, and outputs `data/results/mfar_<dataset>/additional_0.qres`:

```bash
# Optional quick smoke test (1 epoch) to verify GPU/MPS execution before full training:
python run_mfar.py --dataset prime --max-epochs 1

# Full training + test evaluation for both STaRK-Prime and STaRK-MAG:
python run_mfar.py
```

*(If you already have trained checkpoints in `data/models/mfar_<dataset>/` and only want to regenerate `additional_0.qres`, run `python run_mfar.py --eval-only`.)*

### Step 3: Run All Baselines, RRF Combinations, and Evaluation Tables

Once `data/results/mfar_prime/additional_0.qres` and `data/results/mfar_mag/additional_0.qres` exist, run the full comparison (**BM25**, **BM25F**, **Contriever Flat**, **Contriever Multi-Field**, **mFAR**, and **RRF combinations**):

```bash
python run_experiments.py
```

*(If you want to run only BM25, BM25F, and Contriever before training mFAR, pass `--without-mfar`.)*

---

## 3. Outputs

After running the pipeline, final metrics (`Precision@10`, `Recall@10`, `MRR`, `nDCG@10`) are saved to:
- `data/results/prime_full_retrieval_comparison.csv`
- `data/results/mag_full_retrieval_comparison.csv`
- `data/results/prime_mag_combined_comparison.csv`