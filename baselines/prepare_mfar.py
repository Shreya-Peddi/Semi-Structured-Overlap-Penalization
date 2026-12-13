"""Generate local mFAR preprocessing artifacts for STaRK-Prime and STaRK-MAG.

mFAR preprocessing stages:
1. Clones (if missing) the official microsoft/multifield-adaptive-retrieval repo.
2. Converts the 2,000-document candidate corpus into mFAR's field-preserving
   TREC JSON format:
   - STaRK-Prime: calls `mfar.commands.stark.stark_to_trec` via mFAR's Poetry env.
   - STaRK-MAG: uses a memory-conscious incremental converter
     (streaming each paper directly to disk without neighbour caching)
     to avoid OOM/RAM spikes while preserving the exact 2,000 candidate IDs.
3. Generates train/val/test `.queries` and `.qrels` files filtered to the 2,000
   candidate documents.
4. Builds the BM25S lexical index for each dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from config import DATASET_DIR, MAX_DOCS
from mfar_config import (
    MFAR_REPO_DIR,
    MFAR_REPO_URL,
    TREC_EVAL_BIN_DIR,
    TREC_EVAL_REPO_URL,
    TREC_EVAL_SRC_DIR,
    get_mfar_paths,
)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_poetry_available() -> str:
    poetry = shutil.which("poetry")
    if not poetry:
        raise RuntimeError(
            "Poetry was not found on PATH. Install Poetry 1.8.4 (e.g., "
            "`pip install poetry==1.8.4` or `brew install poetry`) before running."
        )
    return poetry


def find_mfar_python_executable() -> str | None:
    """Find a Python 3.10 or 3.11 binary (>=3.10,<3.12) required by mFAR's Poetry project."""
    candidates = [
        shutil.which("python3.11"),
        shutil.which("python3.10"),
        "/opt/homebrew/opt/python@3.11/bin/python3.11",
        "/opt/homebrew/bin/python3.11",
        "/usr/local/bin/python3.11",
        "/opt/homebrew/opt/python@3.10/bin/python3.10",
        "/opt/homebrew/bin/python3.10",
        "/usr/local/bin/python3.10",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(Path(path).resolve())
    return None


def ensure_mfar_repo(install_deps: bool = True) -> None:
    """Clone the mFAR repository if needed and ensure its Poetry env is ready."""
    poetry = ensure_poetry_available()
    pyproject = MFAR_REPO_DIR / "pyproject.toml"
    if MFAR_REPO_DIR.exists() and not pyproject.is_file():
        print(f"Re-cloning incomplete mFAR directory at {MFAR_REPO_DIR}...")
        shutil.rmtree(MFAR_REPO_DIR)

    if not MFAR_REPO_DIR.exists():
        print(f"Cloning mFAR into {MFAR_REPO_DIR}...")
        run_cmd(["git", "clone", MFAR_REPO_URL, str(MFAR_REPO_DIR)])

    if install_deps:
        py311 = find_mfar_python_executable()
        if py311:
            run_cmd([poetry, "env", "use", py311], cwd=MFAR_REPO_DIR)

        # Verify whether the Poetry environment already has mfar installed
        probe = subprocess.run(
            [
                poetry,
                "run",
                "python",
                "-c",
                "import mfar, torch, tqdm",
            ],
            cwd=str(MFAR_REPO_DIR),
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            print("Installing mFAR dependencies in its isolated Poetry environment...")
            run_cmd([poetry, "lock", "--no-update"], cwd=MFAR_REPO_DIR)
            run_cmd([poetry, "install"], cwd=MFAR_REPO_DIR)


def ensure_trec_eval() -> Path:
    """Build and install `trec_eval` locally under `.tools/bin` if not on PATH."""
    existing = shutil.which("trec_eval")
    if existing:
        return Path(existing)

    local_bin = TREC_EVAL_BIN_DIR / "trec_eval"
    if local_bin.exists():
        return local_bin

    print("Building trec_eval locally for mFAR evaluation...")
    TREC_EVAL_SRC_DIR.parent.mkdir(parents=True, exist_ok=True)
    TREC_EVAL_BIN_DIR.mkdir(parents=True, exist_ok=True)
    if not TREC_EVAL_SRC_DIR.exists():
        run_cmd(["git", "clone", "--depth", "1", TREC_EVAL_REPO_URL, str(TREC_EVAL_SRC_DIR)])
    run_cmd(["make"], cwd=TREC_EVAL_SRC_DIR)
    shutil.copy2(TREC_EVAL_SRC_DIR / "trec_eval", local_bin)
    local_bin.chmod(0o755)
    print(f"Installed trec_eval to {local_bin}")
    return local_bin


def verify_corpus_ids(corpus_dir: Path, expected_ids: set[str], label: str) -> None:
    candidates = [
        p for p in corpus_dir.rglob("*")
        if p.is_file() and p.name in {"corpus", "corpus.tsv"}
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"{label}: expected 1 corpus file in {corpus_dir}, found {len(candidates)}."
        )
    actual_ids = set()
    with candidates[0].open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                actual_ids.add(str(parts[0]))
    if actual_ids != expected_ids:
        raise RuntimeError(
            f"{label}: corpus ID mismatch (actual={len(actual_ids)}, expected={len(expected_ids)})."
        )
    print(f"{label}: verified {len(actual_ids)} matching candidate document IDs.")


def prepare_prime_mfar(max_docs: int = MAX_DOCS) -> None:
    from stark_qa import load_skb

    paths = get_mfar_paths("prime")
    poetry = ensure_poetry_available()

    kb = load_skb("prime", download_processed=True, root=str(DATASET_DIR))
    expected_ids = {str(i) for i in range(min(max_docs, kb.num_nodes()))}

    # 1. Convert Prime corpus to TREC JSON format
    if paths.corpus_file.exists():
        paths.corpus_file.unlink()
    run_cmd(
        [
            poetry, "run", "python", "-m", "mfar.commands.stark.stark_to_trec",
            "--out", str(paths.corpus_dir),
            "--dataset_name", "prime",
            "--max_docs", str(max_docs),
        ],
        cwd=MFAR_REPO_DIR,
    )
    verify_corpus_ids(paths.corpus_dir, expected_ids, "STaRK-Prime")

    # 2. Download/prepare official Prime queries & qrels
    run_cmd(
        [
            poetry, "run", "python", "-m", "mfar.commands.stark.download_queries",
            "--out", str(paths.query_dir),
            "--dataset_name", "prime",
            "--max_docs", str(max_docs),
        ],
        cwd=MFAR_REPO_DIR,
    )

    # 3. Build BM25S lexical index
    run_cmd(
        [
            poetry, "run", "python", "-m", "mfar.commands.create_bm25s_index",
            "--data_path", str(paths.corpus_dir),
            "--dataset_name", "prime",
            "--output_path", str(paths.index_dir),
        ],
        cwd=MFAR_REPO_DIR,
    )
    print("STaRK-Prime mFAR preprocessing complete.")


# Official mFAR MAG field mappings (from notebook Cell 146)
FIELDS_MAG_MFAR = {
    "paper___cites___paper": "title",
    "author___writes___paper": "DisplayName",
    "paper___has_topic___field_of_study": "DisplayName",
    "author___affiliated_with___institution": "DisplayName",
}


def _clean_mfar_document(obj):
    if isinstance(obj, str):
        return (
            obj.replace("\n", " ")
            .replace("\t", " ")
            .replace("\r", " ")
            .replace("\u001f", " ")
            .strip()
        )
    if isinstance(obj, list):
        return [_clean_mfar_document(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clean_mfar_document(v) for k, v in obj.items()}
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, np.bool_):
        return obj.item()
    raise ValueError(f"Unexpected type in MAG document: {type(obj)}")


def prepare_mag_mfar(max_docs: int = MAX_DOCS) -> None:
    """Memory-conscious MAG corpus & query converter matching notebook Cells 146-151."""
    from stark_qa import load_qa, load_skb

    paths = get_mfar_paths("mag")
    poetry = ensure_poetry_available()

    kb_mag = load_skb("mag", download_processed=True, root=str(DATASET_DIR))
    qa_mag = load_qa("mag", root=str(DATASET_DIR))
    idx_split_mag = qa_mag.get_idx_split()

    indices_mag = [int(doc_id) for doc_id in kb_mag.candidate_ids[:max_docs]]
    expected_ids = set(map(str, indices_mag))
    candidate_id_set = set(indices_mag)

    # 1. Incremental, cache-free MAG corpus conversion
    corpus_path = paths.corpus_dir / "corpus"
    if corpus_path.exists():
        corpus_path.unlink()

    with corpus_path.open("w", encoding="utf-8") as f_corpus:
        for position, idx in enumerate(tqdm(indices_mag, desc="Converting MAG to mFAR TREC")):
            node_info = kb_mag.node_info[idx]
            edge_fields = {}

            for rel_type in kb_mag.edge_type_dict.values():
                if rel_type not in FIELDS_MAG_MFAR:
                    continue
                neighbors = kb_mag.get_neighbor_nodes(idx, rel_type)
                if (
                    rel_type == "author___writes___paper"
                    and "author___affiliated_with___institution" in FIELDS_MAG_MFAR
                ):
                    neighbors_hop = [
                        kb_mag.get_neighbor_nodes(n, "author___affiliated_with___institution")
                        for n in neighbors
                    ]
                    edge_fields[rel_type] = neighbors
                    edge_fields["author___affiliated_with___institution"] = {
                        author_id: inst_ids
                        for author_id, inst_ids in zip(neighbors, neighbors_hop)
                    }
                else:
                    edge_fields[rel_type] = neighbors

            edge_info = {}
            for rel_type, obj in edge_fields.items():
                if isinstance(obj, dict):
                    if rel_type == "author___affiliated_with___institution":
                        edge_info[rel_type] = {}
                        for author_id, inst_ids in obj.items():
                            author_name = kb_mag.node_info[author_id][
                                FIELDS_MAG_MFAR["author___writes___paper"]
                            ]
                            if author_name not in [-1, "-1"]:
                                for inst_id in inst_ids:
                                    edge_info[rel_type][author_name] = [
                                        kb_mag.node_info[inst_id][FIELDS_MAG_MFAR[rel_type]]
                                    ]
                    else:
                        edge_info[rel_type] = {
                            kb_mag.node_type_dict[key]: [
                                kb_mag.node_info[neighbor][FIELDS_MAG_MFAR[rel_type]]
                                for neighbor in obj[key]
                            ]
                            for key in obj
                        }
                else:
                    edge_info[rel_type] = [
                        kb_mag.node_info[neighbor][FIELDS_MAG_MFAR[rel_type]]
                        for neighbor in obj
                        if kb_mag.node_info[neighbor][FIELDS_MAG_MFAR[rel_type]] not in [-1, "-1"]
                    ]

            doc = _clean_mfar_document(node_info | edge_info)
            if position > 0:
                f_corpus.write("\n")
            f_corpus.write(f"{idx}\t{json.dumps(doc, ensure_ascii=False)}")

    verify_corpus_ids(paths.corpus_dir, expected_ids, "STaRK-MAG")

    # 2. Generate MAG train/val/test queries & qrels
    for split_name in ("train", "val", "test"):
        q_path = paths.query_dir / f"{split_name}.queries"
        r_path = paths.query_dir / f"{split_name}.qrels"
        q_count = 0
        with q_path.open("w", encoding="utf-8") as qf, r_path.open("w", encoding="utf-8") as rf:
            for dataset_idx in tqdm(
                idx_split_mag[split_name].tolist(),
                desc=f"Preparing MAG {split_name} queries",
            ):
                query_text, query_id, answer_ids, _meta = qa_mag[dataset_idx]
                relevant_ids = sorted(
                    {int(aid) for aid in answer_ids if int(aid) in candidate_id_set}
                )
                if not relevant_ids:
                    continue
                clean_q = str(query_text).replace("\t", " ").replace("\n", " ").strip()
                qf.write(f"{query_id}\t{clean_q}\n")
                q_count += 1
                for doc_id in relevant_ids:
                    rf.write(f"{query_id}\t0\t{doc_id}\t1\n")
        print(f"MAG {split_name}: {q_count} queries written.")

    # 3. Build BM25S lexical index
    run_cmd(
        [
            poetry, "run", "python", "-m", "mfar.commands.create_bm25s_index",
            "--data_path", str(paths.corpus_dir),
            "--dataset_name", "mag",
            "--output_path", str(paths.index_dir),
        ],
        cwd=MFAR_REPO_DIR,
    )
    print("STaRK-MAG mFAR preprocessing complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local mFAR corpus, queries, and indexes.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=("prime", "mag"),
        default=("prime", "mag"),
        help="One or more datasets to prepare (default: prime mag).",
    )
    parser.add_argument("--max-docs", type=int, default=MAX_DOCS)
    parser.add_argument(
        "--skip-repo-setup",
        action="store_true",
        help="Skip cloning/installing mFAR Poetry dependencies if already set up.",
    )
    args = parser.parse_args()

    ensure_mfar_repo(install_deps=not args.skip_repo_setup)
    ensure_trec_eval()

    datasets = tuple(dataset for dataset in ("prime", "mag") if dataset in args.dataset)
    for ds in datasets:
        print(f"\n{'=' * 18} PREPARING mFAR: {ds.upper()} {'=' * 18}")
        if ds == "prime":
            prepare_prime_mfar(max_docs=args.max_docs)
        else:
            prepare_mag_mfar(max_docs=args.max_docs)


if __name__ == "__main__":
    main()