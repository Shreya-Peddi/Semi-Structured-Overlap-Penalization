"""Prepare STaRK-Prime / STaRK-MAG and run the retrieval comparisons.

This script performs BM25, BM25F, Contriever-flat, multi-field Contriever,
evaluation, and RRF. It loads the already-evaluated
mFAR qres and validates its query/candidate coverage before using it.

Use --without-mfar only for a baseline-only run. In that case mFAR and all
mFAR-containing RRF rows are omitted; do not compare that table as the full
five-system experiment.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from config import (
    DATASET_DIR, INDEX_DIR, EMBEDDING_DIR, RUN_DIR, RESULTS_DIR,
    MAX_DOCS, TOP_K, EVAL_K, RRF_K, CONTRIEVER_MODEL_NAME,
    CONTRIEVER_MAX_LENGTH, CONTRIEVER_BATCH_SIZE, MAG_FIELDS,
    create_project_directories, get_device,
)
from retrieval import (
    BM25Retriever, BM25FRetriever, ContrieverEncoder,
    load_trec_queries_and_qrels, load_mfar_qres, read_mfar_corpus_ids,
    evaluate_runs, reciprocal_rank_fusion, generate_rrf_runs,
    RRF_CONFIGURATIONS, save_pickle,
)


def flatten(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(
            part for key, val in value.items()
            for part in (str(key), flatten(val)) if part
        )
    if isinstance(value, (list, tuple, set)):
        return " ".join(filter(None, (flatten(x) for x in value)))
    return str(value)


def flatten_field(value) -> str:
    return flatten(value)


def prepare_prime(kb):
    doc_ids = list(range(min(MAX_DOCS, kb.num_nodes())))
    documents, fields_by_doc = {}, {}
    for doc_id in tqdm(doc_ids, desc="Preparing STaRK-Prime documents"):
        raw = kb.get_doc_info(doc_id, add_rel=True)
        documents[doc_id] = flatten(raw)
        if isinstance(raw, dict):
            fields_by_doc[doc_id] = {
                str(k): flatten_field(v) for k, v in raw.items()
            }
        else:
            fields_by_doc[doc_id] = {"content": flatten_field(raw)}
    fields = sorted({field for doc in fields_by_doc.values() for field in doc})
    return doc_ids, documents, fields_by_doc, fields


def clean_mag(value) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"", "-1", "nan", "none"} else value


def join_nonempty(values) -> str:
    return " ".join(str(v).strip() for v in values if v and str(v).strip())


def prepare_mag(kb):
    # Keep the exact candidate-ID ordering from STaRK's MAG knowledge base.
    doc_ids = [int(x) for x in kb.candidate_ids[:MAX_DOCS]]
    documents, fields_by_doc = {}, {}
    for doc_id in tqdm(doc_ids, desc="Preparing STaRK-MAG papers"):
        node = kb[doc_id]
        title = clean_mag(getattr(node, "title", ""))
        abstract = clean_mag(getattr(node, "abstract", ""))

        author_affiliations = []
        for author_id in kb.get_neighbor_nodes(doc_id, "author___writes___paper"):
            author = kb[author_id]
            author_name = clean_mag(getattr(author, "DisplayName", ""))
            institutions = []
            for inst_id in kb.get_neighbor_nodes(
                author_id, "author___affiliated_with___institution"
            ):
                inst_name = clean_mag(getattr(kb[inst_id], "DisplayName", ""))
                if inst_name:
                    institutions.append(inst_name)
            if author_name:
                author_affiliations.append(
                    f"{author_name} ({', '.join(institutions)})"
                    if institutions else author_name
                )

        cited_titles = []
        for cited_id in kb.get_neighbor_nodes(doc_id, "paper___cites___paper"):
            cited_title = clean_mag(getattr(kb[cited_id], "title", ""))
            if cited_title:
                cited_titles.append(cited_title)

        topics = []
        for topic_id in kb.get_neighbor_nodes(
            doc_id, "paper___has_topic___field_of_study"
        ):
            topic = clean_mag(getattr(kb[topic_id], "DisplayName", ""))
            if topic:
                topics.append(topic)

        fields_by_doc[doc_id] = {
            "abstract": abstract,
            "author___affiliated_with___institution": join_nonempty(author_affiliations),
            "paper___cites___paper": join_nonempty(cited_titles),
            "paper___has_topic___field_of_study": join_nonempty(topics),
            "title": title,
        }
        documents[doc_id] = "\n".join(
            f"{field}: {fields_by_doc[doc_id][field]}"
            for field in MAG_FIELDS if fields_by_doc[doc_id][field]
        )
    return doc_ids, documents, fields_by_doc, list(MAG_FIELDS)


def save_dataset_artifacts(dataset: str, doc_ids, documents, field_documents, fields):
    folder = DATASET_DIR / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for name, obj in (
        (f"{dataset}_documents.pkl", documents),
        (f"{dataset}_field_documents.pkl", field_documents),
        (f"{dataset}_doc_ids.pkl", doc_ids),
        (f"{dataset}_field_schema.pkl", fields),
    ):
        with (folder / name).open("wb") as f:
            pickle.dump(obj, f)


def make_mag_mfar_queries(qa_dataset, splits, doc_ids):
    """Create MAG TREC query/qrels files using the notebook's split filtering."""
    out = DATASET_DIR / "mfar_mag" / "queries"
    out.mkdir(parents=True, exist_ok=True)
    candidate_ids = set(map(int, doc_ids))
    for split in ("train", "val", "test"):
        qpath, rpath = out / f"{split}.queries", out / f"{split}.qrels"
        with qpath.open("w", encoding="utf-8") as qf, rpath.open("w", encoding="utf-8") as rf:
            for idx in splits[split].tolist():
                query_text, query_id, answer_ids, _metadata = qa_dataset[idx]
                relevant = sorted({
                    int(x) for x in answer_ids if int(x) in candidate_ids
                })
                if not relevant:
                    continue
                query_text = str(query_text).replace("\t", " ").replace("\n", " ").strip()
                qf.write(f"{query_id}\t{query_text}\n")
                for doc_id in relevant:
                    rf.write(f"{query_id}\t0\t{doc_id}\t1\n")


def load_queries(dataset: str, qa_dataset=None, splits=None, doc_ids=None):
    if dataset == "mag":
        qpath = DATASET_DIR / "mfar_mag" / "queries" / "test.queries"
        rpath = DATASET_DIR / "mfar_mag" / "queries" / "test.qrels"
        if not qpath.exists() or not rpath.exists():
            make_mag_mfar_queries(qa_dataset, splits, doc_ids)
    else:
        qpath = DATASET_DIR / "mfar_prime" / "queries" / "test.queries"
        rpath = DATASET_DIR / "mfar_prime" / "queries" / "test.qrels"
    if not qpath.exists() or not rpath.exists():
        raise FileNotFoundError(
            f"Missing official mFAR test query/qrels files:\n{qpath}\n{rpath}\n"
            "For Prime, run the notebook's official mFAR download_queries step "
            "and put its output under data/datasets/mfar_prime/queries/. "
            "For MAG, this script generates the files from STaRK's official split."
        )
    return load_trec_queries_and_qrels(qpath, rpath)


def run_dataset(dataset: str, without_mfar: bool):
    from stark_qa import load_skb, load_qa

    print(f"\n{'='*18} {dataset.upper()} {'='*18}")
    kb = load_skb(dataset, download_processed=True, root=str(DATASET_DIR))
    qa = load_qa(dataset, root=str(DATASET_DIR))
    splits = qa.get_idx_split()

    if dataset == "prime":
        doc_ids, documents, field_documents, fields = prepare_prime(kb)
    else:
        doc_ids, documents, field_documents, fields = prepare_mag(kb)

    if not doc_ids:
        raise RuntimeError(f"No documents prepared for {dataset}.")
    save_dataset_artifacts(dataset, doc_ids, documents, field_documents, fields)
    print(f"{dataset}: {len(doc_ids)} documents; {len(fields)} fields.")

    queries = load_queries(dataset, qa, splits, doc_ids)
    print(f"{dataset}: {len(queries)} official test queries with qrels.")

    # Initialize methods and preserve the same document ordering everywhere.
    bm25 = BM25Retriever(documents, doc_ids)
    bm25f = BM25FRetriever(
        field_documents, doc_ids, fields, INDEX_DIR / f"{dataset}_terrier_bm25f"
    )
    encoder = ContrieverEncoder(
        CONTRIEVER_MODEL_NAME, get_device(),
        max_length=CONTRIEVER_MAX_LENGTH, batch_size=CONTRIEVER_BATCH_SIZE,
    )
    flat_embeddings, flat_ids = encoder.encode_or_load_flat(
        documents, doc_ids,
        EMBEDDING_DIR / f"{dataset}_contriever_embeddings_2000.pt",
        EMBEDDING_DIR / f"{dataset}_contriever_doc_ids_2000.pkl",
        dataset.upper(),
    )
    field_data = encoder.encode_or_load_fields(
        field_documents, doc_ids, fields,
        EMBEDDING_DIR / f"{dataset}_contriever_multifield_2000.pt",
        dataset.upper(),
    )
    if list(map(str, flat_ids)) != list(map(str, doc_ids)):
        raise RuntimeError("Flat Contriever IDs do not match the prepared corpus.")
    if list(map(str, field_data["doc_ids"])) != list(map(str, doc_ids)):
        raise RuntimeError("Multi-field Contriever IDs do not match the prepared corpus.")

    # Candidate-ID verification for the four locally generated methods.
    expected_ids = set(map(str, doc_ids))
    if bm25.doc_ids and set(bm25.doc_ids) != expected_ids:
        raise RuntimeError("BM25 candidate IDs mismatch.")
    if bm25f.doc_ids != expected_ids:
        raise RuntimeError("BM25F candidate IDs mismatch.")

    runs = {name: {} for name in ("bm25", "bm25f", "contriever", "multifield")}
    for record in tqdm(queries, desc=f"{dataset} retrieval runs"):
        qid, query = str(record["query_id"]), record["query"]
        runs["bm25"][qid] = bm25.search(query, TOP_K)
        runs["bm25f"][qid] = bm25f.search(query, TOP_K)
        runs["contriever"][qid] = encoder.search_flat(query, flat_embeddings, flat_ids, TOP_K)
        runs["multifield"][qid] = encoder.search_multifield(query, field_data, TOP_K)

    for name, result in runs.items():
        save_pickle(result, RUN_DIR / f"{dataset}_{name}_2000_test.pkl")

    # Load and validate mFAR as an existing evaluated run. No training is launched.
    mfar_path = RESULTS_DIR / f"mfar_{dataset}" / "additional_0.qres"
    if not without_mfar:
        corpus_dir = DATASET_DIR / f"mfar_{dataset}" / "corpus"
        mfar_ids = read_mfar_corpus_ids(corpus_dir)
        if mfar_ids != expected_ids:
            raise RuntimeError(
                f"{dataset} mFAR corpus IDs do not match the {len(doc_ids)}-document "
                f"baseline corpus (mFAR={len(mfar_ids)}, expected={len(expected_ids)})."
            )
        runs["mfar"] = load_mfar_qres(mfar_path)
    else:
        print("Baseline-only mode: mFAR and mFAR-containing RRF combinations are omitted.")

    expected_qids = {str(q["query_id"]) for q in queries}
    for name, result in runs.items():
        actual = set(result)
        if actual != expected_qids:
            raise RuntimeError(
                f"{dataset} {name} query IDs mismatch: "
                f"missing={len(expected_qids-actual)}, extra={len(actual-expected_qids)}"
            )

    metrics_rows = []
    for name, label in (
        ("bm25", "BM25"), ("bm25f", "BM25F"),
        ("contriever", "Contriever (Flat)"),
        ("multifield", "Contriever (Multi-Field)"),
        ("mfar", "mFAR"),
    ):
        if name in runs:
            metrics_rows.append({
                "Model": label,
                **evaluate_runs(runs[name], queries, EVAL_K),
            })

    # Generate only combinations whose constituent systems are available.
    rrf_runs = {}
    rrf_metrics = {}
    for label, systems in RRF_CONFIGURATIONS.items():
        if not all(system in runs for system in systems):
            continue
        fused = {}
        for record in tqdm(queries, desc=f"{dataset} RRF {label}"):
            qid = str(record["query_id"])
            fused[qid] = reciprocal_rank_fusion(
                [runs[system][qid] for system in systems], k=RRF_K
            )
        rrf_runs[label] = fused
        rrf_metrics[label] = evaluate_runs(fused, queries, EVAL_K)
        metrics_rows.append({"Model": f"{label} (RRF)", **rrf_metrics[label]})

    save_pickle({"individual": runs, "rrf": rrf_runs},
                RUN_DIR / f"{dataset}_all_retrieval_runs.pkl")
    comparison = pd.DataFrame(metrics_rows)
    comparison_path = RESULTS_DIR / f"{dataset}_full_retrieval_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"\n{dataset} comparison:\n{comparison.to_string(index=False)}")
    print(f"Saved: {comparison_path}")
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=("prime", "mag"),
        default=("prime", "mag"),
        help="One or more datasets to run (default: prime mag).",
    )
    parser.add_argument(
        "--without-mfar", action="store_true",
        help="Run only BM25/BM25F/Contriever baselines; omit mFAR and its RRF combinations.",
    )
    args = parser.parse_args()
    create_project_directories()
    print("Baselines directory:", Path(__file__).resolve().parent)
    print("Compute device:", get_device())
    datasets = tuple(dataset for dataset in ("prime", "mag") if dataset in args.dataset)
    tables = []
    for dataset in datasets:
        tables.append(run_dataset(dataset, args.without_mfar))
    if len(tables) == 2:
        prime, mag = tables
        prime = prime.copy()
        mag = mag.copy()
        prime.insert(0, "Dataset", "STaRK-Prime")
        mag.insert(0, "Dataset", "STaRK-MAG")
        combined = pd.concat([prime, mag], ignore_index=True)
        path = RESULTS_DIR / "prime_mag_combined_comparison.csv"
        combined.to_csv(path, index=False)
        print(f"\nCombined comparison saved: {path}")


if __name__ == "__main__":
    main()
