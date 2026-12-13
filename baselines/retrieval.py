"""Reusable retrieval, evaluation, and fusion components."""
from __future__ import annotations

import re
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", str(text).lower())


class BM25Retriever:
    def __init__(self, documents: Mapping, doc_ids: Sequence):
        self.doc_ids = [str(x) for x in doc_ids]
        corpus = [tokenize(documents[doc_id]) for doc_id in doc_ids]
        self.model = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 100) -> list[dict]:
        scores = self.model.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:min(top_k, len(self.doc_ids))]
        return [{"doc_id": self.doc_ids[i], "score": float(scores[i])}
                for i in order]


class BM25FRetriever:
    """PyTerrier/Terrier BM25F, matching the notebook's equal field weights."""
    def __init__(self, field_documents: Mapping, doc_ids: Sequence,
                 fields: Sequence[str], index_path: Path):
        import pyterrier as pt

        if not pt.started():
            pt.init()
        self.fields = list(fields)
        records = []
        for doc_id in doc_ids:
            row = {"docno": str(doc_id)}
            for field in self.fields:
                row[field] = str(field_documents[doc_id].get(field, ""))
            records.append(row)

        # Rebuild the index to ensure it matches the current 2,000-doc corpus.
        indexer = pt.IterDictIndexer(
            str(index_path), fields=True, text_attrs=self.fields,
            meta={"docno": 32}, meta_reverse=["docno"], overwrite=True,
        )
        ref = indexer.index(records)
        self.index = pt.IndexFactory.of(ref)
        controls = {}
        for i in range(len(self.fields)):
            controls[f"w.{i}"] = 1.0
            controls[f"c.{i}"] = 0.75
        self.retriever = pt.terrier.Retriever(
            self.index, wmodel="BM25F", controls=controls, num_results=100
        )
        self.doc_ids = set()
        meta = self.index.getMetaIndex()
        count = self.index.getCollectionStatistics().getNumberOfDocuments()
        for internal_id in range(count):
            self.doc_ids.add(str(meta.getItem("docno", internal_id)))
        expected = set(map(str, doc_ids))
        if self.doc_ids != expected:
            raise RuntimeError("BM25F index document IDs differ from prepared corpus.")

    def search(self, query: str, top_k: int = 100) -> list[dict]:
        frame = pd.DataFrame([{"qid": "query", "query": query}])
        results = self.retriever.transform(frame).sort_values("rank").head(top_k)
        return [{"doc_id": str(row.docno), "score": float(row.score)}
                for row in results.itertuples()]


class ContrieverEncoder:
    """Contriever mean pooling + L2 normalization, as in the notebook."""
    def __init__(self, model_name: str, device: torch.device,
                 max_length: int = 512, batch_size: int = 8):
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.hidden_size = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], desc: str = "Encoding") -> torch.Tensor:
        if not texts:
            return torch.empty((0, self.hidden_size), dtype=torch.float32)
        batches = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc=desc):
            batch = list(map(str, texts[start:start + self.batch_size]))
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            output = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).expand(output.size()).float()
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            batches.append(F.normalize(pooled, p=2, dim=1).cpu())
        return torch.cat(batches, dim=0)

    def encode_or_load_flat(self, documents: Mapping, doc_ids: Sequence,
                            cache_path: Path, ids_path: Path,
                            dataset_label: str) -> tuple[torch.Tensor, list]:
        if cache_path.exists() and ids_path.exists():
            embeddings = torch.load(cache_path, map_location="cpu", weights_only=False)
            with ids_path.open("rb") as f:
                cached_ids = pickle.load(f)
            if list(map(str, cached_ids)) == list(map(str, doc_ids)):
                return embeddings.cpu(), cached_ids
            print(f"{dataset_label}: cached flat embeddings do not match IDs; regenerating.")
        texts = [documents[x] for x in doc_ids]
        embeddings = self.encode(texts, desc=f"{dataset_label} flat document embeddings")
        ids = list(doc_ids)
        torch.save(embeddings, cache_path)
        with ids_path.open("wb") as f:
            pickle.dump(ids, f)
        return embeddings, ids

    def encode_or_load_fields(self, field_documents: Mapping, doc_ids: Sequence,
                              fields: Sequence[str], cache_path: Path,
                              dataset_label: str) -> dict:
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if (list(map(str, cached["doc_ids"])) == list(map(str, doc_ids))
                    and list(cached["field_names"]) == list(fields)):
                return cached
            print(f"{dataset_label}: cached multi-field embeddings do not match; regenerating.")

        matrices, masks = {}, {}
        for field in fields:
            texts, positions = [], []
            for i, doc_id in enumerate(doc_ids):
                value = str(field_documents[doc_id].get(field, "")).strip()
                if value:
                    texts.append(f"{field}: {value}")
                    positions.append(i)
            matrix = torch.zeros((len(doc_ids), self.hidden_size), dtype=torch.float32)
            mask = torch.zeros(len(doc_ids), dtype=torch.bool)
            if positions:
                matrix[positions] = self.encode(
                    texts, desc=f"{dataset_label} field {field}"
                )
                mask[positions] = True
            matrices[field], masks[field] = matrix, mask
        data = {"doc_ids": list(doc_ids), "field_names": list(fields),
                "embeddings": matrices, "masks": masks}
        torch.save(data, cache_path)
        return data

    def search_flat(self, query: str, embeddings: torch.Tensor,
                    doc_ids: Sequence, top_k: int = 100) -> list[dict]:
        q = self.encode([query], desc="Encoding query")[0]
        scores = embeddings @ q
        count = min(top_k, len(doc_ids))
        indices = torch.topk(scores, k=count).indices.tolist()
        return [{"doc_id": str(doc_ids[i]), "score": float(scores[i])}
                for i in indices]

    def search_multifield(self, query: str, field_data: dict,
                          top_k: int = 100) -> list[dict]:
        q = self.encode([query], desc="Encoding query")[0]
        fields = field_data["field_names"]
        per_field = []
        for field in fields:
            scores = field_data["embeddings"][field] @ q
            scores[~field_data["masks"][field]] = float("-inf")
            per_field.append(scores)
        stacked = torch.stack(per_field, dim=0)
        doc_scores, best_fields = torch.max(stacked, dim=0)
        valid = torch.isfinite(doc_scores)
        valid_indices = torch.where(valid)[0]
        if not len(valid_indices):
            return []
        valid_scores = doc_scores[valid]
        positions = torch.topk(valid_scores, k=min(top_k, len(valid_scores))).indices
        output = []
        for pos in positions.tolist():
            idx = int(valid_indices[pos])
            output.append({
                "doc_id": str(field_data["doc_ids"][idx]),
                "score": float(doc_scores[idx]),
                "best_field": fields[int(best_fields[idx])],
            })
        return output


def load_trec_queries_and_qrels(query_path: Path, qrels_path: Path) -> list[dict]:
    query_texts = {}
    with query_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                query_texts[str(parts[0])] = parts[1].strip()

    qrels = defaultdict(set)
    with qrels_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and float(parts[3]) > 0:
                qrels[str(parts[0])].add(str(parts[2]))

    records = [
        {"query_id": qid, "query": text, "answer_ids": sorted(qrels[qid])}
        for qid, text in query_texts.items() if qrels.get(qid)
    ]
    if not records:
        raise RuntimeError(
            f"No query records with relevance judgments in {query_path} / {qrels_path}"
        )
    return records


def load_mfar_qres(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"mFAR qres not found: {path}\n"
            "Place the notebook's evaluated additional_0.qres file here, or run "
            "the official mFAR evaluation pipeline separately."
        )
    runs = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, doc_id = str(parts[0]), str(parts[2])
            runs[qid].append({
                "doc_id": doc_id, "rank": int(parts[3]), "score": float(parts[4])
            })
    result = {}
    for qid, ranking in runs.items():
        result[qid] = sorted(ranking, key=lambda x: x["rank"])
    return result


def read_mfar_corpus_ids(corpus_dir: Path) -> set[str]:
    candidates = []
    for path in corpus_dir.rglob("*"):
        if path.is_file() and path.name in {"corpus", "corpus.tsv"}:
            candidates.append(path)
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one mFAR corpus/corpus.tsv under {corpus_dir}; "
            f"found {len(candidates)}. Prepare the mFAR corpus as in the notebook."
        )
    ids = set()
    with candidates[0].open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                ids.add(str(parts[0]))
    return ids


def evaluate_ranking(results: Sequence[dict], answer_ids: Iterable,
                     k: int = 10) -> dict:
    answers = set(map(str, answer_ids))
    ranked = [str(x["doc_id"]) for x in results[:k]]
    relevant_ranks = [i + 1 for i, doc_id in enumerate(ranked) if doc_id in answers]
    precision = len(relevant_ranks) / len(ranked) if ranked else 0.0
    recall = len(relevant_ranks) / len(answers) if answers else 0.0
    mrr = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
    dcg = sum(1.0 / np.log2(rank + 1) for rank in relevant_ranks)
    ideal_count = min(len(answers), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {f"Precision@{k}": precision, f"Recall@{k}": recall,
            "MRR": mrr, f"nDCG@{k}": dcg / idcg if idcg else 0.0}


def evaluate_runs(runs: Mapping, query_records: Sequence[dict], k: int = 10) -> dict:
    rows = []
    for record in query_records:
        qid = str(record["query_id"])
        if qid in runs:
            rows.append(evaluate_ranking(runs[qid], record["answer_ids"], k))
    if not rows:
        raise ValueError("No matching query IDs between runs and evaluation queries.")
    return pd.DataFrame(rows).mean().to_dict()


def reciprocal_rank_fusion(rankings: Sequence[Sequence[dict]], k: int = 60) -> list[dict]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[str(result["doc_id"])] += 1.0 / (k + rank)
    return [{"doc_id": doc_id, "score": float(score)}
            for doc_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


RRF_CONFIGURATIONS = {
    "BM25F + Contriever (Flat)": ["bm25f", "contriever"],
    "BM25F + Contriever (Multi-Field)": ["bm25f", "multifield"],
    "BM25F + mFAR": ["bm25f", "mfar"],
    "Contriever (Flat) + mFAR": ["contriever", "mfar"],
    "Contriever (Multi-Field) + mFAR": ["multifield", "mfar"],
    "BM25F + Contriever (Flat) + mFAR": ["bm25f", "contriever", "mfar"],
    "BM25F + Contriever (Multi-Field) + mFAR": ["bm25f", "multifield", "mfar"],
}


def generate_rrf_runs(retrieval_runs: Mapping, query_records: Sequence[dict],
                      k: int = 60) -> dict:
    expected = {str(q["query_id"]) for q in query_records}
    for name, runs in retrieval_runs.items():
        actual = set(map(str, runs))
        if actual != expected:
            raise RuntimeError(
                f"{name} query IDs mismatch: missing={len(expected-actual)}, "
                f"extra={len(actual-expected)}"
            )
    fused = {}
    for label, systems in RRF_CONFIGURATIONS.items():
        fused[label] = {}
        for query in tqdm(query_records, desc=f"RRF {label}"):
            qid = str(query["query_id"])
            fused[label][qid] = reciprocal_rank_fusion(
                [retrieval_runs[name][qid] for name in systems], k=k
            )
    return fused


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)
