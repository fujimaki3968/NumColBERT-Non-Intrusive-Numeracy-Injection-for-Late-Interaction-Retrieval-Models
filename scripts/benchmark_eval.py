"""Benchmark evaluation for NumColBERT.

Encodes queries and the document collection with either the released NumColBERT
model class or PyLate's stock ColBERT, computes exhaustive MaxSim scores, and
writes a per-query metric CSV (``nDCG@{10,100}``, ``R@{10,100}``,
``RR@{10,100}``, ``P@10``) computed via ``ir_measures``.

The expected benchmark layout is::

    <benchmark_dir>/queries.tsv      # columns include `query_text`
    <benchmark_dir>/collection.csv   # first column = doc id, has `sentence`
    <benchmark_dir>/<qrel_file>      # JSON: {qid: {doc_id: relevance}}

Usage (run from this repository's root directory):

    uv run python -m scripts.benchmark_eval \
        --model-type numcolbert \
        --model-path /path/to/checkpoint \
        --benchmark-dir /path/to/Benchmarks/FinQuant \
        --output-csv per_query.csv
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import sys
import tempfile
from pathlib import Path

import ir_measures
import numpy as np
import pandas as pd
import torch
from pylate.scores import colbert_scores

# Make ``models`` (NumColBERT) importable when invoked as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models import NumColBERT  # noqa: E402

DEFAULT_MEASURES = ["P@10", "R@10", "R@100", "RR@10", "RR@100", "nDCG@10", "nDCG@100"]


def _load_benchmark(
    benchmark_dir: Path, qrel_file: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    queries = pd.read_csv(benchmark_dir / "queries.tsv", sep="\t")
    queries = queries.rename(columns={"query_text": "text"})
    if "query_id" not in queries.columns:
        queries["id"] = queries.index.astype(str)
    else:
        queries["id"] = queries["query_id"].astype(str)

    collection = pd.read_csv(benchmark_dir / "collection.csv")
    collection = collection.rename(columns={collection.columns[0]: "id"})
    collection["id"] = collection["id"].astype(str)
    collection["text"] = collection["sentence"]

    with (benchmark_dir / qrel_file).open() as f:
        qrels_raw = json.load(f)
    rows: list[dict] = []
    for qid, doc_data in qrels_raw.items():
        if isinstance(doc_data, dict):
            for doc_id, rel in doc_data.items():
                rows.append({"qid": str(qid), "iter": 0, "docid": str(doc_id), "relevance": int(rel)})
        else:
            for doc_id in doc_data:
                rows.append({"qid": str(qid), "iter": 0, "docid": str(doc_id), "relevance": 1})
    qrels = pd.DataFrame(rows, columns=["qid", "iter", "docid", "relevance"])

    return queries, collection, qrels


def _encode_numcolbert(
    model: NumColBERT,
    texts: list[str],
    *,
    is_query: bool,
    batch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    embeddings: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        features = model.tokenize(batch, is_query=is_query)
        features = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in features.items()
        }
        features["is_query"] = is_query
        with torch.no_grad():
            out = model(features)
        emb = out["token_embeddings"].detach().cpu()  # (B, L, D)
        attn = features["attention_mask"].detach().cpu()  # (B, L)
        for i in range(emb.shape[0]):
            length = int(attn[i].sum().item()) if not is_query else emb.shape[1]
            embeddings.append(emb[i, :length].clone())
    return embeddings


def _encode_pylate_colbert(
    model_path: str,
    texts: list[str],
    *,
    is_query: bool,
    batch_size: int,
    device: torch.device,
    cache: dict,
) -> list[torch.Tensor]:
    if "model" not in cache:
        from pylate.models import ColBERT  # local import keeps NumColBERT-only deps optional
        m = ColBERT(model_name_or_path=model_path).to(device).eval()
        cache["model"] = m
    model = cache["model"]
    embeddings_np = model.encode(
        texts,
        batch_size=batch_size,
        is_query=is_query,
        show_progress_bar=True,
    )
    if isinstance(embeddings_np, np.ndarray):
        embeddings_np = list(embeddings_np)
    elif not isinstance(embeddings_np, list):
        embeddings_np = [embeddings_np]
    out: list[torch.Tensor] = []
    for emb in embeddings_np:
        if isinstance(emb, torch.Tensor):
            out.append(emb.detach().cpu().float())
        else:
            out.append(torch.from_numpy(np.asarray(emb)).float())
    return out


def _exhaustive_topk(
    query_embs: list[torch.Tensor],
    doc_embs: list[torch.Tensor],
    *,
    top_k: int,
    query_batch_size: int,
    doc_batch_size: int,
    device: torch.device,
) -> list[list[tuple[float, int]]]:
    """Return for each query the top-k (score, doc_index) pairs."""
    n_queries = len(query_embs)
    n_docs = len(doc_embs)
    if n_queries == 0 or n_docs == 0:
        return [[] for _ in range(n_queries)]
    proj_dim = query_embs[0].shape[-1]
    max_q_len = max(int(q.shape[0]) for q in query_embs)

    heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_queries)]

    for q_start in range(0, n_queries, query_batch_size):
        q_end = min(q_start + query_batch_size, n_queries)
        q_bs = q_end - q_start
        q_pad = torch.zeros((q_bs, max_q_len, proj_dim), dtype=torch.float32, device=device)
        for i, q_idx in enumerate(range(q_start, q_end)):
            q = query_embs[q_idx]
            q_pad[i, : q.shape[0]] = q.to(device)

        for d_start in range(0, n_docs, doc_batch_size):
            d_end = min(d_start + doc_batch_size, n_docs)
            batch = doc_embs[d_start:d_end]
            batch_size_actual = len(batch)
            max_d_len = max(int(d.shape[0]) for d in batch)
            d_pad = torch.zeros(
                (batch_size_actual, max_d_len, proj_dim), dtype=torch.float32, device=device
            )
            d_mask = torch.zeros(
                (batch_size_actual, max_d_len), dtype=torch.bool, device=device
            )
            for i, d in enumerate(batch):
                d_pad[i, : d.shape[0]] = d.to(device)
                d_mask[i, : d.shape[0]] = True

            scores = colbert_scores(q_pad, d_pad, documents_mask=d_mask)  # (q_bs, batch_size_actual)
            scores_cpu = scores.detach().cpu()

            for qi in range(q_bs):
                global_q = q_start + qi
                heap = heaps[global_q]
                for di in range(batch_size_actual):
                    global_d = d_start + di
                    score = float(scores_cpu[qi, di].item())
                    if len(heap) < top_k:
                        heapq.heappush(heap, (score, global_d))
                    else:
                        if score > heap[0][0]:
                            heapq.heapreplace(heap, (score, global_d))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return heaps


def _build_run_df(
    heaps: list[list[tuple[float, int]]],
    query_ids: list[str],
    doc_ids: list[str],
    *,
    run_id: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for q_idx, heap in enumerate(heaps):
        sorted_cands = sorted(heap, key=lambda x: x[0], reverse=True)
        qid = query_ids[q_idx]
        for rank, (score, d_idx) in enumerate(sorted_cands, start=1):
            rows.append(
                {
                    "query_id": str(qid),
                    "iter": "Q0",
                    "doc_id": doc_ids[d_idx],
                    "rank": rank,
                    "score": score,
                    "run_id": run_id,
                }
            )
    return pd.DataFrame(rows, columns=["query_id", "iter", "doc_id", "rank", "score", "run_id"])


def _per_query_metrics(
    run_df: pd.DataFrame, qrels_df: pd.DataFrame, measures: list[str]
) -> pd.DataFrame:
    target_measures = [ir_measures.parse_measure(m) for m in measures]
    with (
        tempfile.NamedTemporaryFile(mode="w+", suffix=".tsv") as qf,
        tempfile.NamedTemporaryFile(mode="w+", suffix=".tsv") as rf,
    ):
        qrels_df.to_csv(qf.name, sep="\t", header=False, index=False, columns=["qid", "iter", "docid", "relevance"])
        run_df.to_csv(rf.name, sep="\t", header=False, index=False,
                      columns=["query_id", "iter", "doc_id", "rank", "score", "run_id"])
        qrels = ir_measures.read_trec_qrels(qf.name)
        run = ir_measures.read_trec_run(rf.name)
        results = list(ir_measures.iter_calc(target_measures, qrels, run))

    long_df = pd.DataFrame(
        [{"query_id": r.query_id, "measure": str(r.measure), "value": r.value} for r in results]
    )
    wide = long_df.pivot_table(index="query_id", columns="measure", values="value", aggfunc="first").reset_index()
    # Match the column order used by the original artifacts: query_id then alphabetical metric order
    ordered = ["query_id"] + [m for m in measures if m in wide.columns]
    return wide[ordered]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("benchmark_eval")

    parser = argparse.ArgumentParser(description="NumColBERT benchmark reproduction script")
    parser.add_argument("--model-type", choices=["numcolbert", "colbert"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--benchmark-dir", required=True, help="Directory containing queries.tsv, collection.csv, qrel_*.json")
    parser.add_argument("--qrel-file", default="qrel_compelete.json")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--doc-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--limit-queries", type=int, default=None,
                        help="If set, only evaluate the first N queries (sanity check).")
    parser.add_argument(
        "--measures",
        nargs="+",
        default=DEFAULT_MEASURES,
        help=f"ir_measures-compatible names (default: {DEFAULT_MEASURES})",
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir).resolve()
    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    log.info("Loading benchmark from %s", benchmark_dir)
    queries, collection, qrels_df = _load_benchmark(benchmark_dir, args.qrel_file)
    if args.limit_queries is not None:
        queries = queries.head(args.limit_queries).reset_index(drop=True)
        keep_qids = set(queries["id"].astype(str))
        qrels_df = qrels_df[qrels_df["qid"].isin(keep_qids)].reset_index(drop=True)
    log.info("Queries: %d  Documents: %d  Qrels: %d", len(queries), len(collection), len(qrels_df))

    device = torch.device(args.device)

    query_texts = queries["text"].astype(str).tolist()
    query_ids = queries["id"].astype(str).tolist()
    doc_texts = collection["text"].astype(str).tolist()
    doc_ids = collection["id"].astype(str).tolist()

    if args.model_type == "numcolbert":
        log.info("Loading NumColBERT from %s", args.model_path)
        model = NumColBERT(model_name_or_path=args.model_path, enable_gate_head=True).to(device).eval()
        log.info("Encoding %d queries (NumColBERT, gated)", len(query_texts))
        query_embs = _encode_numcolbert(model, query_texts, is_query=True,
                                         batch_size=args.query_batch_size, device=device)
        log.info("Encoding %d documents (NumColBERT)", len(doc_texts))
        doc_embs = _encode_numcolbert(model, doc_texts, is_query=False,
                                       batch_size=args.doc_batch_size, device=device)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_id = "NumColBERT-Exhaustive"
    else:
        log.info("Loading PyLate ColBERT from %s", args.model_path)
        cache: dict = {}
        log.info("Encoding %d queries (ColBERT)", len(query_texts))
        query_embs = _encode_pylate_colbert(args.model_path, query_texts, is_query=True,
                                             batch_size=args.query_batch_size, device=device, cache=cache)
        log.info("Encoding %d documents (ColBERT)", len(doc_texts))
        doc_embs = _encode_pylate_colbert(args.model_path, doc_texts, is_query=False,
                                           batch_size=args.doc_batch_size, device=device, cache=cache)
        cache.pop("model", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_id = "ColBERT-Exhaustive"

    log.info("Running exhaustive MaxSim search (top_k=%d)", args.top_k)
    heaps = _exhaustive_topk(
        query_embs, doc_embs,
        top_k=args.top_k,
        query_batch_size=args.query_batch_size,
        doc_batch_size=args.doc_batch_size,
        device=device,
    )

    run_df = _build_run_df(heaps, query_ids, doc_ids, run_id=run_id)
    log.info("Run table rows: %d (expected ~%d)", len(run_df), len(query_ids) * args.top_k)

    log.info("Computing per-query metrics: %s", args.measures)
    per_query = _per_query_metrics(run_df, qrels_df, args.measures)
    per_query.to_csv(output_csv, index=False)
    log.info("Per-query metrics written to %s (%d rows)", output_csv, len(per_query))

    means = per_query.drop(columns=["query_id"]).mean(numeric_only=True)
    log.info("Aggregate (mean over queries):\n%s", means.to_string())


if __name__ == "__main__":
    main()
