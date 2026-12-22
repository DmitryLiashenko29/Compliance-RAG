"""LegalBench-RAG-mini (PrivacyQA) span-level retrieval evaluation."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings

from compliance_rag.data_agent.chunker import LegalChunker
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.data_agent.file_converter import load_markdown_string
from compliance_rag.data_agent.metadata import build_fast_metadata
from compliance_rag.data_agent.schemas import ChunkingConfig, slug
from compliance_rag.llm import data_directory, embedding_usage, get_embeddings, load_project_env, model_label, provider_error_detail
from compliance_rag.retriever_agent import RetrieverAgent
from compliance_rag.retriever_agent.calibrate import _HashEmbeddings
from eval.metrics import chunk_span_matches_gold, mrr, ndcg_at_k, span_precision_at_k, span_recall_at_k

DEFAULT_OUTPUT_JSON = Path("eval/runs/legalbench_privacyqa.json")
DEFAULT_OUTPUT_MD = Path("eval/runs/legalbench_privacyqa.md")
DEFAULT_CACHE_DIR = Path("data/external/legalbench_rag")

PUBLISHED_BASELINES: dict[str, dict[str, float]] = {
    "PrivacyQA": {"precision_at_4": 0.0641, "recall_at_4": 0.2088, "recall_at_8": 0.3238},
    "ContractNLI": {"precision_at_4": 0.1253, "recall_at_4": 0.2979, "recall_at_8": 0.4559},
    "CUAD": {"precision_at_4": 0.0598, "recall_at_4": 0.2792, "recall_at_8": 0.4070},
    "Overall (ALL)": {"precision_at_4": 0.0497, "recall_at_4": 0.2130, "recall_at_8": 0.3451},
}


def make_synthetic_privacyqa_fixture() -> tuple[dict[str, str], list[dict[str, Any]]]:
    doc_a = (
        "# AppAlpha Privacy Policy\n\n## 1. Data Collection\n"
        "We collect your email address, username, and device identifiers when you create an account.\n\n"
        "## 2. Third-Party Sharing\n"
        "We do not sell personal information to third parties. We share analytics data with trusted cloud processors under strict confidentiality obligations.\n\n"
        "## 3. Data Retention\n"
        "Account data is retained for 90 days after account deletion request, except where legal obligations require longer storage.\n"
    )
    doc_b = (
        "# AppBeta Privacy Policy\n\n## 1. Cookies and Tracking\n"
        "AppBeta uses session cookies and local storage to keep you signed in and remember language preferences.\n\n"
        "## 2. Children's Privacy\n"
        "Our service is not directed to children under 13 years of age. If we discover data from a child under 13, we delete it promptly.\n"
    )
    def _span(fp: str, text: str, start_phrase: str, full_phrase: str) -> dict[str, Any]:
        s = text.index(start_phrase)
        return {"file_path": fp, "span": [s, s + len(full_phrase)]}

    return {"privacy_qa/app_alpha.txt": doc_a, "privacy_qa/app_beta.txt": doc_b}, [
        {"query": "Do you sell my personal information to third parties?", "snippets": [_span("privacy_qa/app_alpha.txt", doc_a, "We do not sell", "We do not sell personal information to third parties. We share analytics data with trusted cloud processors under strict confidentiality obligations.")]},
        {"query": "How long is account data retained after I delete my account?", "snippets": [_span("privacy_qa/app_alpha.txt", doc_a, "Account data is retained", "Account data is retained for 90 days after account deletion request, except where legal obligations require longer storage.")]},
        {"query": "Can children under 13 use AppBeta?", "snippets": [_span("privacy_qa/app_beta.txt", doc_b, "Our service is not directed", "Our service is not directed to children under 13 years of age. If we discover data from a child under 13, we delete it promptly.")]},
    ]


def load_privacyqa_from_dir(data_dir: str | Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    root = Path(data_dir)
    bench_path = next((p for p in (root / "benchmarks/privacy_qa.json", root / "privacy_qa.json", root / "data/benchmarks/privacy_qa.json") if p.is_file()), None)
    if bench_path is None:
        raise FileNotFoundError(f"privacy_qa.json not found under {root}")
    raw = json.loads(bench_path.read_text(encoding="utf-8"))
    tests = raw.get("tests") if isinstance(raw, dict) else raw
    needed = {str(sn.get("file_path", "")).replace("\\", "/") for t in tests for sn in t.get("snippets", []) if sn.get("file_path")}
    corpus: dict[str, str] = {}
    for fp in sorted(needed):
        for croot in (root / "corpus", root / "data/corpus", root):
            if (croot / fp).is_file():
                corpus[fp] = (croot / fp).read_text(encoding="utf-8", errors="replace")
                break
    return corpus, tests


def download_privacyqa(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> tuple[dict[str, str], list[dict[str, Any]]]:
    target = Path(cache_dir)
    if (target / "benchmarks/privacy_qa.json").is_file():
        return load_privacyqa_from_dir(target)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="awinml/legalbench-rag",
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=["benchmarks/privacy_qa.json", "corpus/privacy_qa/*"],
    )
    return load_privacyqa_from_dir(target)


def align_chunk_to_raw_text(chunk_text: str, raw_text: str, cursor: int = 0) -> tuple[int, int, int]:
    """Locate (char_start, char_end, next_cursor) of chunk_text inside raw_text."""
    if not chunk_text or not raw_text:
        return 0, 0, cursor
    idx = raw_text.find(chunk_text, cursor)
    if idx == -1:
        idx = raw_text.find(chunk_text)
    if idx == -1:
        first_line = next((ln.strip() for ln in chunk_text.splitlines() if len(ln.strip()) >= 15), "")
        idx = raw_text.find(first_line, cursor) if first_line else -1
    if idx == -1:
        anchor = " ".join(chunk_text.split())[:40]
        idx = raw_text.find(anchor) if anchor else -1
    if idx >= 0:
        return idx, min(len(raw_text), idx + len(chunk_text)), max(cursor, idx + 1)
    return 0, min(len(raw_text), len(chunk_text)), cursor


def evaluate_privacyqa(
    corpus: dict[str, str],
    queries: Sequence[dict[str, Any]],
    embeddings: Embeddings | None = None,
    top_k: int = 8,
    limit: int | None = None,
    is_fixture: bool = False,
    embeddings_label: str = "auto",
) -> dict[str, Any]:
    chunker = LegalChunker(ChunkingConfig(max_tokens=220, overlap_tokens=30))
    docs = []
    for fp, raw_text in sorted(corpus.items()):
        fp_norm = fp.replace("\\", "/")
        doc_name = Path(fp_norm).stem
        doc_id = f"legalbench/{slug(doc_name)}"
        loaded = load_markdown_string(raw_text, source=fp_norm)
        chunks, _ = chunker.chunk_with_stats(loaded.sections, doc_id=doc_id)
        doc_meta = build_fast_metadata(loaded, doc_id=doc_id, num_chunks=len(chunks), company="LegalBench-PrivacyQA", doc_name=doc_name, version="v1", is_latest=True)
        cursor = 0
        for ch in chunks:
            cs, ce, cursor = align_chunk_to_raw_text(ch.text, raw_text, cursor=cursor)
            ch.char_start, ch.char_end = cs, ce
            d = ch.to_document(doc_meta)
            d.metadata.update({"file_path": fp_norm, "char_start": cs, "char_end": ce})
            docs.append(d)

    selected = list(queries[:limit]) if (limit and limit > 0) else list(queries)
    per_query: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        store = ToSStore(storage_dir=tmp, embeddings=embeddings)
        store.add_documents(docs)
        retriever = RetrieverAgent(store=store, embeddings=embeddings)
        meta_by_id = {cid: {k: d.metadata.get(k, 0 if k != "file_path" else "") for k in ("file_path", "char_start", "char_end")} for cid, d in store.chunks.items()}

        for q_item in selected:
            gold = []
            for sn in q_item.get("snippets", []):
                fp = str(sn.get("file_path", "")).replace("\\", "/")
                s, e = (int(sn["span"][0]), int(sn["span"][1])) if "span" in sn else (int(sn.get("character_start", 0)), int(sn.get("character_end", 0)))
                if fp and e > s:
                    gold.append({"file_path": fp, "char_start": s, "char_end": e})
            if not gold:
                continue
            hits = retriever.search(str(q_item.get("query", "")), k=top_k, mode="all", min_score=-1)
            ret = [meta_by_id[h["chunk_id"]] for h in hits if h["chunk_id"] in meta_by_id]
            matcher = lambda item, _: chunk_span_matches_gold(item, gold)
            per_query.append({
                "query": str(q_item.get("query", "")),
                "span_precision_at_4": round(span_precision_at_k(ret, gold, 4), 4),
                "span_recall_at_4": round(span_recall_at_k(ret, gold, 4), 4),
                "span_recall_at_8": round(span_recall_at_k(ret, gold, 8), 4),
                "mrr": round(mrr(ret, ["gold"], matcher=matcher), 4),
                "ndcg_at_5": round(ndcg_at_k(ret, ["gold"], k=5, matcher=matcher), 4),
            })

    avg = lambda k: round(sum(r[k] for r in per_query) / len(per_query), 4) if per_query else 0.0
    return {
        "benchmark": "LegalBench-RAG-mini (PrivacyQA)",
        "num_documents": len(corpus), "num_chunks": len(docs), "num_queries": len(per_query),
        "is_fixture": is_fixture, "embeddings": embeddings_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": {k: avg(k) for k in ("span_precision_at_4", "span_recall_at_4", "span_recall_at_8", "mrr", "ndcg_at_5")},
        "published_baselines": PUBLISHED_BASELINES,
        "per_query": per_query,
    }


def write_legalbench_markdown(report: dict[str, Any], path: Path) -> None:
    m = report["metrics"]
    lines = [
        "# LegalBench-RAG-mini (PrivacyQA) Comparison", "",
        f"- **Documents:** {report['num_documents']} | **Chunks:** {report['num_chunks']} | **Queries:** {report['num_queries']}",
        f"- **Embeddings:** `{report['embeddings']}` | **Fixture mode:** `{report['is_fixture']}`", "",
        "| System / Subset | Precision@4 | Recall@4 | Recall@8 | MRR | nDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, b in PUBLISHED_BASELINES.items():
        lines.append(f"| Published Baseline — {name} | {b['precision_at_4']*100:.2f}% | {b['recall_at_4']*100:.2f}% | {b['recall_at_8']*100:.2f}% | — | — |")
    lines.append(f"| **Compliance RAG RetrieverAgent (PrivacyQA)** | **{m['span_precision_at_4']*100:.2f}%** | **{m['span_recall_at_4']*100:.2f}%** | **{m['span_recall_at_8']*100:.2f}%** | {m['mrr']:.3f} | {m['ndcg_at_5']:.3f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_project_env()
    p = argparse.ArgumentParser(description="Evaluate RetrieverAgent on LegalBench-RAG PrivacyQA")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--cache-dir", default=str(data_directory() / "external" / "legalbench_rag"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--embeddings", choices=["auto", "hash"], default="auto")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    p.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD))
    args = p.parse_args()

    if args.fixture:
        corpus, queries = make_synthetic_privacyqa_fixture()
    elif args.data_dir:
        corpus, queries = load_privacyqa_from_dir(args.data_dir)
    else:
        corpus, queries = download_privacyqa(args.cache_dir)

    emb = _HashEmbeddings() if args.embeddings == "hash" else get_embeddings()
    start = time.perf_counter()
    report = evaluate_privacyqa(corpus, queries, embeddings=emb, limit=args.limit, is_fixture=args.fixture, embeddings_label=model_label(emb))
    report.update({"elapsed_s": round(time.perf_counter() - start, 3), **embedding_usage(emb)})

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_legalbench_markdown(report, Path(args.output_md))
    m = report["metrics"]
    print(f"PrivacyQA ({report['num_queries']} queries): P@4={m['span_precision_at_4']*100:.2f}% R@4={m['span_recall_at_4']*100:.2f}% R@8={m['span_recall_at_8']*100:.2f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        detail = provider_error_detail(exc)
        if detail:
            raise SystemExit(detail) from None
        raise
