"""Versioned OpenTermsArchive (pga-versions) git corpus builder + section diff tracker."""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from compliance_rag.data_agent.chunker import chunk_document
from compliance_rag.data_agent.embedding import keyword_search, to_documents
from compliance_rag.data_agent.file_converter import load_markdown_string
from compliance_rag.data_agent.metadata import MetadataAgent, build_document_metadata
from compliance_rag.data_agent.schemas import Chunk, DocumentMetadata, DocumentMetadataLLM, slug

log = logging.getLogger(__name__)

SKIP_SUBJECTS = ("Apply technical", "Refilter")
DOC_TYPES = {
    "Terms of Service": "terms_of_service",
    "Privacy Policy": "privacy_policy",
    "Community Guidelines": "community_guidelines",
}
LLM_FIELDS = ("summary", "keywords", "questions", "content_type", "context")


@dataclass
class Version:
    commit: str
    date: str
    subject: str
    text: str | None = None


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def list_documents(repo: Path, services: list[str] | None, types: list[str] | None) -> list[str]:
    paths = [
        p
        for p in git(repo, "ls-tree", "-r", "--name-only", "-z", "HEAD").split("\0")
        if p.endswith(".md") and p.count("/") == 1
    ]
    if services:
        wanted = {s.lower() for s in services}
        paths = [p for p in paths if p.split("/")[0].lower() in wanted]
    if types:
        wanted = {t.lower() for t in types}
        paths = [p for p in paths if Path(p).stem.lower() in wanted]
    return sorted(paths)


def list_versions(repo: Path, path: str) -> list[Version]:
    out = git(repo, "log", "--format=%H%x1f%aI%x1f%s", "--", path)
    versions: list[Version] = []
    for line in out.splitlines():
        commit, date, subject = line.split("\x1f", 2)
        if not subject.startswith(SKIP_SUBJECTS):
            versions.append(Version(commit, date[:10], subject))
    return versions[::-1]


def read_text(repo: Path, v: Version, path: str) -> str:
    if v.text is None:
        v.text = git(repo, "show", f"{v.commit}:{path}")
    return v.text


def select_versions(
    repo: Path,
    path: str,
    since: str | None,
    until: str | None,
    last_n: int | None,
) -> list[tuple[Version, str | None]]:
    history = list_versions(repo, path)
    in_range = [
        i
        for i, v in enumerate(history)
        if (not since or v.date >= since) and (not until or v.date <= until)
    ]
    if not in_range:
        return []

    kept: list[int] = []
    for i in reversed(in_range):
        if kept and read_text(repo, history[i], path) == read_text(repo, history[kept[-1]], path):
            kept[-1] = i
            continue
        if last_n and len(kept) == last_n:
            break
        kept.append(i)

    result: list[tuple[Version, str | None]] = []
    for i in reversed(kept):
        valid_until = None
        for later in history[i + 1 :]:
            if read_text(repo, later, path) != read_text(repo, history[i], path):
                valid_until = later.date
                break
        result.append((history[i], valid_until))
    return result


_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_NUM_RE = re.compile(r"(^|> )(?:\d{1,3}(?:\.\d{1,3})*[.)]?\s+)")


def normalize(text: str) -> str:
    text = _LINK_RE.sub(r"\1", text)
    text = re.sub(r"[*_#>`]+", "", text)
    return re.sub(r"\s+", "", text)


def section_map(chunks: list[Chunk]) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    for c in chunks:
        sections.setdefault(" > ".join(c.heading_path), []).append(c.text)
    return {k: normalize(" ".join(v)) for k, v in sections.items()}


def strip_numbers(key: str) -> str:
    return _NUM_RE.sub(r"\1", key)


def mark_changes(chunks: list[Chunk], previous: dict[str, str] | None) -> list[str]:
    """Label each chunk change_status ('first'|'unchanged'|'changed'|'renumbered'|'added')."""
    current = section_map(chunks)
    if previous is None:
        for c in chunks:
            c.change_status = "first"
        return []

    prev_by_title = {strip_numbers(k): k for k in previous}
    previous_text = "".join(previous.values())
    status: dict[str, str] = {}
    matched: set[str] = set()
    for key, text in current.items():
        old_key = key if key in previous else prev_by_title.get(strip_numbers(key))
        if old_key is not None:
            matched.add(old_key)
            if previous[old_key] != text:
                status[key] = "changed"
            else:
                status[key] = "unchanged" if old_key == key else "renumbered"
        else:
            status[key] = "unchanged" if text and text in previous_text else "added"
    for c in chunks:
        c.change_status = status[" > ".join(c.heading_path)]

    current_text = "".join(current.values())
    return sorted(k for k in set(previous) - matched if previous[k] not in current_text)


def reuse_llm_fields(out_file: Path, content_hash: str, chunks: list[Chunk]) -> DocumentMetadataLLM | None:
    if not out_file.exists():
        return None
    old = json.loads(out_file.read_text(encoding="utf-8"))
    if old["document"]["content_hash"] != content_hash or not old["document"].get("summary"):
        return None
    by_index = {c["chunk_index"]: c for c in old["chunks"]}
    for c in chunks:
        for field in LLM_FIELDS:
            setattr(c, field, by_index.get(c.chunk_index, {}).get(field, getattr(c, field)))
    d = old["document"]
    return DocumentMetadataLLM(title=d["title"], doc_type=d["doc_type"], language=d["language"], summary=d["summary"])


def process_document(
    repo: Path,
    path: str,
    versions: list[tuple[Version, str | None]],
    agent: MetadataAgent | None,
    out_dir: Path | None = None,
) -> list[tuple[DocumentMetadata, list[Chunk]]]:
    service, doc_type_name = path.split("/")[0], Path(path).stem
    document_key = f"{slug(service)}/{slug(doc_type_name)}"
    title = f"{service} {doc_type_name}"

    results: list[tuple[DocumentMetadata, list[Chunk]]] = []
    previous_sections: dict[str, str] | None = None
    previous_doc_id: str | None = None
    for v, valid_until in versions:
        ver_label = f"{v.date}_{v.commit[:7]}"
        doc_id = f"{document_key}@{ver_label}"
        loaded = load_markdown_string(read_text(repo, v, path), source=f"pga-versions/{path}@{v.commit[:7]}")
        chunks = chunk_document(loaded.sections, doc_id)
        removed = mark_changes(chunks, previous_sections)

        out_file = (out_dir / document_key / f"{ver_label}.json") if out_dir else None
        llm_meta = reuse_llm_fields(out_file, loaded.content_hash, chunks) if out_file else None
        if llm_meta is None and agent is not None:
            llm_meta = agent.document_metadata(loaded)
            agent.enrich_chunks(chunks, llm_meta)
        if llm_meta is None:
            llm_meta = DocumentMetadataLLM(
                title=title,
                doc_type=DOC_TYPES.get(doc_type_name, "policy"),  # type: ignore[arg-type]
                language="en",
                summary="",
            )
        llm_meta = llm_meta.model_copy(
            update={"title": title, "doc_type": DOC_TYPES.get(doc_type_name, llm_meta.doc_type)}
        )

        meta = build_document_metadata(
            loaded, llm_meta, doc_id, len(chunks),
            company=service, doc_name=doc_type_name, version=ver_label, is_latest=(valid_until is None),
        ).model_copy(
            update=dict(
                document_key=document_key,
                service=service,
                document_type=doc_type_name,
                version_date=v.date,
                valid_until=valid_until,
                commit=v.commit,
                is_latest=(valid_until is None),
                previous_doc_id=previous_doc_id,
                removed_sections=removed,
            )
        )
        if out_file is not None:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                json.dumps(
                    {"document": meta.model_dump(), "chunks": [c.model_dump() for c in chunks]},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        results.append((meta, chunks))
        previous_sections, previous_doc_id = section_map(chunks), doc_id
    return results


def ingest_ota_repo(
    repo_path: str | Path,
    services: list[str] | None = None,
    versions_per_doc: int = 2,
    metadata_agent: MetadataAgent | None = None,
) -> list[Document]:
    """Convenience loader returning LangChain Documents from a pga-versions git clone."""
    repo = Path(repo_path)
    git(repo, "rev-parse", "HEAD")
    paths = list_documents(repo, services=services, types=None)
    all_docs: list[Document] = []
    for rel_path in paths:
        versions = select_versions(repo, rel_path, since=None, until=None, last_n=versions_per_doc or None)
        if not versions:
            continue
        for meta, chunks in process_document(repo, rel_path, versions, agent=metadata_agent, out_dir=None):
            all_docs.extend(to_documents(chunks, meta))
    return all_docs


def main() -> None:
    p = argparse.ArgumentParser(description="OpenTermsArchive (pga-versions) -> versioned chunks")
    p.add_argument("repo", help="Path to a git clone of OpenTermsArchive/pga-versions")
    p.add_argument("--services", nargs="*", help="e.g. Bluesky Reddit YouTube")
    p.add_argument("--types", nargs="*", help='e.g. "Terms of Service" "Community Guidelines"')
    p.add_argument("--since", help="Earliest version date YYYY-MM-DD")
    p.add_argument("--until", help="Latest version date YYYY-MM-DD")
    p.add_argument("--versions", type=int, default=3, help="Newest N distinct versions per document (0 = all)")
    p.add_argument("--out", default="corpus_out")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--enrich-llm", action="store_true", help="Enrich metadata with local Qwen LLM")
    p.add_argument("--search", help="BM25 query over built corpus")
    p.add_argument("--latest-only", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    repo, out_dir = Path(args.repo.strip().strip("\"'")), Path(args.out)
    git(repo, "rev-parse", "HEAD")
    paths = list_documents(repo, args.services, args.types)
    if not paths:
        raise SystemExit("No documents matched --services/--types")

    plan = []
    for path in paths:
        versions = select_versions(repo, path, args.since, args.until, args.versions or None)
        plan.append((path, versions))
        print(f"{path}: {len(versions)} version(s)")
    if args.dry_run:
        return

    agent = MetadataAgent() if args.enrich_llm else None
    all_docs: list[Document] = []
    manifest = []
    for path, versions in plan:
        for meta, chunks in process_document(repo, path, versions, agent, out_dir):
            manifest.append(
                {k: getattr(meta, k) for k in ("doc_id", "document_key", "service", "document_type", "version_date", "valid_until", "is_latest", "num_chunks", "previous_doc_id")}
            )
            all_docs += to_documents(chunks, meta)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps({"id": d.id, "page_content": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_docs)} chunks to {out_dir / 'chunks.jsonl'}")

    if args.search:
        docs = [d for d in all_docs if d.metadata["is_latest"]] if args.latest_only else all_docs
        for rank, d in enumerate(keyword_search(docs, args.search, k=5), 1):
            m = d.metadata
            print(f"  {rank}. {m['company']} — {m['document']} ({m['version']}) | {m['clause']}")


if __name__ == "__main__":
    main()
