"""Evaluation metrics for Compliance RAG (all scalar metrics clamped to [0.0, 1.0])."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from compliance_rag.llm import provider_error_detail, extract_json, strip_thinking

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "not", "you", "your",
        "our", "have", "has", "will", "can", "all", "any", "but", "into", "was", "were",
        "been", "what", "when", "where", "which", "who", "how", "что", "как", "для", "или",
        "при", "его", "она", "они", "это", "эти", "этих", "все", "всех", "быть", "может",
        "могут", "если", "так", "также", "только", "либо", "после", "перед", "между",
        "через", "по", "не", "на", "из", "от", "до", "за", "об", "о", "в", "с", "к", "у",
        "и", "а", "но", "то", "же", "ли", "бы", "да", "нет",
    }
)
_VERSION_TAG_RE = re.compile(r"\b(R1|R2|Y1|Y2)\b", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
_STRUCTURED_CITE_RE = re.compile(
    r"\(([^()]{3,90}?(?:\b(?:version|версия|редакция|rule|clause|section|пункт|правило|раздел)\b|\b(?:R1|R2|Y1|Y2)\b)[^()]*?)\)",
    re.IGNORECASE,
)
_CHANGE_RE = re.compile(
    r"(изменил\w*|изменени\w*|удал[её]н\w*|по сравнению с|в новой редакции|"
    r"между\s+\w+\s+и\s+\w+|сохранил\w*\s+(?:ли|ся|ись|ось)|убрал\w*|"
    r"changed?|removed?|deleted?|between\s+\w+\s+and\s+\w+|compared\s+to|previous\s+(?:version|edition))",
    re.IGNORECASE,
)
_ABSTAIN_RE = re.compile(
    r"(недостаточно\s+данн\w*|недостаточно\s+информаци\w*|нет\s+информаци\w*|"
    r"не\s+указан\w*|не\s+содержит\w*|не\s+установлен\w*|отсутствует|не\s+определ\w*|"
    r"не\s+предусмотрен\w*|в\s+(?:базе|документе|материалах)\s+нет|нужно\s+уточнить|"
    r"уточните|пожалуйста,\s*уточните|not\s+specified|not\s+mentioned|"
    r"not\s+in\s+the\s+(?:context|document|excerpt)|insufficient\s+(?:data|information|evidence)|"
    r"no\s+information|cannot\s+determine|please\s+clarify|need(?:s)?\s+clarification)",
    re.IGNORECASE,
)
_TOPIC_HEADINGS: dict[str, tuple[str, ...]] = {
    "enforcement": ("enforcement",),
    "harassment": ("harassment",),
    "spam": ("spam",),
    "disruption": ("disruptive behaviors", "disruption"),
    "privacy": ("personal information", "privacy"),
    "impersonation": ("impersonation",),
    "site": ("normal use, apps, bots", "normal use", "rules > rule 8"),
    "elections": ("election integrity", "elections misinformation"),
}
ISAACUS_ERROR_TAXONOMY: dict[str, str] = {
    "Retrieval Failure": "Missed required clause/version in top-k or retrieved stale version for current-policy query.",
    "Reasoning / Conflict Failure": "Chunks retrieved, but version diff, condition, or ambiguity was missed.",
    "Hallucination / Citation Error": "Unsupported claim or citation that does not support the attached claim.",
    "False Refusal / Missed Abstention": "Refused an answerable question or answered an unanswerable question.",
}

_FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 'Decompose the Answer into atomic claims and verify each against Context. Answers in Russian accurately translating English policy clauses are supported. Return JSON: {{"claims": [{{"claim": "...", "supported": true|false}}]}}'),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
])
_CITATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 'Verify whether the excerpt supports the claim. Answers in Russian accurately translating English policy clauses are supported. Return JSON: {{"supported": true|false, "reason": "short"}}'),
    ("human", "Claim: {claim}\n\nCited excerpt:\n{excerpt}"),
])
_BATCH_CITATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 'For each numbered (claim, excerpt) pair, verify whether the excerpt supports the claim. Answers in Russian accurately translating English policy clauses are supported. Return JSON: {{"supported": [true, false, ...]}} with exact length equal to the number of pairs.'),
    ("human", "{pairs}"),
])
_UNIFIED_JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Evaluate the Answer using Context, Reference, and numbered citation pairs.\n"
        "Answers in Russian accurately translating English policy clauses are supported.\n"
        "Return ONLY valid JSON:\n"
        '{{"claims": [{{"claim": "...", "supported": true|false}}], '
        '"citations_supported": [true|false, ...], "correctness": 0.0}}',
    ),
    (
        "human",
        "Context:\n{context}\n\nReference:\n{reference}\n\nAnswer:\n{answer}\n\nCitation pairs:\n{pairs}",
    ),
])
_CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 'Score semantic equivalence in [0, 1]. Return JSON: {{"score": 0.0, "reason": "short"}}'),
    ("human", "Reference:\n{reference}\n\nPredicted:\n{prediction}"),
])


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]{2,}", (text or "").lower())


def _cos_vec(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def _cos_lex(a: str, b: str) -> float:
    ca, cb = Counter(_tokens(a)), Counter(_tokens(b))
    na, nb = math.sqrt(sum(v * v for v in ca.values())), math.sqrt(sum(v * v for v in cb.values()))
    return _clamp01(sum(ca[t] * cb[t] for t in set(ca) & set(cb)) / (na * nb)) if na and nb else 0.0


def _overlap(claim: str, context: str) -> float:
    ctoks = [t for t in _tokens(claim) if t not in _STOPWORDS]
    if not ctoks:
        return 1.0
    cset = set(_tokens(context))
    stems = {t[:4] for t in cset if len(t) >= 4}
    hits = sum(1 for t in ctoks if t in cset or (len(t) >= 4 and t[:4] in stems))
    return _clamp01(hits / len(ctoks))


def _prf1(tp: int, fp: int, fn: int, tn: int = 0) -> dict[str, float]:
    p = _clamp01(tp / (tp + fp)) if (tp + fp) else 0.0
    r = _clamp01(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = _clamp01(2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn)}


def _embedding_supported(claim: str, context: str, embeddings: Embeddings, threshold: float = 0.50) -> bool:
    try:
        segs = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", context or "") if len(s.strip()) >= 15]
        candidates = segs[:12] if segs else [context]
        vecs = embeddings.embed_documents([claim, *candidates])
        claim_vec = vecs[0]
        return any(_cos_vec(claim_vec, cv) >= threshold for cv in vecs[1:])
    except Exception as exc:
        if provider_error_detail(exc):
            raise
        return False


def _judge_json(prompt: ChatPromptTemplate, llm: BaseChatModel, payload: dict[str, str]) -> dict[str, Any]:
    target = llm.bind(format="json") if hasattr(llm, "format") else llm
    msg = (prompt | target).invoke(payload)
    raw = msg.content if isinstance(msg.content, str) else str(msg.content)
    return extract_json(raw) or {}


def normalize_version_tag(version: str) -> str:
    """Extract canonical snapshot tag (R1, R2, Y1, Y2) from a version string."""
    if not version:
        return ""
    m = _VERSION_TAG_RE.search(version)
    if m:
        return m.group(1).upper()
    low = version.lower()
    for sha, tag in (("aadf0e1", "R1"), ("735fc4b", "R2"), ("d6ddd00", "Y1"), ("30e6af9", "Y2")):
        if sha in low:
            return tag
    return version.strip().upper()


def hit_matches_evidence_id(hit: dict[str, Any], ev_id: str, relaxed: bool = False) -> bool:
    """Match chunk against evidence_id (exact: doc+version+section; relaxed: doc+version)."""
    if not hit or not ev_id:
        return False
    if hit.get("chunk_id") == ev_id:
        return True
    tag, topic = (ev_id.split("_", 1)[0].upper(), ev_id.split("_", 1)[1].lower()) if "_" in ev_id else (ev_id.upper(), "")
    hit_tag = normalize_version_tag(str(hit.get("version", "")))
    if tag and hit_tag != tag:
        return False
    scope = f"{hit.get('company', '')} {hit.get('document', '')}".lower()
    if scope.strip() and ((tag.startswith("R") and "reddit" not in scope) or (tag.startswith("Y") and "youtube" not in scope)):
        return False
    if relaxed or not topic:
        return True
    raw_hp = hit.get("heading_path", "")
    hp = (" > ".join(str(x) for x in raw_hp) if isinstance(raw_hp, list) else str(raw_hp)).lower()
    clause = str(hit.get("clause", "")).lower().strip()
    if topic in ("rule2", "rule3", "rule5", "rule6", "rule8"):
        rule_num = topic.replace("rule", "rule ")
        return "clarification" not in hp and (rule_num in hp or clause == rule_num)
    if topic == "site":
        if hit_tag == "R2":
            return "normal use, apps, bots" in hp or "ai agents" in hp
        return "rules > rule 8" in hp or "normal use" in hp or (clause == "rule 8" and "clarification" not in hp)
    return any(pat in hp or pat in clause for pat in _TOPIC_HEADINGS.get(topic, (topic,)))


def _match_all(items: Sequence[Any], rel_ids: Sequence[str], matcher: Callable[[Any, str], bool] | None) -> list[set[str]]:
    rel = set(rel_ids)
    out: list[set[str]] = []
    for item in items:
        if matcher is not None:
            out.append({r for r in rel if matcher(item, r)})
        elif isinstance(item, dict):
            out.append({r for r in rel if hit_matches_evidence_id(item, r)})
        else:
            out.append({str(item)} if str(item) in rel else set())
    return out


def precision_at_k(retrieved: Sequence[Any], relevant_ids: Sequence[str], k: int, matcher: Callable[[Any, str], bool] | None = None) -> float:
    """Precision@k = (# relevant items in top-k) / k."""
    if k <= 0 or not retrieved or not relevant_ids:
        return 0.0
    return _clamp01(sum(1 for m in _match_all(retrieved[:k], relevant_ids, matcher) if m) / k)


def recall_at_k(retrieved: Sequence[Any], relevant_ids: Sequence[str], k: int, matcher: Callable[[Any, str], bool] | None = None) -> float:
    """Recall@k = (# distinct relevant IDs in top-k) / |relevant_ids|."""
    if k <= 0 or not relevant_ids:
        return 0.0
    found: set[str] = set().union(*_match_all(retrieved[:k], relevant_ids, matcher)) if retrieved else set()
    return _clamp01(len(found) / len(set(relevant_ids)))


def mrr(retrieved: Sequence[Any], relevant_ids: Sequence[str], matcher: Callable[[Any, str], bool] | None = None) -> float:
    """MRR = 1 / rank of first relevant hit, else 0.0."""
    if not retrieved or not relevant_ids:
        return 0.0
    for rank, m in enumerate(_match_all(retrieved, relevant_ids, matcher), start=1):
        if m:
            return _clamp01(1.0 / rank)
    return 0.0


def ndcg_at_k(retrieved: Sequence[Any], relevant_ids: Sequence[str], k: int = 5, matcher: Callable[[Any, str], bool] | None = None) -> float:
    """nDCG@k = DCG@k / IDCG@k (binary relevance, counted once per distinct ground-truth ID)."""
    if k <= 0 or not relevant_ids or not retrieved:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, m in enumerate(_match_all(retrieved[:k], relevant_ids, matcher), start=1):
        if m - seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.update(m)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(k, len(set(relevant_ids))) + 1))
    return _clamp01(dcg / idcg) if idcg else 0.0


def _merge_intervals(ivs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    vals = sorted((int(s), int(e)) for s, e in ivs if int(e) > int(s))
    if not vals:
        return []
    merged = [vals[0]]
    for s, e in vals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _spans_by_file(spans: Sequence[dict[str, Any]]) -> dict[str, list[tuple[int, int]]]:
    grouped: dict[str, list[tuple[int, int]]] = {}
    for sp in spans:
        fp = str(sp.get("file_path") or sp.get("source") or sp.get("document") or "").replace("\\", "/")
        if isinstance(sp.get("span"), (list, tuple)) and len(sp["span"]) == 2:
            s, e = int(sp["span"][0]), int(sp["span"][1])
        elif sp.get("char_start") is not None and sp.get("char_end") is not None:
            s, e = int(sp["char_start"]), int(sp["char_end"])
        else:
            continue
        if e > s:
            grouped.setdefault(fp, []).append((s, e))
    return {fp: _merge_intervals(ivs) for fp, ivs in grouped.items()}


def _span_overlap(ret: dict[str, list[tuple[int, int]]], gold: dict[str, list[tuple[int, int]]]) -> int:
    total = 0
    for fp, ra in ret.items():
        gb = gold.get(fp, [])
        i = j = 0
        while i < len(ra) and j < len(gb):
            lo, hi = max(ra[i][0], gb[j][0]), min(ra[i][1], gb[j][1])
            if hi > lo:
                total += hi - lo
            if ra[i][1] < gb[j][1]:
                i += 1
            else:
                j += 1
    return total


def span_precision_at_k(retrieved_spans: Sequence[dict[str, Any]], gold_spans: Sequence[dict[str, Any]], k: int) -> float:
    """Character-level Precision@k = |merged(ret[:k]) ∩ merged(gold)| / |merged(ret[:k])|."""
    if k <= 0 or not retrieved_spans or not gold_spans:
        return 0.0
    ret, gold = _spans_by_file(retrieved_spans[:k]), _spans_by_file(gold_spans)
    denom = sum(e - s for ivs in ret.values() for s, e in ivs)
    return _clamp01(_span_overlap(ret, gold) / denom) if denom else 0.0


def span_recall_at_k(retrieved_spans: Sequence[dict[str, Any]], gold_spans: Sequence[dict[str, Any]], k: int) -> float:
    """Character-level Recall@k = |merged(ret[:k]) ∩ merged(gold)| / |merged(gold)|."""
    if k <= 0 or not retrieved_spans or not gold_spans:
        return 0.0
    ret, gold = _spans_by_file(retrieved_spans[:k]), _spans_by_file(gold_spans)
    denom = sum(e - s for ivs in gold.values() for s, e in ivs)
    return _clamp01(_span_overlap(ret, gold) / denom) if denom else 0.0


def chunk_span_matches_gold(retrieved_span: dict[str, Any], gold_spans: Sequence[dict[str, Any]]) -> bool:
    """True if retrieved chunk overlaps any gold span in the same file."""
    return span_precision_at_k([retrieved_span], gold_spans, k=1) > 0.0


def version_routing_accuracy(retrieved: Sequence[dict[str, Any]], expect_current_only: bool = True) -> float:
    """Fraction of retrieved chunks with is_current/is_latest == True."""
    if not retrieved:
        return 0.0
    if not expect_current_only:
        return 1.0
    return _clamp01(sum(1 for h in retrieved if h.get("is_current", h.get("is_latest", True))) / len(retrieved))


def parse_citations(answer: str, sources: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Parse numeric bracket citations ([1], [1, 2], [1-3]) and textual (version R2, Rule 5) citations."""
    cites: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    srcs = list(sources or [])

    for m in _BRACKET_CITE_RE.finditer(answer or ""):
        for tok in re.split(r"[,;]", m.group(1)):
            tok = tok.strip()
            if re.match(r"^\d+\s*[–-]\s*\d+$", tok):
                a, b = map(int, re.split(r"[–-]", tok))
                indices = list(range(a, b + 1))
            elif tok.isdigit():
                indices = [int(tok)]
            else:
                continue
            for idx in indices:
                if ("idx", idx) in seen:
                    continue
                seen.add(("idx", idx))
                src = srcs[idx - 1] if 1 <= idx <= len(srcs) else {}
                cites.append({
                    "raw": f"[{idx}]", "ref_index": idx, "valid_index": 1 <= idx <= len(srcs),
                    "company": src.get("company", ""), "document": src.get("document", ""),
                    "version": src.get("version", ""), "clause": src.get("clause", ""),
                    "heading_path": src.get("heading_path", ""),
                    "is_latest": src.get("is_current", src.get("is_latest", True)) if src else None,
                    "text": src.get("text", ""), "source": src or None,
                })

    if not cites:
        for m in _STRUCTURED_CITE_RE.finditer(answer or ""):
            body = m.group(1)
            if len(body) > 90:
                continue
            tag = normalize_version_tag(body)
            cm = re.search(r"(?:clause|rule|section|пункт|правило|раздел)\s*[:#]?\s*([A-Za-zА-Яа-я0-9. ]+?)(?:[,;)|]|$)", body, re.IGNORECASE)
            clause = cm.group(1).strip() if cm else ""
            if not tag or ("txt", tag, clause.lower()) in seen:
                continue
            seen.add(("txt", tag, clause.lower()))
            cites.append({
                "raw": m.group(0), "ref_index": None, "valid_index": True,
                "company": "Reddit" if tag.startswith("R") else ("YouTube" if tag.startswith("Y") else ""),
                "document": body.split(",")[0].strip(), "version": tag, "clause": clause,
                "heading_path": clause, "is_latest": tag in ("R2", "Y2") if tag in ("R1", "R2", "Y1", "Y2") else None,
                "text": "", "source": None,
            })
    return cites


def citation_accuracy(answer: str, sources: Sequence[dict[str, Any]], required_evidence_ids: Sequence[str]) -> dict[str, float]:
    """Return {'exact': doc+version+section match rate, 'relaxed': doc+version match rate}."""
    cites = parse_citations(answer, sources)
    if not required_evidence_ids:
        val = 1.0 if not cites else 0.0
        return {"exact": val, "relaxed": val}
    if not cites:
        return {"exact": 0.0, "relaxed": 0.0}
    valid = [c.get("source") or c for c in cites if c.get("valid_index")]
    exact = sum(1 for cand in valid if any(hit_matches_evidence_id(cand, e, False) for e in required_evidence_ids))
    relaxed = sum(1 for cand in valid if any(hit_matches_evidence_id(cand, e, True) for e in required_evidence_ids))
    return {"exact": _clamp01(exact / len(cites)), "relaxed": _clamp01(relaxed / len(cites))}


def citation_recall(answer: str, sources: Sequence[dict[str, Any]], required_evidence_ids: Sequence[str], relaxed: bool = False) -> float:
    """Fraction of required ground-truth evidence IDs cited in answer."""
    if not required_evidence_ids:
        return 1.0
    cites = parse_citations(answer, sources)
    found = {
        e for c in cites if c.get("valid_index")
        for e in required_evidence_ids
        if hit_matches_evidence_id(c.get("source") or c, e, relaxed=relaxed)
    }
    return _clamp01(len(found) / len(set(required_evidence_ids)))


def _extract_citation_pairs(answer: str, sources: Sequence[dict[str, Any]]) -> tuple[int, list[tuple[str, str]]]:
    total = 0
    valid_pairs: list[tuple[str, str]] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", (answer or "").strip()):
        cites = parse_citations(sent, sources)
        if not cites:
            continue
        claim = _BRACKET_CITE_RE.sub("", sent).strip(" .,:;")
        for cite in cites:
            total += 1
            excerpt = str(cite.get("text") or "")
            if cite.get("valid_index") and excerpt:
                valid_pairs.append((claim, excerpt))
    return total, valid_pairs


def citation_precision(
    answer: str,
    sources: Sequence[dict[str, Any]],
    llm: BaseChatModel | None = None,
    overlap_threshold: float = 0.25,
    embeddings: Embeddings | None = None,
) -> float:
    """Fraction of inline citation links supporting their attached claim."""
    total, valid_pairs = _extract_citation_pairs(answer, sources)
    if not total or not valid_pairs:
        return 0.0

    def _fallback(claim: str, excerpt: str) -> bool:
        if embeddings is not None:
            return _embedding_supported(claim, excerpt, embeddings)
        return _overlap(claim, excerpt) >= overlap_threshold

    if llm is None:
        return _clamp01(sum(1 for c, e in valid_pairs if _fallback(c, e)) / total)

    if len(valid_pairs) == 1:
        claim, excerpt = valid_pairs[0]
        try:
            ok = bool(_judge_json(_CITATION_PROMPT, llm, {"claim": claim, "excerpt": excerpt}).get("supported"))
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            ok = _fallback(claim, excerpt)
        return _clamp01(int(ok) / total)

    formatted = "\n\n".join(f"[{i}] Claim: {c}\nExcerpt: {e}" for i, (c, e) in enumerate(valid_pairs, 1))
    try:
        raw_val = _judge_json(_BATCH_CITATION_PROMPT, llm, {"pairs": formatted}).get("supported")
        if isinstance(raw_val, list) and len(raw_val) == len(valid_pairs):
            return _clamp01(sum(1 for x in raw_val if bool(x)) / total)
        if isinstance(raw_val, bool):
            results = [raw_val]
            for claim, excerpt in valid_pairs[1:]:
                try:
                    results.append(bool(_judge_json(_CITATION_PROMPT, llm, {"claim": claim, "excerpt": excerpt}).get("supported")))
                except Exception as exc:
                    if provider_error_detail(exc):
                        raise
                    results.append(_fallback(claim, excerpt))
            return _clamp01(sum(1 for x in results if x) / total)
    except Exception as exc:
        if provider_error_detail(exc):
            raise
        pass
    return _clamp01(sum(1 for c, e in valid_pairs if _fallback(c, e)) / total)


def stale_citation_rate(answer: str, sources: Sequence[dict[str, Any]], expect_current_only: bool = True) -> float:
    """Fraction of valid citations pointing to outdated versions when current-only was expected."""
    if not expect_current_only:
        return 0.0
    valid = [c for c in parse_citations(answer, sources) if c.get("valid_index") and c.get("is_latest") is not None]
    return _clamp01(sum(1 for c in valid if not c["is_latest"]) / len(valid)) if valid else 0.0


def decompose_claims(answer: str) -> list[str]:
    """Split answer into candidate factual claim sentences."""
    cleaned = _BRACKET_CITE_RE.sub("", strip_thinking(answer or "")).strip()
    if not cleaned:
        return []
    claims = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", p).strip()
        for p in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    ]
    claims = [c for c in claims if len(_tokens(c)) >= 3]
    return claims or [cleaned]


def faithfulness(
    answer: str,
    contexts: Sequence[str],
    llm: BaseChatModel | None = None,
    overlap_threshold: float = 0.30,
    embeddings: Embeddings | None = None,
) -> float:
    """Faithfulness = supported_claims / total_claims (LLM judge, embedding, or lexical fallback)."""
    ans = strip_thinking(answer or "").strip()
    if not ans:
        return 0.0
    ctx = "\n\n".join(c for c in contexts if c)
    if not ctx:
        return 1.0 if detects_abstention(ans) else 0.0
    if llm is not None:
        try:
            claims = _judge_json(_FAITHFULNESS_PROMPT, llm, {"context": ctx, "answer": ans}).get("claims")
            if isinstance(claims, list) and claims:
                return _clamp01(sum(1 for c in claims if isinstance(c, dict) and c.get("supported")) / len(claims))
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            pass
    claims_list = decompose_claims(ans)
    if not claims_list:
        return 0.0
    if embeddings is not None:
        return _clamp01(sum(1 for c in claims_list if detects_abstention(c) or _embedding_supported(c, ctx, embeddings)) / len(claims_list))
    return _clamp01(sum(1 for c in claims_list if detects_abstention(c) or _overlap(c, ctx) >= overlap_threshold) / len(claims_list))


def hallucination_rate(faithfulness_score: float) -> float:
    """Hallucination Rate = 1.0 - Faithfulness."""
    return _clamp01(1.0 - _clamp01(faithfulness_score))


def answer_correctness(prediction: str, reference: str, embeddings: Embeddings | None = None, llm: BaseChatModel | None = None) -> float:
    """Cosine similarity (embeddings or lexical fallback), averaged with LLM judge score when provided."""
    pred, ref = strip_thinking(prediction or "").strip(), (reference or "").strip()
    if not pred or not ref:
        return 0.0
    sim = _cos_lex(pred, ref)
    if embeddings is not None:
        try:
            v1, v2 = embeddings.embed_documents([pred, ref])
            sim = _clamp01(_cos_vec(v1, v2))
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            pass
    if llm is not None:
        try:
            parsed = _judge_json(_CORRECTNESS_PROMPT, llm, {"reference": ref, "prediction": pred})
            if "score" in parsed:
                return _clamp01(0.5 * sim + 0.5 * _clamp01(float(parsed["score"])))
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            pass
    return _clamp01(sim)


def judge_all_metrics(
    answer: str,
    reference: str,
    sources: Sequence[dict[str, Any]],
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    overlap_threshold: float = 0.25,
) -> dict[str, float]:
    """Compute faithfulness, citation_precision, and answer_correctness in a single LLM call."""
    contexts = [str(s.get("text", "")) for s in sources]
    if llm is None:
        return {
            "faithfulness": faithfulness(answer, contexts, llm=None, embeddings=embeddings),
            "citation_precision": citation_precision(answer, sources, llm=None, overlap_threshold=overlap_threshold, embeddings=embeddings),
            "answer_correctness": answer_correctness(answer, reference, embeddings=embeddings, llm=None),
        }

    ans = strip_thinking(answer or "").strip()
    ref = (reference or "").strip()
    total_cites, valid_pairs = _extract_citation_pairs(ans, sources)
    ctx_text = "\n\n".join(c for c in contexts if c)
    pairs_text = "\n\n".join(f"[{i}] Claim: {c}\nExcerpt: {e}" for i, (c, e) in enumerate(valid_pairs, 1)) if valid_pairs else "(none)"

    sim = _cos_lex(ans, ref) if (ans and ref) else 0.0
    if ans and ref and embeddings is not None:
        try:
            v1, v2 = embeddings.embed_documents([ans, ref])
            sim = _clamp01(_cos_vec(v1, v2))
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            pass

    parsed: dict[str, Any] = {}
    if ans:
        try:
            parsed = _judge_json(_UNIFIED_JUDGE_PROMPT, llm, {
                "context": ctx_text or "(empty)",
                "reference": ref or "(none)",
                "answer": ans,
                "pairs": pairs_text,
            })
        except Exception as exc:
            if provider_error_detail(exc):
                raise
            parsed = {}

    claims = parsed.get("claims")
    if isinstance(claims, list) and claims:
        faith = _clamp01(sum(1 for c in claims if isinstance(c, dict) and c.get("supported")) / len(claims))
    else:
        faith = faithfulness(answer, contexts, llm=None, embeddings=embeddings)

    cite_flags = parsed.get("citations_supported")
    if not total_cites:
        cprec = 0.0
    elif isinstance(cite_flags, list) and len(cite_flags) == len(valid_pairs):
        cprec = _clamp01(sum(1 for x in cite_flags if bool(x)) / total_cites)
    else:
        cprec = citation_precision(answer, sources, llm=None, overlap_threshold=overlap_threshold, embeddings=embeddings)

    if ans and ref and "correctness" in parsed:
        try:
            corr = _clamp01(0.5 * sim + 0.5 * _clamp01(float(parsed["correctness"])))
        except (TypeError, ValueError):
            corr = _clamp01(sim)
    else:
        corr = _clamp01(sim)

    return {"faithfulness": faith, "citation_precision": cprec, "answer_correctness": corr}


def detects_version_change(answer: str, version_relation: str | None = None) -> bool:
    rel = (version_relation or "").lower().strip()
    if rel in ("changed_scope", "clarification"):
        return True
    if rel == "same":
        return False
    return bool(_CHANGE_RE.search(strip_thinking(answer or "")))


def detects_abstention(answer: str, critic_decision: str | None = None) -> bool:
    return (critic_decision or "").lower().strip() in ("insufficient", "clarify") or bool(_ABSTAIN_RE.search(strip_thinking(answer or "")))


def _binary_prf1(records: Sequence[dict[str, Any]], exp_key: str, pred_key: str) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for r in records:
        e, p = bool(r.get(exp_key)), bool(r.get(pred_key))
        tp += int(e and p)
        fp += int(not e and p)
        fn += int(e and not p)
        tn += int(not e and not p)
    return _prf1(tp, fp, fn, tn)


def version_conflict_detection(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Precision, Recall, F1 over expected_change vs predicted_change."""
    return _binary_prf1(records, "expected_change", "predicted_change")


def abstention_f1(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Precision, Recall, F1 over expected_abstain vs predicted_abstain."""
    return _binary_prf1(records, "expected_abstain", "predicted_abstain")


def operational_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Mean/P95 latency (s), average LLM calls, and Critic retry rate."""
    if not records:
        return {"mean_latency_s": 0.0, "p95_latency_s": 0.0, "avg_llm_calls": 0.0, "critic_retry_rate": 0.0}
    lats = sorted(float(r.get("latency_s", 0.0)) for r in records)
    idx = (len(lats) - 1) * 0.95
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    p95 = lats[lo] if lo == hi else lats[lo] * (1.0 - (idx - lo)) + lats[hi] * (idx - lo)
    calls = sum(float(r.get("llm_calls", 0.0)) for r in records) / len(records)
    retries = sum(1 for r in records if r.get("retried") or int(r.get("attempts", 1)) > 1) / len(records)
    return {
        "mean_latency_s": round(sum(lats) / len(lats), 4),
        "p95_latency_s": round(p95, 4),
        "avg_llm_calls": round(calls, 3),
        "critic_retry_rate": round(_clamp01(retries), 4),
    }


def classify_failure(record: dict[str, Any]) -> str | None:
    """Classify a failed query into one of the four Isaacus-style error categories."""
    q_type = str(record.get("type", ""))
    exp_abs = bool(record.get("expected_abstain", q_type == "unanswerable"))
    pred_abs = bool(record.get("predicted_abstain", False))
    if (exp_abs and not pred_abs) or (not exp_abs and q_type != "ambiguous" and pred_abs):
        return "False Refusal / Missed Abstention"
    req_ids = record.get("required_evidence_ids") or []
    raw_recall = record.get("recall_at_5")
    if raw_recall is None:
        raw_recall = record.get("recall_at_4")
    recall_k = 1.0 if raw_recall is None else float(raw_recall)
    stale_rate = 0.0 if record.get("stale_citation_rate") is None else float(record["stale_citation_rate"])
    if (req_ids and recall_k < 0.5) or (stale_rate > 0.25 and q_type in ("direct", "multi_evidence")):
        return "Retrieval Failure"
    if (q_type == "version_change" and not record.get("predicted_change")) or (q_type == "ambiguous" and not pred_abs):
        return "Reasoning / Conflict Failure"
    faith = 1.0 if record.get("faithfulness") is None else float(record["faithfulness"])
    cite_rel = 1.0 if record.get("citation_accuracy_relaxed") is None else float(record["citation_accuracy_relaxed"])
    if faith < 0.75 or (req_ids and cite_rel < 0.5):
        return "Hallucination / Citation Error"
    correctness = 1.0 if record.get("answer_correctness") is None else float(record["answer_correctness"])
    if correctness < 0.45:
        return "Reasoning / Conflict Failure"
    return None
