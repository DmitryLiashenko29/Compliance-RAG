"""Structure-aware legal chunker for Terms of Service & compliance documents.

Features:
  - UTF-8 byte-calibrated BPE token estimation (accurate for both English and Russian/Cyrillic).
  - Sibling micro-section coalescing (merges tiny unnumbered fragments while preserving distinct numbered clauses).
  - Atomic Markdown table protection (repeats 2-line table headers if a large table must split).
  - Lead-in colon + bullet list grouping (never strands a list's subject sentence).
  - Legal abbreviation-safe sentence splitting (U.S., e.g., i.e., Inc., п., ст., ч.).
  - O(n) deterministic legal feature extraction (defined_terms, cross_references, subclauses, content_type, keywords).
  - Deduplication & doubly-linked prev_chunk_id / next_chunk_id pointers + O(log L) line/char offsets.
"""
from __future__ import annotations

import bisect
import hashlib
import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from compliance_rag.data_agent.file_converter import HEADER_KEYS
from compliance_rag.data_agent.schemas import Chunk, ChunkingConfig, IngestionStats

_CLAUSE_RE = re.compile(
    r"^((?:rule|section|article|clause|раздел|пункт|статья|правило)\s*\d{1,3}(?:\.\d{1,3})*"
    r"|\d{1,3}(?:\.\d{1,3})*)[.):\-\s]*(.*)$",
    re.IGNORECASE,
)
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)]|\([a-zA-Zа-яА-Я0-9]{1,4}\))\s+")

_ABBREV_PATTERNS = (
    "U.S.", "U.K.", "E.U.", "e.g.", "i.e.", "vs.", "etc.", "Inc.", "Ltd.", "Corp.",
    "LLC.", "Sec.", "Art.", "No.", "Dr.", "Mr.", "Ms.", "St.",
    "п.", "пп.", "ст.", "ч.", "г.", "гг.", "руб.", "т.д.", "т.п.", "др.", "см.",
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ\"«“(0-9])")

_SUBCLAUSE_RE = re.compile(r"(?:^|\s)(\([a-zivx]{1,4}\)|\d{1,2}\.\d{1,2}(?:\.\d{1,2})+)(?=\s|$|[,;.:])")
_DEFINED_TERM_RE = re.compile(
    r'["«“]([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9\s\-]{1,40})["»”]\s*'
    r"(?:means|shall mean|refers to|is defined as|are defined as|означает|понимается|—|–|-)",
    re.IGNORECASE,
)
_QUOTED_CAP_TERM_RE = re.compile(r'["«“]([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9\s\-]{1,35})["»”]')
_CROSS_REF_RE = re.compile(
    r"\b((?:Rule|Section|Article|Clause|Раздел|Пункт|Статья|Правило|п\.|ст\.)\s*\d{1,3}(?:\.\d{1,3})*)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]{3,}")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "not", "you", "your",
        "our", "their", "have", "has", "had", "will", "shall", "may", "can", "all", "any",
        "but", "into", "such", "other", "than", "then", "also", "been", "being", "were",
        "was", "which", "who", "whom", "where", "when", "what", "how", "more", "most",
        "about", "under", "over", "between", "through", "during", "without", "within",
        "что", "как", "для", "или", "при", "его", "она", "они", "это", "эти", "этих",
        "все", "всех", "быть", "может", "могут", "если", "так", "также", "более", "менее",
        "только", "либо", "после", "перед", "между", "через", "своих", "свой", "ваш", "ваши",
    }
)


def find_clause(heading_path: list[str]) -> tuple[str | None, str | None]:
    """Deepest numbered/rule heading -> ('Rule 5', 'Impersonation') or ('4.2', 'Refunds')."""
    for heading in reversed(heading_path):
        m = _CLAUSE_RE.match(heading.strip())
        if m:
            clause_id = m.group(1).strip()
            clause_title = m.group(2).strip() or heading.strip()
            return clause_id, clause_title
    return None, (heading_path[-1] if heading_path else None)


def estimate_tokens(text: str) -> int:
    """Fast UTF-8 byte-calibrated BPE token estimate (accurate for both English & Cyrillic)."""
    if not text:
        return 1
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _split_sentences_safe(text: str) -> list[str]:
    """Split prose on sentence boundaries without breaking legal abbreviations (U.S., e.g., п., ст.)."""
    masked = text
    placeholders: list[tuple[str, str]] = []
    for idx, abbr in enumerate(_ABBREV_PATTERNS):
        if abbr in masked:
            token = f"__ABBR{idx}__"
            masked = masked.replace(abbr, token)
            placeholders.append((token, abbr))

    parts = _SENTENCE_SPLIT_RE.split(masked)
    restored: list[str] = []
    for part in parts:
        p = part
        for token, abbr in placeholders:
            p = p.replace(token, abbr)
        p = p.strip()
        if p:
            restored.append(p)
    return restored


def _parse_typed_blocks(text: str) -> list[tuple[str, str]]:
    """Decompose a section into ('table'|'list'|'paragraph', block_text) atomic units."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    i, n = 0, len(lines)

    while i < n:
        if not lines[i].strip():
            i += 1
            continue

        # 1. Markdown table block
        if _TABLE_LINE_RE.match(lines[i]):
            start = i
            while i < n and _TABLE_LINE_RE.match(lines[i]):
                i += 1
            blocks.append(("table", "\n".join(lines[start:i]).strip()))
            continue

        # 2. Lead-in colon line + bullet/numbered list
        if lines[i].rstrip().endswith(":") and i + 1 < n and _LIST_ITEM_RE.match(lines[i + 1]):
            start = i
            i += 1
            while i < n and (
                _LIST_ITEM_RE.match(lines[i])
                or (lines[i].startswith(("  ", "\t")) and lines[i].strip())
            ):
                i += 1
            blocks.append(("list", "\n".join(lines[start:i]).strip()))
            continue

        # 3. Standalone bullet/numbered list
        if _LIST_ITEM_RE.match(lines[i]):
            start = i
            while i < n and (
                _LIST_ITEM_RE.match(lines[i])
                or (lines[i].startswith(("  ", "\t")) and lines[i].strip())
            ):
                i += 1
            blocks.append(("list", "\n".join(lines[start:i]).strip()))
            continue

        # 4. Prose paragraph (stop before blank line, table, list, or lead-in colon+list)
        start = i
        while i < n and lines[i].strip():
            if i > start:
                if _TABLE_LINE_RE.match(lines[i]) or _LIST_ITEM_RE.match(lines[i]):
                    break
                if lines[i].rstrip().endswith(":") and i + 1 < n and _LIST_ITEM_RE.match(lines[i + 1]):
                    break
            i += 1
        blocks.append(("paragraph", "\n".join(lines[start:i]).strip()))

    return blocks


def _classify_content_type(text: str, heading_path: list[str]) -> str:
    combined = f"{' '.join(heading_path)} {text}".lower()
    if any(k in combined for k in ("definition", "определен", "термин", " means ", "означает")):
        return "definition"
    if any(k in combined for k in ("refund", "billing", "payment", "fee", "price", "subscription", "возврат", "оплат", "тариф", "стоимост")):
        return "pricing"
    if any(k in combined for k in ("liability", "warranty", "disclaimer", "as is", "indemnif", "ответственност", "гаранти", "ограничен")):
        return "limitation"
    if any(k in combined for k in ("contact", "support@", "moderator", "обратить", "связать", "поддержк")):
        return "contact"
    if any(k in combined for k in ("report", "procedure", "how to", "process", "порядок", "процедур", "жалоб")):
        return "procedure"
    if any(k in combined for k in ("prohibit", "not allow", "violation", "banned", "forbid", "запрещ", "нарушен", "блокиров")):
        return "rule"
    if any(k in combined for k in ("must ", "shall ", "required to", "обязан", "должен")):
        return "obligation"
    if any(k in combined for k in ("allowed", "permitted", "you may", "right to", "разреш", "право ", "вправе")):
        return "right"
    return "other"


def _extract_features(text: str, heading_path: list[str], own_clause: str | None) -> dict:
    subclauses = list(dict.fromkeys(m.group(1).strip() for m in _SUBCLAUSE_RE.finditer(text)))

    defined = [m.group(1).strip() for m in _DEFINED_TERM_RE.finditer(text)]
    if any("definit" in h.lower() or "определен" in h.lower() for h in heading_path):
        defined.extend(m.group(1).strip() for m in _QUOTED_CAP_TERM_RE.finditer(text))
    defined_terms = list(dict.fromkeys(defined))

    own_norm = (own_clause or "").lower().strip()
    cross_refs = [
        m.group(1).strip()
        for m in _CROSS_REF_RE.finditer(text)
        if m.group(1).strip().lower() != own_norm
    ]
    cross_references = list(dict.fromkeys(cross_refs))

    words = [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS and not w.isdigit()]
    keywords = [w for w, _ in Counter(words).most_common(6)]

    has_table = any(_TABLE_LINE_RE.match(ln) for ln in text.splitlines())
    has_list = any(_LIST_ITEM_RE.match(ln) for ln in text.splitlines())
    content_type = _classify_content_type(text, heading_path)
    return {
        "subclauses": subclauses,
        "defined_terms": defined_terms,
        "cross_references": cross_references,
        "keywords": keywords,
        "has_table": has_table,
        "has_list": has_list,
        "content_type": content_type,
    }


def _norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


class LegalChunker:
    """Structure-aware legal document chunker with deterministic feature extraction."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self._fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.max_tokens,
            chunk_overlap=self.config.overlap_tokens,
            length_function=estimate_tokens,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            keep_separator="end",
        )

    def _coalesce_sections(self, sections: list[Document]) -> list[Document]:
        """Merge tiny unnumbered sibling fragments without merging distinct numbered clauses."""
        if not sections or self.config.min_tokens <= 0:
            return sections

        merged: list[Document] = []
        for sec in sections:
            if not merged:
                merged.append(sec)
                continue

            prev = merged[-1]
            prev_hp = [prev.metadata[k] for k in HEADER_KEYS if prev.metadata.get(k)]
            curr_hp = [sec.metadata[k] for k in HEADER_KEYS if sec.metadata.get(k)]
            prev_clause, _ = find_clause(prev_hp)
            curr_clause, _ = find_clause(curr_hp)

            same_page = prev.metadata.get("page") == sec.metadata.get("page")
            same_parent = prev_hp[:-1] == curr_hp[:-1] if (prev_hp and curr_hp) else prev_hp == curr_hp
            combined_tokens = estimate_tokens(prev.page_content + "\n\n" + sec.page_content)

            can_merge = (
                same_page
                and same_parent
                and prev_clause is None
                and curr_clause is None
                and estimate_tokens(prev.page_content) < self.config.min_tokens
                and combined_tokens <= self.config.max_tokens
            )
            if can_merge:
                new_meta = dict(prev.metadata)
                if "line_end" in sec.metadata:
                    new_meta["line_end"] = sec.metadata["line_end"]
                merged[-1] = Document(
                    page_content=f"{prev.page_content}\n\n{sec.page_content}",
                    metadata=new_meta,
                )
            else:
                merged.append(sec)
        return merged

    def _split_oversized_table(self, block: str) -> list[str]:
        lines = block.splitlines()
        if len(lines) <= 2 or not self.config.repeat_table_headers:
            return self._fallback_splitter.split_text(block)

        has_sep = len(lines) >= 2 and bool(_TABLE_SEP_RE.match(lines[1]))
        header = lines[:2] if has_sep else lines[:1]
        rows = lines[2:] if has_sep else lines[1:]
        header_str = "\n".join(header)
        header_toks = estimate_tokens(header_str)

        pieces: list[str] = []
        cur_rows: list[str] = []
        cur_toks = header_toks
        for row in rows:
            rtoks = estimate_tokens(row)
            if cur_rows and cur_toks + rtoks > self.config.max_tokens:
                pieces.append(header_str + "\n" + "\n".join(cur_rows))
                cur_rows = [row]
                cur_toks = header_toks + rtoks
            else:
                cur_rows.append(row)
                cur_toks += rtoks
        if cur_rows:
            pieces.append(header_str + "\n" + "\n".join(cur_rows))
        return pieces

    def _split_oversized_list(self, block: str) -> list[str]:
        lines = block.splitlines()
        lead_in = ""
        if lines and lines[0].rstrip().endswith(":") and len(lines) > 1:
            lead_in = lines[0]
            body_lines = lines[1:]
        else:
            body_lines = lines

        items: list[str] = []
        for ln in body_lines:
            if _LIST_ITEM_RE.match(ln) or not items:
                items.append(ln)
            else:
                items[-1] += "\n" + ln

        lead_toks = estimate_tokens(lead_in) if lead_in else 0
        pieces: list[str] = []
        cur: list[str] = []
        cur_toks = lead_toks
        for item in items:
            itoks = estimate_tokens(item)
            if cur and cur_toks + itoks > self.config.max_tokens:
                prefix = (lead_in + "\n") if lead_in else ""
                pieces.append(prefix + "\n".join(cur))
                cur = [item]
                cur_toks = lead_toks + itoks
            else:
                cur.append(item)
                cur_toks += itoks
        if cur:
            prefix = (lead_in + "\n") if lead_in else ""
            pieces.append(prefix + "\n".join(cur))
        return pieces

    def _split_oversized_paragraph(self, block: str) -> list[str]:
        sentences = _split_sentences_safe(block)
        if len(sentences) <= 1:
            return self._fallback_splitter.split_text(block)

        pieces: list[str] = []
        cur: list[str] = []
        cur_toks = 0
        for sent in sentences:
            stoks = estimate_tokens(sent)
            if stoks > self.config.max_tokens:
                if cur:
                    pieces.append(" ".join(cur))
                    cur, cur_toks = [], 0
                pieces.extend(self._fallback_splitter.split_text(sent))
                continue
            if cur and cur_toks + stoks > self.config.max_tokens:
                pieces.append(" ".join(cur))
                # Carry trailing sentence overlap
                overlap_sents: list[str] = []
                otoks = 0
                for prev_s in reversed(cur):
                    pt = estimate_tokens(prev_s)
                    if otoks + pt > self.config.overlap_tokens and overlap_sents:
                        break
                    overlap_sents.insert(0, prev_s)
                    otoks += pt
                cur = overlap_sents + [sent]
                cur_toks = otoks + stoks
            else:
                cur.append(sent)
                cur_toks += stoks
        if cur:
            pieces.append(" ".join(cur))
        return pieces

    def _split_section(self, text: str) -> list[str]:
        if estimate_tokens(text) <= self.config.max_tokens:
            return [text.strip()] if text.strip() else []

        typed_blocks = _parse_typed_blocks(text)
        atomic_units: list[tuple[str, str]] = []
        for btype, btext in typed_blocks:
            if estimate_tokens(btext) <= self.config.max_tokens:
                atomic_units.append((btype, btext))
            elif btype == "table":
                atomic_units.extend(("table", p) for p in self._split_oversized_table(btext))
            elif btype == "list":
                atomic_units.extend(("list", p) for p in self._split_oversized_list(btext))
            else:
                atomic_units.extend(("paragraph", p) for p in self._split_oversized_paragraph(btext))

        packed: list[str] = []
        cur_parts: list[tuple[str, str]] = []
        cur_toks = 0
        for btype, unit in atomic_units:
            utoks = estimate_tokens(unit)
            if cur_parts and cur_toks + utoks > self.config.max_tokens:
                packed.append("\n\n".join(u for _, u in cur_parts))
                # Carry trailing non-table overlap if it fits
                last_type, last_text = cur_parts[-1]
                if (
                    self.config.overlap_tokens > 0
                    and last_type != "table"
                    and btype != "table"
                    and estimate_tokens(last_text) <= self.config.overlap_tokens
                    and estimate_tokens(last_text) + utoks <= self.config.max_tokens
                ):
                    cur_parts = [(last_type, last_text), (btype, unit)]
                    cur_toks = estimate_tokens(last_text) + utoks
                else:
                    cur_parts = [(btype, unit)]
                    cur_toks = utoks
            else:
                cur_parts.append((btype, unit))
                cur_toks += utoks
        if cur_parts:
            packed.append("\n\n".join(u for _, u in cur_parts))
        return packed

    def chunk_with_stats(self, sections: list[Document], doc_id: str) -> tuple[list[Chunk], IngestionStats]:
        coalesced = self._coalesce_sections(sections)
        full_text = "\n\n".join(s.page_content for s in coalesced)
        line_offsets = [0] + [m.end() for m in re.finditer("\n", full_text)]

        chunks: list[Chunk] = []
        seen_hashes: set[tuple[tuple[str, ...], str]] = set()
        dedup_count = 0
        doc_offset = 0

        for section in coalesced:
            text, md = section.page_content, section.metadata
            heading_path = [md[k] for k in HEADER_KEYS if md.get(k)]
            clause, clause_title = find_clause(heading_path)
            sec_line_start = md.get("line_start")

            cursor, min_next = 0, 0
            for piece in self._split_section(text):
                piece = piece.strip()
                if not piece:
                    continue

                chash = _norm_hash(piece)
                dedup_key = (tuple(heading_path), chash)
                if self.config.deduplicate and dedup_key in seen_hashes:
                    dedup_count += 1
                    continue
                seen_hashes.add(dedup_key)

                # Locate char_start/char_end (handles repeated headers by searching first content line)
                local = text.find(piece, cursor)
                if local == -1:
                    local = text.find(piece, min_next)
                if local == -1:
                    anchor = piece.splitlines()[-1][:60]
                    local = text.find(anchor, min_next)
                if local >= 0:
                    min_next = local + 1
                    cursor = max(min_next, local + len(piece) - 2 * self.config.overlap_tokens * 4)
                    c_start = doc_offset + local
                    c_end = c_start + len(piece)
                    if isinstance(sec_line_start, int):
                        rel_lines_before = text[:local].count("\n")
                        l_start = sec_line_start + rel_lines_before
                        l_end = l_start + piece.count("\n")
                    else:
                        l_start = bisect.bisect_right(line_offsets, c_start)
                        l_end = bisect.bisect_right(line_offsets, max(c_start, c_end - 1))
                else:
                    c_start, c_end = None, None
                    l_start = sec_line_start if isinstance(sec_line_start, int) else None
                    l_end = md.get("line_end") if isinstance(md.get("line_end"), int) else l_start

                feats = _extract_features(piece, heading_path, clause)
                idx = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::{idx:04d}",
                        doc_id=doc_id,
                        chunk_index=idx,
                        text=piece,
                        heading_path=heading_path,
                        section_level=len(heading_path),
                        clause=clause,
                        clause_title=clause_title,
                        page=md.get("page"),
                        char_start=c_start,
                        char_end=c_end,
                        char_count=len(piece),
                        line_start=l_start,
                        line_end=l_end,
                        token_estimate=estimate_tokens(piece),
                        content_hash=chash,
                        has_table=feats["has_table"],
                        has_list=feats["has_list"],
                        subclauses=feats["subclauses"],
                        defined_terms=feats["defined_terms"],
                        cross_references=feats["cross_references"],
                        keywords=feats["keywords"],
                        content_type=feats["content_type"],
                    )
                )
            doc_offset += len(text) + 2

        # Link prev_chunk_id / next_chunk_id across finalized chunks
        for i, c in enumerate(chunks):
            c.prev_chunk_id = chunks[i - 1].chunk_id if i > 0 else None
            c.next_chunk_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else None

        stats = IngestionStats(
            total_sections=len(sections),
            total_chunks=len(chunks),
            total_chars=sum(c.char_count for c in chunks),
            estimated_tokens=sum(c.token_estimate for c in chunks),
            deduplicated_chunks=dedup_count,
        )
        return chunks, stats


def chunk_document(
    sections: list[Document],
    doc_id: str,
    max_tokens: int = 450,
    overlap_tokens: int = 50,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """Backward-compatible entrypoint delegating to LegalChunker."""
    cfg = config or ChunkingConfig(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    chunks, _ = LegalChunker(cfg).chunk_with_stats(sections, doc_id)
    return chunks
