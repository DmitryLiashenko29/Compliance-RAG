"""Document loader: PDF (pymupdf4llm), Markdown, TXT, and HTML -> heading-aware sections."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document

from compliance_rag.data_agent.schemas import LoadedFile

HEADER_KEYS = ["h1", "h2", "h3", "h4", "h5", "h6"]
_MD_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SETEXT_RE = re.compile(r"^\s*(=+|-+)\s*$")
_FRONT_MATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_PAGE_NUM_RE = re.compile(r"^\s*(?:page|стр\.?|страница)\s*\d+(?:\s*(?:of|из|/)\s*\d+)?\s*$", re.IGNORECASE)

# Standalone unmarked legal headings in plain .txt / raw PDF output
_MAJOR_LEGAL_HEADING_RE = re.compile(
    r"^(?:\*\*)?(?:ARTICLE|SECTION|PART|CHAPTER|РАЗДЕЛ|СТАТЬЯ|ГЛАВА)\s+"
    r"(?:[IVXLCDM]+|\d{1,3})(?:[.:—\-\s]+.{0,80})?(?:\*\*)?$",
    re.IGNORECASE,
)
_INLINE_CLAUSE_HEADING_RE = re.compile(
    r"^(?:\*\*)?"
    r"((?:Rule|Section|Clause|Article|Пункт|Правило|Статья)\s+\d{1,3}(?:\.\d{1,3})*"
    r"|\d{1,2}\.\d{1,3}(?:\.\d{1,3})*)"
    r"[.):\s]+([A-ZА-ЯЁ][^*\n]{1,75}?)(?:\*\*)?$"
)
_INLINE_CLAUSE_WITH_BODY_RE = re.compile(
    r"^(?:\*\*)?"
    r"((?:Rule|Section|Clause|Article|Пункт|Правило|Статья)\s+\d{1,3}(?:\.\d{1,3})*"
    r"|\d{1,2}\.\d{1,3}(?:\.\d{1,3})*)"
    r"[.):\s]+([A-ZА-ЯЁ][^.\n]{1,60}?)\.(?:\*\*)?\s+(.+)$"
)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = _MD_ESCAPE_RE.sub(r"\1", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_heading(text: str) -> str:
    return re.sub(r"[*_`]+", "", _MD_ESCAPE_RE.sub(r"\1", text)).strip().rstrip(".")


def _strip_repeated_page_furniture(page_texts: list[str]) -> list[str]:
    """Remove repeated PDF running headers/footers and standalone 'Page X of Y' lines."""
    if len(page_texts) < 3:
        return page_texts

    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for txt in page_texts:
        lines = [ln for ln in txt.splitlines()]
        split_pages.append(lines)
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if non_empty:
            if len(non_empty[0]) <= 90 and not non_empty[0].startswith("#"):
                top_counts[non_empty[0]] += 1
            if len(non_empty[-1]) <= 90 and not non_empty[-1].startswith("#"):
                bot_counts[non_empty[-1]] += 1

    threshold = max(2, int(len(page_texts) * 0.6))
    repeated = {s for s, c in top_counts.items() if c >= threshold} | {
        s for s, c in bot_counts.items() if c >= threshold
    }

    cleaned_pages: list[str] = []
    for lines in split_pages:
        out_lines: list[str] = []
        for ln in lines:
            stripped = ln.strip()
            if _PAGE_NUM_RE.match(stripped) or stripped in repeated:
                continue
            out_lines.append(ln)
        cleaned_pages.append("\n".join(out_lines))
    return cleaned_pages


class _ToSMarkdownHTMLParser(HTMLParser):
    """Lightweight stdlib HTML -> Markdown converter for downloaded official ToS pages."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "head"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._out: list[str] = []
        self._in_table = False
        self._row_cells: list[str] = []
        self._cell_buf: list[str] = []
        self._in_cell = False
        self._table_rows: list[tuple[bool, list[str]]] = []
        self._row_is_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self._out.append(f"\n\n{'#' * level} ")
        elif t == "li":
            self._out.append("\n- ")
        elif t in ("p", "div", "section", "article", "blockquote"):
            self._out.append("\n\n")
        elif t == "br":
            self._out.append("\n")
        elif t == "table":
            self._in_table = True
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._row_cells = []
            self._row_is_header = False
        elif t in ("th", "td") and self._in_table:
            self._in_cell = True
            self._cell_buf = []
            if t == "th":
                self._row_is_header = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "ul", "ol"):
            self._out.append("\n")
        elif t in ("th", "td") and self._in_cell:
            cell_txt = " ".join("".join(self._cell_buf).split())
            self._row_cells.append(cell_txt)
            self._cell_buf = []
            self._in_cell = False
        elif t == "tr" and self._in_table:
            if any(self._row_cells):
                self._table_rows.append((self._row_is_header, self._row_cells))
            self._row_cells = []
        elif t == "table" and self._in_table:
            self._flush_table()
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_cell:
            self._cell_buf.append(data)
        else:
            self._out.append(data)

    def _flush_table(self) -> None:
        if not self._table_rows:
            return
        cols = max(len(r[1]) for r in self._table_rows)
        md_lines = ["\n\n"]
        for idx, (_, cells) in enumerate(self._table_rows):
            padded = cells + [""] * (cols - len(cells))
            md_lines.append("| " + " | ".join(padded) + " |\n")
            if idx == 0:
                md_lines.append("| " + " | ".join(["---"] * cols) + " |\n")
        md_lines.append("\n")
        self._out.append("".join(md_lines))

    def get_markdown(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "".join(self._out)).strip()


def html_to_markdown(html_text: str) -> str:
    parser = _ToSMarkdownHTMLParser()
    parser.feed(html_text)
    parser.close()
    return parser.get_markdown()


def _split_markdown(
    text: str,
    page: int | None,
    stack: dict[str, str],
    sections: list[Document],
    base_line: int = 1,
) -> dict[str, str]:
    """Split text into heading-delimited sections while tracking 1-based line ranges."""
    buf: list[str] = []
    buf_start_line: int | None = None
    buf_end_line: int | None = None
    in_fence = False
    pending_heading: tuple[int, str, int] | None = None

    def flush() -> None:
        nonlocal pending_heading, buf_start_line, buf_end_line
        body = clean_text("\n".join(buf))
        if body:
            meta: dict = {**stack}
            if page is not None:
                meta["page"] = page
            if buf_start_line is not None:
                meta["line_start"] = buf_start_line
                meta["line_end"] = buf_end_line or buf_start_line
            sections.append(Document(page_content=body, metadata=meta))
            pending_heading = None
        buf.clear()
        buf_start_line = None
        buf_end_line = None

    def open_heading(level: int, title: str, line_no: int) -> None:
        nonlocal stack, pending_heading
        flush()
        if pending_heading is not None and level <= pending_heading[0]:
            meta: dict = {**stack, "line_start": pending_heading[2], "line_end": pending_heading[2]}
            if page is not None:
                meta["page"] = page
            sections.append(Document(page_content=pending_heading[1], metadata=meta))
        stack = {k: v for k, v in stack.items() if HEADER_KEYS.index(k) < level}
        stack[HEADER_KEYS[level]] = title
        pending_heading = (level, title, line_no)

    def append_body(line_str: str, line_no: int) -> None:
        nonlocal buf_start_line, buf_end_line
        if buf_start_line is None and line_str.strip():
            buf_start_line = line_no
        if line_str.strip():
            buf_end_line = line_no
        buf.append(line_str)

    for offset, line in enumerate(text.splitlines()):
        line_no = base_line + offset
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            append_body(line, line_no)
            continue

        if not in_fence:
            stripped = line.strip()

            # 1. ATX Markdown heading (# ... ######)
            m = _HEADER_RE.match(line)
            if m:
                cleaned = _clean_heading(m.group(2))
                if cleaned and len(cleaned) <= 120:
                    open_heading(len(m.group(1)) - 1, cleaned, line_no)
                    continue

            # 2. Setext heading (Title\n=== or ---)
            m = _SETEXT_RE.match(line)
            if m and buf and buf[-1].strip() and not buf[-1].lstrip().startswith(("|", "-", "*")):
                title = _clean_heading(buf.pop())
                if len(title) <= 120:
                    open_heading(0 if m.group(1)[0] == "=" else 1, title, max(base_line, line_no - 1))
                    continue
                buf.append(title)

            # 3. Unmarked major legal heading (ARTICLE IV, SECTION 4, РАЗДЕЛ 2)
            if stripped and len(stripped) <= 100 and _MAJOR_LEGAL_HEADING_RE.match(stripped):
                open_heading(1, _clean_heading(stripped), line_no)
                continue

            # 4. Inline numbered clause with continuing body ("4.2 Refunds. Customers may...")
            if stripped and not stripped.startswith(("-", "*", "|")):
                m_inline = _INLINE_CLAUSE_WITH_BODY_RE.match(stripped)
                if m_inline:
                    clause_num, clause_title, rest_body = m_inline.group(1), m_inline.group(2), m_inline.group(3)
                    open_heading(2, _clean_heading(f"{clause_num} {clause_title}"), line_no)
                    append_body(rest_body, line_no)
                    continue

                # 5. Standalone numbered clause heading ("4.2 Refunds" or "**Rule 5: Impersonation**")
                if len(stripped) <= 95:
                    m_clause = _INLINE_CLAUSE_HEADING_RE.match(stripped)
                    if m_clause and (stripped.startswith("**") or not stripped.endswith(".")):
                        open_heading(2, _clean_heading(f"{m_clause.group(1)} {m_clause.group(2)}"), line_no)
                        continue

        append_body(line, line_no)

    flush()
    if pending_heading is not None:
        meta = {**stack, "line_start": pending_heading[2], "line_end": pending_heading[2]}
        if page is not None:
            meta["page"] = page
        sections.append(Document(page_content=pending_heading[1], metadata=meta))
    return stack


def load_pdf(path: Path) -> list[Document]:
    """PDF -> markdown per page; strips repeated running headers/footers and carries heading stack."""
    try:
        import pymupdf4llm

        raw_pages = list(pymupdf4llm.to_markdown(str(path), page_chunks=True))
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        raw_pages = [
            {"text": page.extract_text() or "", "metadata": {"page_number": i + 1}}
            for i, page in enumerate(reader.pages)
        ]

    page_texts = [p.get("text", "") for p in raw_pages]
    cleaned_texts = _strip_repeated_page_furniture(page_texts)

    stack: dict[str, str] = {}
    sections: list[Document] = []
    line_cursor = 1
    for i, (page, txt) in enumerate(zip(raw_pages, cleaned_texts)):
        meta = page.get("metadata", {})
        page_no = meta.get("page_number") or meta.get("page") or (i + 1)
        stack = _split_markdown(txt, int(page_no), stack, sections, base_line=line_cursor)
        line_cursor += len(txt.splitlines()) + 1
    return sections


def split_markdown_text(text: str) -> list[Document]:
    text = _FRONT_MATTER_RE.sub("", text.lstrip("\ufeff").replace("\r\n", "\n"))
    sections: list[Document] = []
    _split_markdown(text, None, {}, sections, base_line=1)
    return sections


def load_markdown(path: Path) -> list[Document]:
    return split_markdown_text(path.read_text(encoding="utf-8", errors="replace"))


def load_text(path: Path) -> list[Document]:
    return split_markdown_text(path.read_text(encoding="utf-8", errors="replace"))


def load_html(path: Path) -> list[Document]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return split_markdown_text(html_to_markdown(raw))


LOADERS = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_text,
    ".html": load_html,
    ".htm": load_html,
}
FILE_TYPES = {
    ".pdf": "pdf",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".html": "html",
    ".htm": "html",
}


def make_loaded_file(raw_sections: list[Document], source: str, file_type: str) -> LoadedFile:
    sections: list[Document] = []
    keep_keys = set(HEADER_KEYS) | {"page", "line_start", "line_end"}
    for d in raw_sections:
        text = clean_text(d.page_content)
        if not text:
            continue
        meta = {k: v for k, v in d.metadata.items() if k in keep_keys}
        sections.append(Document(page_content=text, metadata=meta))

    full = "\n\n".join(s.page_content for s in sections)
    return LoadedFile(
        source=source,
        file_type=file_type,
        content_hash=hashlib.sha256(full.encode("utf-8")).hexdigest(),
        sections=sections,
    )


def load_document(path: str | Path) -> LoadedFile | None:
    p = Path(path)
    loader = LOADERS.get(p.suffix.lower())
    if loader is None:
        return None
    return make_loaded_file(loader(p), str(p), FILE_TYPES[p.suffix.lower()])


def load_markdown_string(text: str, source: str) -> LoadedFile:
    """Load in-memory Markdown/plain text (e.g. git commits or uploaded strings)."""
    return make_loaded_file(split_markdown_text(text), source, "md")
