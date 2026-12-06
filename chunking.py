"""Step 1 of the pipeline: turn the Markdown lab guides into passages (chunks).

How a guide is chunked:
  1. Fenced code blocks are removed (shell commands are poor retrieval text), Markdown
     symbols are stripped, and table rows become plain "cell; cell; cell" lines.
  2. The guide is split into sections at its headings. Each section remembers its heading
     path, for example "Lab 8 - Crash Recovery with ARIES > Write-ahead logging".
  3. The words of a section are cut into windows of `size` words. Consecutive windows share
     `overlap` words, so a sentence cut at a window edge still appears whole in one of them.
     A chunk never mixes two sections, so its heading always describes it.
  4. Windows shorter than `min_words` (and therefore empty sections) are not indexed.

Every chunk gets a unique id "<lab>#<n>" (for example "lab08#07"), its source path and text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # unique, e.g. "lab08#07" = 8th chunk of labs/lab08/README.md
    source: str     # path of the guide, e.g. "labs/lab08/README.md"
    heading: str    # heading path of the section the chunk came from
    text: str       # the passage itself (never empty)


def windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Cut a word list into windows of `size` words; neighbours share `overlap` words."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than the chunk size")
    step = size - overlap
    result = []
    for start in range(0, len(words), step):
        result.append(words[start:start + size])
        if start + size >= len(words):  # this window already reaches the last word
            break
    return result


def table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table_row(cells: list[str], header: list[str]) -> str:
    """A data row becomes one sentence: 'Workload: read-heavy; R-tree: 17,150; ...'."""
    pairs = [f"{h}: {c}" if h else c for h, c in zip(header, cells) if c]
    return "; ".join(pairs) + "."


def clean_line(line: str) -> str:
    """Strip Markdown so only readable words remain."""
    line = line.strip()
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)      # [text](link) -> text
    line = line.replace("`", "").replace("**", "").replace("__", "")
    return re.sub(r"^(\d+\.|[-*>])\s+", "", line)             # list markers and quotes


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading path, plain text) for every section of a Markdown document."""
    markdown = re.sub(r"```.*?```", " ", markdown, flags=re.S)
    sections, path, body = [], [], []
    header: list[str] | None = None                           # column names of the current table

    def flush() -> None:
        text = " ".join(line for line in body if line)
        sections.append((" > ".join(path), text))

    for line in markdown.splitlines():
        if line.strip().startswith("|"):                      # table: header, separator, rows
            cells = [clean_line(c) for c in table_cells(line)]
            if header is None:
                header = cells                                # header row is not emitted itself
            elif not all(set(c) <= set("-: ") for c in cells):  # skip the |---|---| row
                body.append(table_row(cells, header))
            continue
        header = None
        match = re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            flush()
            level, title = len(match.group(1)), clean_line(match.group(2))
            path = path[:level - 1] + [title]                 # keep the parents of this heading
            body = []
        else:
            body.append(clean_line(line))
    flush()
    return sections


def chunk_document(markdown: str, source: str, size: int = 100, overlap: int = 20,
                   min_words: int = 8) -> list[Chunk]:
    lab = Path(source).parent.name or Path(source).stem       # "labs/lab08/README.md" -> "lab08"
    chunks = []
    for heading, text in split_sections(markdown):
        for window in windows(text.split(), size, overlap):
            if len(window) >= max(1, min_words):              # never index an empty chunk
                chunks.append(Chunk(f"{lab}#{len(chunks):02d}", source, heading or source, " ".join(window)))
    return chunks


def load_guides(docs_root: Path, size: int = 100, overlap: int = 20, min_words: int = 8) -> list[Chunk]:
    """Chunk every labs/labNN/README.md below docs_root (the bundled data/ folder or a clone)."""
    docs_root = Path(docs_root)
    paths = sorted(docs_root.glob("labs/lab*/README.md"))
    if not paths:
        raise FileNotFoundError(f"no labs/labNN/README.md files under {docs_root}")
    chunks = []
    for path in paths:
        source = path.relative_to(docs_root).as_posix()
        chunks += chunk_document(path.read_text(encoding="utf-8"), source, size, overlap, min_words)
    return chunks
