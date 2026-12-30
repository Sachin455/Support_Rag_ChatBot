"""Turn PDF, DOCX, TXT/MD and saved HTML pages into overlapping text chunks."""
import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser

SUPPORTED = (".pdf", ".docx", ".txt", ".md", ".html", ".htm")


@dataclass
class Chunk:
    text: str
    location: str  # "page 2" for PDFs, otherwise the section heading


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "noscript"}
    BLOCK = {"p", "div", "li", "br", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n# ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(re.sub(r"\s+", " ", data))


def _docx_text(data: bytes) -> str:
    import docx
    from docx.table import Table

    lines = []
    for block in docx.Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            # Repeat the header in every row, so "Rs 100" keeps its meaning after chunking
            header, *rows = [[c.text.strip() for c in row.cells] for row in block.rows]
            lines += ["; ".join(f"{h}: {v}" for h, v in zip(header, row)) + "." for row in rows]
        else:
            heading = (block.style.name or "").startswith(("Heading", "Title"))
            lines.append(("# " if heading else "") + block.text)
    return "\n".join(lines)


def _sections(text: str) -> list[tuple[str, str]]:
    """Split on markdown-style headings so a chunk never mixes two topics."""
    sections, title, body = [], "", []
    for line in text.splitlines():
        match = re.match(r"#{1,6}\s+(.+)", line.strip())
        if match:
            sections.append((title, "\n".join(body)))
            title, body = match.group(1).strip(), []
        else:
            body.append(line)
    sections.append((title, "\n".join(body)))
    return [(t, b) for t, b in sections if b.strip()]


def _split(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)] if words else []


def extract_chunks(filename: str, data: bytes, size: int = 160, overlap: int = 30) -> list[Chunk]:
    name = filename.lower()
    if not name.endswith(SUPPORTED):
        raise ValueError(f"Unsupported file type. Use one of: {', '.join(SUPPORTED)}")

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(data)).pages
        blocks = [(f"page {i}", p.extract_text() or "") for i, p in enumerate(pages, 1)]
    else:
        if name.endswith(".docx"):
            text = _docx_text(data)
        else:
            text = data.decode("utf-8", errors="replace")
            if name.endswith((".html", ".htm")):
                parser = _HTMLText()
                parser.feed(text)
                text = "".join(parser.parts)
        blocks = _sections(text)

    chunks = [Chunk(piece, loc) for loc, body in blocks for piece in _split(body, size, overlap)]
    if not chunks:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    return chunks
