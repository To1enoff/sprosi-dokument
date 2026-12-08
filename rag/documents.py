"""Extract text while retaining PDF page numbers or TXT line ranges."""

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
import re

import pymupdf

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 300
MAX_CHARS = 1150
TARGET_OVERLAP = 180
CONTEXT_CHARS = 280
PARAGRAPH = re.compile(r"\S.*?(?=\n[^\S\n]*\n|\Z)", re.S)


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Fragment:
    id: str
    document_id: str
    filename: str
    text: str
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    adjacent_before: str = ""
    adjacent_after: str = ""

    @property
    def location(self):
        if self.page is not None:
            return f"стр. {self.page}"
        if self.line_start == self.line_end:
            return f"строка {self.line_start}"
        return f"строки {self.line_start}–{self.line_end}"


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    media_type: str
    content: bytes
    fragments: tuple[Fragment, ...]
    pages_without_text: tuple[int, ...] = ()


def document_id(filename, content):
    return sha256(filename.encode("utf-8") + b"\0" + content).hexdigest()


def paragraph_spans(text):
    """Keep short paragraphs intact and overlap windows within long ones."""
    for match in PARAGRAPH.finditer(text):
        start = match.start()
        stop = match.start() + len(match.group().rstrip())
        while stop - start > MAX_CHARS:
            boundary = start + MAX_CHARS
            sentence_ends = list(re.finditer(r"[.!?…](?=\s)", text[start:boundary]))
            if sentence_ends and sentence_ends[-1].end() >= MAX_CHARS // 2:
                end = start + sentence_ends[-1].end()
            else:
                spaces = list(re.finditer(r"\s+", text[start:boundary]))
                end = start + spaces[-1].start() if spaces else boundary
                if end - start < MAX_CHARS // 2:
                    end = boundary
            yield start, end
            start = end - TARGET_OVERLAP
            while start < end and not text[start - 1].isspace():
                start += 1
            while start < stop and text[start].isspace():
                start += 1
        if start < stop:
            yield start, stop


def pdf_page_text(page):
    parts = []
    previous = None
    for block in page.get_text("blocks", sort=True):
        if block[6] != 0 or not block[4].strip():
            continue
        x, top, _, bottom, text, *_ = block
        if previous is not None:
            prior_x, prior_top, _, prior_bottom, *_ = previous
            gap = top - prior_bottom
            line_height = max(bottom - top, min(prior_bottom - prior_top, 17))
            same_paragraph = abs(x - prior_x) <= 18 and -2 <= gap <= min(line_height, 14)
            parts.append("\n" if same_paragraph else "\n\n")
        parts.append(text.strip())
        previous = block
    return "".join(parts)


def source_passages(text, page=None):
    newlines = [match.start() for match in re.finditer("\n", text)] if page is None else []
    for start, end in paragraph_spans(text):
        left = max(0, start - CONTEXT_CHARS)
        right = end + CONTEXT_CHARS
        before = ("…" if left else "") + text[left:start]
        after = text[end:right] + ("…" if right < len(text) else "")
        line_start = bisect_right(newlines, start) + 1 if page is None else None
        line_end = bisect_right(newlines, end - 1) + 1 if page is None else None
        yield text[start:end], page, line_start, line_end, before, after


def extract_document(filename, content):
    filename = PurePosixPath(filename.replace("\\", "/")).name
    if len(content) > MAX_FILE_BYTES:
        raise DocumentError("Размер файла превышает 20 МБ.")
    key = document_id(filename, content)
    passages = []
    pages_without_text = []
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix == ".pdf":
        media_type = "application/pdf"
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentError("PDF защищён паролем.")
                if len(pdf) > MAX_PDF_PAGES:
                    raise DocumentError("В PDF больше 300 страниц.")
                for page in pdf:
                    page_text = pdf_page_text(page)
                    number = page.number + 1
                    if not page_text.strip():
                        pages_without_text.append(number)
                    passages.extend(source_passages(page_text, number))
        except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
            if isinstance(error, DocumentError):
                raise
            raise DocumentError("Не удалось прочитать PDF.") from error
        if not passages:
            raise DocumentError("В PDF нет текстового слоя. Для сканов требуется распознавание текста (OCR).")
    elif suffix == ".txt":
        media_type = "text/plain"
        try:
            text = "\n".join(content.decode("utf-8-sig").splitlines())
        except UnicodeDecodeError as error:
            raise DocumentError("Сохраните TXT в кодировке UTF-8.") from error
        passages.extend(source_passages(text))
        if not passages:
            raise DocumentError("В TXT нет текста.")
    else:
        raise DocumentError("Поддерживаются PDF и TXT.")
    fragments = tuple(
        Fragment(f"{key}-{number}", key, filename, *passage)
        for number, passage in enumerate(passages, 1)
    )
    return Document(key, filename, media_type, content, fragments, tuple(pages_without_text))


def single_page_pdf(content, page):
    with pymupdf.open(stream=content, filetype="pdf") as original, pymupdf.open() as excerpt:
        excerpt.insert_pdf(original, from_page=page - 1, to_page=page - 1)
        return excerpt.tobytes(garbage=3, deflate=True)
