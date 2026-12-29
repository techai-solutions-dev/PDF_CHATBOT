"""PDF parsing, page-aware chunking and hybrid (FAISS + BM25) retrieval."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import faiss
import numpy as np
import pymupdf

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
MAX_PAGES, MAX_CHUNKS = 1500, 8000

# \w alone drops Devanagari vowel signs, so that block is listed (without the danda marks).
_TOKEN = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to was "
    "what when where which who why with does do did about".split()
)
# Must match the WHOLE question: "what does the executive summary say?" is a normal lookup.
_DOC = r"(?:this|the|that)?\s*(?:whole |entire )?(?:pdf|document|file|paper|report|it)"
_OVERVIEW = re.compile(
    r"^\s*(?:please |can you |could you )?(?:"
    rf"(?:summari[sz]e|tl;?dr)(?: {_DOC})?"
    rf"|(?:give (?:me )?)?(?:a |an )?(?:short |brief )?(?:summary|overview)(?: of {_DOC})?"
    rf"|what(?:'s| is) {_DOC} about"
    rf"|(?:what are )?(?:the )?(?:main|key) (?:points|topics|ideas|takeaways)(?: (?:of|in) {_DOC})?"
    r")(?: please)?\s*[?.!]*\s*$",
    re.I,
)
_FOLLOW_UP = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she)\b", re.I)


class PDFError(ValueError):
    """A problem with the uploaded file that the user can act on."""


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int  # physical page number, starting at 1


def extract_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFError("This file could not be opened. It may be damaged or not a PDF.") from exc
    with doc:
        if doc.needs_pass:
            raise PDFError("This PDF is password-protected. Upload an unlocked copy.")
        if doc.page_count > MAX_PAGES:
            raise PDFError(f"This PDF has {doc.page_count} pages; the limit is {MAX_PAGES}.")
        pages = []
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text")  # sort=True would interleave columns
            text = text.replace("\x00", "")
            text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # re-join hyphenated words
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
            if text:
                pages.append((number, text))
    if not pages:
        raise PDFError("No selectable text found. This looks like a scanned PDF; run OCR on it first.")
    return pages


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split into overlapping pieces, preferring paragraph, line, sentence, then word breaks."""
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be smaller than half the chunk size")
    pieces, start = [], 0
    while True:
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", "। ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            return pieces
        start = end - overlap
        if overlap and not text[start - 1].isspace():  # do not begin in the middle of a word
            gap = re.compile(r"\s").search(text, start, end)
            if gap:
                start = gap.end()


def chunk_pages(pages: list[tuple[int, str]]) -> list[Chunk]:
    # Chunks never cross a page, so every citation points to exactly one page.
    return [Chunk(piece, number) for number, text in pages for piece in split_text(text)]


def load_embedder():
    from sentence_transformers import SentenceTransformer  # slow import, so done lazily

    return SentenceTransformer(MODEL_NAME)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class PDFIndex:
    def __init__(self, chunks: list[Chunk], embedder, progress=None, batch_size: int = 64):
        if len(chunks) > MAX_CHUNKS:
            raise PDFError(f"This PDF is too large ({len(chunks)} chunks; limit {MAX_CHUNKS}).")
        self.chunks, self.embedder = chunks, embedder
        self.page_count = len({c.page for c in chunks})

        batches = []
        for i in range(0, len(chunks), batch_size):
            batches.append(self._embed([c.text for c in chunks[i : i + batch_size]]))
            if progress:
                progress(min(1.0, (i + batch_size) / len(chunks)))
        vectors = np.vstack(batches)
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine
        self.index.add(vectors)

        # BM25 keyword index: catches names, codes and numbers that embeddings often miss.
        self.postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, chunk in enumerate(chunks):
            counts = Counter(_tokens(chunk.text))
            lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                self.postings.setdefault(term, []).append((i, freq))
        self.lengths = np.array(lengths, dtype="float32")
        self.avg_length = max(float(self.lengths.mean()), 1.0)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.embedder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.ascontiguousarray(vectors, dtype="float32")

    def _dense(self, query: str, n: int) -> list[int]:
        _, ids = self.index.search(self._embed([query]), min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def _keyword(self, query: str, n: int, k1: float = 1.5, b: float = 0.75) -> list[int]:
        scores: dict[int, float] = {}
        total = len(self.chunks)
        for term in set(_tokens(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (total - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, freq in posting:
                norm = freq + k1 * (1 - b + b * self.lengths[i] / self.avg_length)
                scores[i] = scores.get(i, 0.0) + idf * freq * (k1 + 1) / norm
        return sorted(scores, key=scores.get, reverse=True)[:n]

    def overview(self, k: int = 8) -> list[Chunk]:
        """Evenly spaced chunks, for whole-document questions that similarity search handles badly."""
        picks = np.linspace(0, len(self.chunks) - 1, num=min(k, len(self.chunks)))
        return [self.chunks[i] for i in sorted({int(round(p)) for p in picks})]

    def retrieve(self, question: str, previous_question: str = "", k: int = 5) -> list[Chunk]:
        if is_overview_question(question):
            return self.overview()
        queries = [question]
        if previous_question and (len(question.split()) <= 5 or _FOLLOW_UP.search(question)):
            queries.append(f"{previous_question} {question}")
        fused: dict[int, float] = {}
        for query in queries:  # reciprocal rank fusion of meaning-based and keyword rankings
            for ranking in (self._dense(query, 20), self._keyword(query, 20)):
                for rank, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        return [self.chunks[i] for i in sorted(fused, key=fused.get, reverse=True)[:k]]


def is_overview_question(question: str) -> bool:
    return bool(_OVERVIEW.match(question))


def build_index(pdf_bytes: bytes, embedder, progress=None) -> PDFIndex:
    return PDFIndex(chunk_pages(extract_pages(pdf_bytes)), embedder, progress)