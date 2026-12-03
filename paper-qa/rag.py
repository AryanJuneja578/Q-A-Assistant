from pathlib import Path
from typing import TypedDict

import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PageText(TypedDict):
    """Text and its location in the original PDF."""

    text: str
    source: str
    page: int


def load_pages(pdf_path: str | Path) -> list[PageText]:
    """Extract text and one-based page numbers from a PDF."""
    path = Path(pdf_path)
    with fitz.open(path) as document:
        return [
            PageText(text=page.get_text(), source=path.name, page=number)
            for number, page in enumerate(document, start=1)
        ]


def chunk_pages(
    pages: list[PageText], chunk_size: int = 300, overlap: int = 50
) -> list[PageText]:
    """Split each page by token count and preserve its source and page number."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        disallowed_special=(),
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return [
        PageText(text=chunk, source=page["source"], page=page["page"])
        for page in pages
        for chunk in splitter.split_text(page["text"])
    ]


if __name__ == "__main__":
    papers = Path(__file__).parent / "papers"
    pdfs = sorted(p for p in papers.iterdir() if p.suffix.lower() == ".pdf" and p.is_file())
    if not pdfs:
        print("No PDFs found in papers/.")
    for index, pdf in enumerate(pdfs):
        pages = load_pages(pdf)
        chunks = chunk_pages(pages)
        print(f"{pdf.name}: pages={len(pages)}, chunks={len(chunks)}")
        if index == 0:
            for chunk in chunks[:3]:
                print(f"{chunk['source']}, page {chunk['page']}: {chunk['text'][:200]}")
