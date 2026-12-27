import sys
from bisect import bisect_right
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)


def extract_pages(data: bytes, file_name: str) -> list[Document]:
    """Step 1: one Document per PDF page, with file name and page number."""
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:
                pages.append(Document(
                    page_content=text,
                    metadata={"file": file_name, "page": number},
                ))
    return pages


def split_pages(pages: list[Document], chunk_size: int = 100) -> list[Document]:
    """Step 2: overlapping chunks that may cross pages. Records the page range."""
    # The embedding model reads at most 512 tokens, so keep chunk_size <= 500
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_size // 8
    )
    files = {}
    for page in pages:
        files.setdefault(page.metadata["file"], []).append(page)

    chunks = []
    for name, file_pages in files.items():
        text, starts = "", []
        for page in file_pages:
            starts.append(len(text))  # where this page begins in the joined text
            text += page.page_content + "\n"

        def page_at(position):
            return file_pages[bisect_right(starts, position) - 1].metadata["page"]

        start = -1
        for piece in splitter.split_text(text):
            found = text.find(piece, start + 1)
            if found != -1:
                start = found
            chunks.append(Document(
                page_content=piece,
                metadata={"file": name, "page": page_at(start),
                          "last_page": page_at(start + len(piece) - 1)},
            ))
    return chunks


if __name__ == "__main__":
    path = Path(sys.argv[1])
    pages = extract_pages(path.read_bytes(), path.name)
    chunks = split_pages(pages)
    crossing = [c for c in chunks if c.metadata["last_page"] != c.metadata["page"]]
    print(f"Pages with text: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Chunks crossing pages: {len(crossing)}")
    if crossing:
        print("Example:", crossing[0].metadata)
        print(crossing[0].page_content)