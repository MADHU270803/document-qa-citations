import sys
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
    """Step 2: overlapping chunks measured in tokens. Metadata is kept."""
    # The embedding model reads at most 512 tokens, so keep chunk_size <= 500
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_size // 8
    )
    return splitter.split_documents(pages)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    pages = extract_pages(path.read_bytes(), path.name)
    chunks = split_pages(pages)
    print(f"Pages with text: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    if chunks:
        print("First chunk:", chunks[0].metadata)
        print(chunks[0].page_content[:300])