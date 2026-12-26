import sys
import uuid
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from ingest import EMBED_MODEL, extract_pages, split_pages

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"normalize_embeddings": True},
    query_encode_kwargs={
        "normalize_embeddings": True,
        "prompt": "Represent this sentence for searching relevant passages: ",
    },
)


def build_store(chunks):
    """Step 3: embed the chunks and put them in an in-memory vector database."""
    return Chroma.from_documents(
        chunks,
        embeddings,
        collection_name=f"docs-{uuid.uuid4().hex}",
        collection_metadata={"hnsw:space": "cosine"},
    )


def retrieve(store, question: str, k: int = 4):
    """Return the top-k (chunk, score) pairs. Higher score = more similar."""
    return store.similarity_search_with_relevance_scores(question, k=k)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    store = build_store(split_pages(extract_pages(path.read_bytes(), path.name)))
    for question in ["How many days of annual leave do I get?",
                     "Who won the 2011 cricket world cup?"]:
        print("\n" + question)
        for doc, score in retrieve(store, question):
            print(f"  page {doc.metadata['page']}  score {score:.3f}")