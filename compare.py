import csv
import math
import re
from collections import Counter
from pathlib import Path

from ingest import extract_pages, split_pages
from store import build_store


def words(text):
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def keyword_search(chunks, question, k=20):
    """BM25: rewards chunks that share rare words with the question."""
    docs = [Counter(words(c.page_content)) for c in chunks]
    average = sum(sum(d.values()) for d in docs) / len(docs)
    found = Counter(w for d in docs for w in d)
    scores = []
    for i, doc in enumerate(docs):
        length = sum(doc.values())
        score = 0.0
        for w in set(words(question)):
            if doc[w]:
                rarity = math.log(1 + (len(docs) - found[w] + 0.5) / (found[w] + 0.5))
                score += rarity * doc[w] * 2.5 / (doc[w] + 1.5 * (0.25 + 0.75 * length / average))
        scores.append((score, i))
    return [chunks[i] for score, i in sorted(scores, reverse=True)[:k] if score > 0]


def hybrid_search(store, chunks, question):
    """Merge both rankings: a chunk ranked high in either one moves up."""
    total, lookup = Counter(), {}
    for ranking in (store.similarity_search(question, k=20),
                    keyword_search(chunks, question)):
        for rank, doc in enumerate(ranking):
            key = (doc.metadata["page"], doc.page_content)
            total[key] += 1 / (60 + rank)
            lookup[key] = doc
    return [lookup[key] for key, _ in total.most_common(20)]


with open("nist_questions.csv", encoding="utf-8-sig") as f:
    questions = [q for q in csv.DictReader(f) if q["page"] != "0"]
pdf = Path("nist.pdf")
pages = extract_pages(pdf.read_bytes(), pdf.name)

for size in (100, 200):
    chunks = split_pages(pages, size)
    store = build_store(chunks)
    for name in ("vector", "hybrid"):
        for k in (4, 8):
            missed = []
            for number, q in enumerate(questions, start=1):
                if name == "vector":
                    docs = store.similarity_search(q["question"], k=k)
                else:
                    docs = hybrid_search(store, chunks, q["question"])[:k]
                if int(q["page"]) not in [d.metadata["page"] for d in docs]:
                    missed.append(number)
            hits = len(questions) - len(missed)
            print(f"size {size} {name} k={k}: {hits}/{len(questions)} missed {missed}")