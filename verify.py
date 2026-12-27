import re

from store import embeddings

MIN_SUPPORT = 0.6  # starting value: below this, warn the reader


def sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.!?])\s+", flat) if s]


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def check_citations(answer: str, chunks: list) -> list[dict]:
    """For each [n] in the answer, find the source sentence closest to the claim."""
    checks = []
    for match in re.finditer(r"\[(\d+)[^\]]*\]", answer):
        n = int(match.group(1))
        before = re.sub(r"\[\d+[^\]]*\]|\*", "", answer[:match.start()])
        claims = sentences(before)
        if not claims or not 1 <= n <= len(chunks):
            continue
        claim, source = claims[-1], chunks[n - 1][0].page_content
        options = sentences(source)
        vectors = embeddings.embed_documents([claim] + options)
        scores = [sum(a * b for a, b in zip(vectors[0], v)) for v in vectors[1:]]
        best = max(range(len(options)), key=scores.__getitem__)
        missing = numbers(claim) - numbers(source)
        checks.append({"n": n, "sentence": options[best], "score": scores[best],
                       "missing": sorted(missing),
                       "ok": scores[best] >= MIN_SUPPORT and not missing})
    return checks


if __name__ == "__main__":
    from langchain_core.documents import Document

    source = Document(page_content="Each employee receives 24 days of paid annual "
                                   "leave per year.\nSick leave is 10 days per year.")
    for answer in ["You get 24 days of annual leave. [1]",
                   "You get 30 days of annual leave. [1]"]:
        print(answer)
        for check in check_citations(answer, [(source, 1.0)]):
            print("  ", check)