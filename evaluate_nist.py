import csv
import json
import statistics
import sys
import time
from pathlib import Path

from groq import Groq

from ingest import extract_pages, split_pages
from rag import REFUSAL, answer
from store import build_store

PDF = Path("nist.pdf")
JUDGE_MODEL = "openai/gpt-oss-120b"
PAUSE = 12  # seconds between questions, to stay inside free-tier limits


def with_retry(function):
    for attempt in range(5):
        try:
            return function()
        except Exception as error:
            if attempt == 4:
                raise
            print("  waiting 60s:", str(error)[:120])
            time.sleep(60)


def judge(question, expected, reply, context):
    prompt = f"""Grade the answer. Return JSON with keys faithful, relevant, correct (each 0 or 1).
faithful: every claim is supported by the context.
relevant: the answer addresses the question.
correct: the answer agrees with the expected answer.

Context:
{context}

Question: {question}
Expected answer: {expected}
Answer: {reply}"""
    response = Groq().chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    return json.loads(response.choices[0].message.content)


def evaluate(size, questions, pages):
    chunks = split_pages(pages, size)
    store = build_store(chunks)
    rows = []
    for number, q in enumerate(questions, start=1):
        result = with_retry(lambda: answer(store, q["question"]))
        hit_pages = [range(d.metadata["page"], d.metadata["last_page"] + 1) for d, _ in result["chunks"]]
        answerable = q["page"] != "0"
        refused = result["answer"].startswith(REFUSAL)
        row = {"chunk_size": size, "question": q["question"], "answer": result["answer"],
               "top_score": round(result["chunks"][0][1], 3),
               "hit@1": int(int(q["page"]) in hit_pages[0]) if answerable else "",
               "hit@4": int(any(int(q["page"]) in r for r in hit_pages)) if answerable else "",
               "faithful": "", "relevant": "",
               "correct": int(refused and not answerable),
               "latency_s": round(result["latency"], 2), "cost_usd": result["cost"]}
        if not refused:
            context = "\n\n".join(d.page_content for d, _ in result["chunks"])
            grade = with_retry(lambda: judge(q["question"], q["expected"],
                                             result["answer"], context))
            row.update(faithful=grade["faithful"], relevant=grade["relevant"],
                       correct=grade["correct"] if answerable else 0)
        rows.append(row)
        print(f"  [{size}] {number}/{len(questions)} correct={row['correct']}")
        time.sleep(PAUSE)
    return len(chunks), rows


def average(rows, key):
    values = [r[key] for r in rows if r[key] != ""]
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [100, 200, 400]
    with open("nist_questions.csv", encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))
    pages = extract_pages(PDF.read_bytes(), PDF.name)

    summary = []
    for size in sizes:
        count, rows = evaluate(size, questions, pages)
        with open(f"nist_results_{size}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        summary.append(
            f"size {size} ({count} chunks): hit@1 {average(rows, 'hit@1'):.0%}  "
            f"hit@4 {average(rows, 'hit@4'):.0%}  correct {average(rows, 'correct'):.0%}  "
            f"faithful {average(rows, 'faithful'):.0%}  relevant {average(rows, 'relevant'):.0%}  "
            f"median latency {statistics.median(r['latency_s'] for r in rows):.2f}s  "
            f"avg cost ${average(rows, 'cost_usd'):.6f}")
        print(summary[-1])

    print("\n" + "\n".join(summary))