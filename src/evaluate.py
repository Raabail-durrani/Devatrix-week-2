import json
import os
import re
import sys
import time

from assistant import CHUNK_SIZE, SCORE_THRESHOLD, answer_question
from retriever import Retriever, load_corpus

QUESTIONS_FILE = "data/questions.json"
DEV_OUTPUT = "outputs/dev_comparison.json"
FINAL_OUTPUT = "outputs/held_out_results.json"


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def expected_in_top3(question, chunks):
    if not question["expected_sources"]:
        return None
    found = {chunk["source_id"] for chunk in chunks}
    return bool(found & set(question["expected_sources"]))


def run_development():
    """Compare chunk sizes on development questions.
    Retrieval only - no model calls are used here."""
    corpus = load_corpus()
    questions = load_questions()["development"]
    report = {}

    for size in (100, 200):
        retriever = Retriever(corpus, chunk_size=size)
        rows = []
        hits = 0
        checked = 0
        print(f"\n=== Chunk size {size} words ({len(retriever.chunks)} chunks) ===")
        for question in questions:
            chunks = retriever.retrieve(question["question"], top_k=3)
            hit = expected_in_top3(question, chunks)
            if hit is not None:
                checked += 1
                hits += int(hit)
            top = ", ".join(
                f"{c['chunk_id']} {c['score']}" for c in chunks
            )
            print(f"{question['id']} [{question['type']}] "
                  f"expected in top 3: {hit} | {top}")
            rows.append({
                "id": question["id"],
                "question": question["question"],
                "type": question["type"],
                "expected_sources": question["expected_sources"],
                "expected_in_top3": hit,
                "top_chunks": [
                    {"chunk_id": c["chunk_id"], "score": c["score"]}
                    for c in chunks
                ],
            })
        print(f"Expected source in top 3: {hits}/{checked}")
        report[str(size)] = {
            "chunk_count": len(retriever.chunks),
            "expected_in_top3": f"{hits}/{checked}",
            "rows": rows,
        }

    save_json(DEV_OUTPUT, report)
    print(f"\nSaved to {DEV_OUTPUT}")


def run_final():
    """Final evaluation on held-out questions with frozen settings.
    Every answer is saved as soon as it is generated, so rerunning
    never spends model calls on questions already answered."""
    corpus = load_corpus()
    questions = load_questions()["held_out"]
    retriever = Retriever(corpus, chunk_size=CHUNK_SIZE)

    results = []
    if os.path.exists(FINAL_OUTPUT):
        with open(FINAL_OUTPUT, encoding="utf-8") as file:
            results = json.load(file)
    done_ids = {row["id"] for row in results}

    for question in questions:
        if question["id"] in done_ids:
            print(f"{question['id']} already done, skipping")
            continue

        result = answer_question(question["question"], retriever,
                                 threshold=SCORE_THRESHOLD)
        cited = re.findall(r"\[([A-Z]+-\d+)\]", result["answer"])
        retrieved_ids = [c["chunk_id"] for c in result["chunks"]]
        row = {
            "id": question["id"],
            "question": question["question"],
            "type": question["type"],
            "expected_sources": question["expected_sources"],
            "expected_in_top3": expected_in_top3(question, result["chunks"]),
            "top_score": result["top_score"],
            "refused": result["refused"],
            "answer": result["answer"],
            "cited_chunk_ids": cited,
            "citations_from_retrieved": bool(cited) and all(
                c in retrieved_ids for c in cited
            ),
            "top_chunks": [
                {"chunk_id": c["chunk_id"], "score": c["score"]}
                for c in result["chunks"]
            ],
        }
        results.append(row)
        save_json(FINAL_OUTPUT, results)
        print(f"\n{question['id']} [{question['type']}] "
              f"expected in top 3: {row['expected_in_top3']} "
              f"refused: {row['refused']}")
        print(f"Q: {question['question']}")
        print(f"A: {result['answer']}")
        if not result["refused"]:
            time.sleep(6)

    print(f"\nSaved to {FINAL_OUTPUT}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "dev":
        run_development()
    elif mode == "final":
        run_final()
    else:
        print("Use: python src/evaluate.py dev   OR   python src/evaluate.py final")