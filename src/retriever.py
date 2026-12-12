import json
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_FILE = "data/corpus.json"


def load_corpus(path=CORPUS_FILE):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def chunk_text(text, chunk_size, overlap=20):
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(corpus, chunk_size):
    """Join each source's sections into one document, then split it
    into word chunks. Every chunk keeps its source ID."""
    by_source = defaultdict(list)
    for section in corpus:
        by_source[section["source_id"]].append(section["text"])

    chunks = []
    for source_id, texts in by_source.items():
        document = " ".join(texts)
        for index, chunk in enumerate(chunk_text(document, chunk_size)):
            chunks.append({
                "chunk_id": f"{source_id}-{index + 1}",
                "source_id": source_id,
                "text": chunk,
            })
    return chunks


class Retriever:
    def __init__(self, corpus, chunk_size=100):
        self.chunk_size = chunk_size
        self.chunks = build_chunks(corpus, chunk_size)
        # Ignore common English words (how, much, are...) so that
        # only meaningful words affect the score.
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.vectors = self.vectorizer.fit_transform(
            [chunk["text"] for chunk in self.chunks]
        )

    def retrieve(self, question, top_k=3):
        question_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(question_vector, self.vectors)[0]
        ranked = sorted(range(len(self.chunks)),
                        key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked[:top_k]:
            result = dict(self.chunks[i])
            result["score"] = round(float(scores[i]), 3)
            results.append(result)
        return results


if __name__ == "__main__":
    corpus = load_corpus()
    test_questions = [
        "What happens if I miss the fall registration deadline?",
        "When is spring break?",
        "How much are the hostel fees?",
    ]
    for size in (100, 200):
        retriever = Retriever(corpus, chunk_size=size)
        print(f"\n=== Chunk size {size} words: {len(retriever.chunks)} chunks ===")
        for question in test_questions:
            print(f"\nQ: {question}")
            for result in retriever.retrieve(question):
                print(f"  {result['chunk_id']}  score {result['score']}")