import os

from dotenv import load_dotenv
from google import genai

from retriever import Retriever, load_corpus

load_dotenv()

# Retrieval settings. These are compared on the development
# questions first, then frozen before the final evaluation.
CHUNK_SIZE = 100
SCORE_THRESHOLD = 0.10
TOP_K = 3

REFUSAL = ("I do not have this information in the documents "
           "I can search, so I cannot answer that.")


def build_prompt(question, chunks):
    passages = "\n\n".join(
        f"[{chunk['chunk_id']}] {chunk['text']}" for chunk in chunks
    )
    return f"""Hey Gemini, I am giving you a question and 3 passages from university documents. Please answer the question using only these passages. Do not use your own knowledge and do not guess anything. With every fact in your answer, write the passage ID it came from, like [CAL-1]. If the passages do not have the answer, clearly say that you do not have this information. Keep your answer short and simple.

Passages:
{passages}

Question: {question}"""


def answer_question(question, retriever, threshold=SCORE_THRESHOLD):
    chunks = retriever.retrieve(question, top_k=TOP_K)
    top_score = chunks[0]["score"] if chunks else 0.0

    # Not enough evidence: refuse clearly, without calling the model.
    if top_score < threshold:
        return {
            "question": question,
            "answer": REFUSAL,
            "refused": True,
            "top_score": top_score,
            "chunks": chunks,
        }

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    model = os.getenv("GEMINI_MODEL_ID", "gemini-3.6-flash")
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(question, chunks),
    )
    return {
        "question": question,
        "answer": response.text.strip(),
        "refused": False,
        "top_score": top_score,
        "chunks": chunks,
    }


if __name__ == "__main__":
    retriever = Retriever(load_corpus(), chunk_size=CHUNK_SIZE)
    demo_questions = [
        "What happens if I miss the fall registration deadline?",
        "How much are the hostel fees?",
    ]
    for question in demo_questions:
        result = answer_question(question, retriever)
        print(f"\nQ: {question}")
        print(f"Top score: {result['top_score']}  Refused: {result['refused']}")
        print(f"A: {result['answer']}")