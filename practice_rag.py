import os

from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_id = os.getenv("GEMINI_MODEL_ID", "gemini-3.6-flash")

if not api_key:
    raise SystemExit("Error: API key not found. Check .env file.")

passages = [
    {"id": "S1", "text": "The university library is open from 8 am to 10 pm on weekdays. On weekends the library closes early at 6 pm."},
    {"id": "S2", "text": "Students must register for courses before the registration deadline. Late registration is allowed for one week with a fee."},
    {"id": "S3", "text": "The hostel office assigns rooms to new students in August. Hostel fees are paid at the start of each semester."},
    {"id": "S4", "text": "Scholarship applications open in September. Students with a GPA above 3.5 can apply for the merit scholarship."},
    {"id": "S5", "text": "Final exams are held in December and May. Students must bring their university ID card to the exam hall."},
]

question = "When does the library close on weekends?"

texts = [p["text"] for p in passages]
vectorizer = TfidfVectorizer()
passage_vectors = vectorizer.fit_transform(texts)
question_vector = vectorizer.transform([question])

scores = cosine_similarity(question_vector, passage_vectors)[0]
ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)

print(f"Question: {question}\n")
print("All passages ranked by score:")
for i in ranked:
    print(f"  {passages[i]['id']}: {scores[i]:.3f}")

top_two = ranked[:2]
selected = [passages[i] for i in top_two]
print("\nTop 2 passages sent to the model:")
for p in selected:
    print(f"  [{p['id']}] {p['text']}")

evidence = "\n".join(f"[{p['id']}] {p['text']}" for p in selected)
prompt = f"""Answer the question using ONLY the passages below.
Do not use outside knowledge. At the end of your answer, write the source ID(s) you used, like [S1].

Passages:
{evidence}

Question: {question}"""

client = genai.Client(api_key=api_key)
response = client.models.generate_content(model=model_id, contents=prompt)
print("\nModel answer:")
print(response.text)