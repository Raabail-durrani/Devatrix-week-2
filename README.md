# University Information Assistant — Document Search and Grounded Answers (RAG)

Devatrix Technologies Engineering Fellowship, Week 2 task.

This is an **unofficial practice assistant** built for learning. It is
not affiliated with MIT. It answers questions only from a small fixed
corpus of short factual summaries based on three public MIT Registrar
pages, and it shows citations for its answers. When the documents do
not contain the answer, it refuses clearly instead of guessing.

## How it works

1. The corpus (`data/corpus.json`) holds 7 summary sections from
   three sources: REG (registration information), CAL (academic
   calendar), and KEY (key dates). See `data/source_manifest.md` for
   URLs, sections used, and the access date.
2. Each source is split into 100-word chunks with a 20-word overlap.
3. Chunks are indexed with TF-IDF and ranked by cosine similarity
   (CPU only, no paid embeddings or hosted vector database).
4. The top 3 chunks are sent to the Gemini model with instructions to
   answer only from those passages and cite chunk IDs like [CAL-1].
5. If the best chunk score is below the threshold (0.10), the
   assistant refuses without calling the model.

Settings (chunk size 100, threshold 0.10) were compared on 10
development questions and frozen before the final evaluation on 10
held-out questions. Details are in `reports/comparison_report.md`.

## Project structure

```
data/
  corpus.json            corpus sections with source IDs
  source_manifest.md     source URLs, sections, access date
  questions.json         10 development + 10 held-out questions
src/
  retriever.py           chunking, TF-IDF index, top-3 retrieval
  assistant.py           threshold, refusal, grounded answer prompt
  evaluate.py            development comparison + final evaluation
outputs/
  dev_comparison.json    chunk size comparison results
  held_out_results.json  final evaluation answers and checks
reports/
  comparison_report.md   comparison, frozen settings, results, limits
practice_rag.py          practice step with 5 sample passages
```

## Setup

```
pip install -r requirements.txt
```

Create a local `.env` file (never commit it) based on `.env.example`:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL_ID=gemini-3.6-flash
```

## Run

Practice step (top 2 passages from 5 samples):

```
python practice_rag.py
```

Retrieval check at both chunk sizes:

```
python src/retriever.py
```

Assistant demo (one supported, one unsupported question):

```
python src/assistant.py
```

Development comparison (retrieval only, no model calls):

```
python src/evaluate.py dev
```

Final held-out evaluation (answers are saved one by one, so rerunning
continues where it stopped):

```
python src/evaluate.py final
```

## Sample output

```
Q: What happens if I miss the fall registration deadline?
Top score: 0.279  Refused: False
A: If you miss the fall registration deadline of Friday 11 September, you have to pay a $50 late fee [CAL-1].

Q: How much are the hostel fees?
Top score: 0.0  Refused: True
A: I do not have this information in the documents I can search, so I cannot answer that.
```

## Results

- Development set: expected source in top 3 for 9/9 questions at
  both 100-word and 200-word chunks; 100 words chosen for more
  focused chunks and a safer score margin.
- Held-out set: expected source in top 3 for 9/9 supported and
  ambiguous questions; the unsupported question was refused
  correctly with no model call; all 9 answers carried citations and
  every fact matched the corpus. The ambiguous question was answered
  for both terms with citations.

## Known limits

- Very small corpus (7 sections), so results show the method rather
  than large-scale performance.
- TF-IDF matches words, not meaning; differently worded questions
  can score low.
- Ambiguous questions without a term may be answered for one term
  or both instead of asking for clarification.
- Information is from the source pages as accessed on
  12 December 2026 and may change; see the originals for current
  information.