# Comparison Report — Document Search and Grounded Answers (RAG)

## What was built

A small University Information Assistant that answers questions only
from a fixed corpus, not from the model's own memory. The corpus is
short factual summaries, written in our own words, based on three
public MIT Registrar pages (registration information, academic
calendar, key dates). Full source details are in
`data/source_manifest.md`. This is an unofficial practice assistant
and is not affiliated with MIT.

The flow is: split the corpus into word chunks, index the chunks with
TF-IDF (CPU only, no paid embeddings or hosted vector database),
retrieve the top 3 chunks for a question, and send only those chunks
to the model with instructions to answer from them and cite chunk IDs
like [CAL-1]. If the best chunk score is below a threshold, the
assistant refuses clearly without calling the model.

## Practice step

Before the real corpus, a practice file (`practice_rag.py`) used 5
sample passages. TF-IDF retrieval put the library passage first, the
top 2 passages were sent to the model, and the answer came back with
the correct citation [S1].

## Chunk size comparison (development questions)

Two chunk sizes were compared on 10 development questions
(8 supported, 1 unsupported, 1 ambiguous), using retrieval only.
Chunks overlap by 20 words so facts on a boundary are not cut.

| Chunk size | Chunks created | Expected source in top 3 | Weakest supported top score | Unsupported top score |
|---|---|---|---|---|
| 100 words | 7 | 9/9 | 0.152 | 0.0 |
| 200 words | 4 | 9/9 | 0.104 | 0.0 |

Both sizes found the expected source in the top 3 for every
supported and ambiguous question. Chunk size 100 was still chosen,
for two reasons. First, at 200 words there are only 4 chunks in
total, so "top 3" selects almost everything and the passages sent to
the model are less focused. Second, the weakest supported question
scored 0.152 at 100 words but only 0.104 at 200 words, so 100 words
leaves a safer gap above the unsupported score of 0.0.

One fix mattered a lot: common English words are ignored during
TF-IDF (`stop_words="english"`). Before this, the unsupported
question "How much are the hostel fees?" scored 0.221 because words
like "how" and "much" matched everywhere. After the fix it scored
0.0, which is correct — the corpus contains nothing about hostels.

## Frozen settings

Settings were frozen after the development comparison and before the
final evaluation, and were not changed afterwards:

- Chunk size: 100 words (20-word overlap)
- Retrieval: TF-IDF + cosine similarity, top 3 chunks
- Score threshold: 0.10 (below this, refuse without a model call)
- The threshold sits between the unsupported score (0.0) and the
  weakest supported development score (0.152).

## Final evaluation (held-out questions)

The 10 held-out questions (8 supported, 1 unsupported, 1 ambiguous)
were not used for any setting decision. Results with the frozen
settings:

| ID | Type | Expected source in top 3 | Refused | Answer supported, with citations |
|---|---|---|---|---|
| H1 | supported | Yes | No | Yes — fall Add Date Friday 9 October [CAL-1] |
| H2 | supported | Yes | No | Yes — meet advisor on or before Registration Day [REG-1] [REG-2] |
| H3 | supported | Yes | No | Yes — spring break starts Monday 22 March [CAL-2] [CAL-3] |
| H4 | supported | Yes | No | Yes — $50 late fee [CAL-2] |
| H5 | supported | Yes | No | Yes — MLK Day Monday 18 January [KEY-1] [KEY-2] |
| H6 | supported | Yes | No | Yes — MIT may stop registration [REG-1] |
| H7 | supported | Yes | No | Yes — spring classes Monday 1 February [KEY-2] [CAL-2] |
| H8 | supported | Yes | No | Yes — Commencement activities 26 to 28 May [KEY-2] |
| H9 | unsupported | — | Yes | Correct refusal, no model call |
| H10 | ambiguous | Yes | No | Yes — both terms given with citations |

Summary:

- Expected source in top 3: **9/9** supported and ambiguous
  questions.
- Unsupported question: **refused correctly (1/1)**, before any
  model call.
- All 9 generated answers included citations to retrieved chunks,
  and every fact was checked against the corpus and matched.
- The ambiguous question ("When do final exams start?") was answered
  for both terms — Fall 2026: Monday 14 December [CAL-1] [KEY-1];
  Spring: Friday 14 May [CAL-3] — instead of guessing one term.

Full answers, scores, and retrieved chunks are saved in
`outputs/held_out_results.json`. The development comparison is in
`outputs/dev_comparison.json`.

## Example answers

Supported question:

> Q: What happens if I miss the fall registration deadline?
> A: If you miss the fall registration deadline of Friday 11
> September, you have to pay a $50 late fee [CAL-1].

Unsupported question (refused before any model call, top score 0.0):

> Q: How much are the hostel fees?
> A: I do not have this information in the documents I can search,
> so I cannot answer that.

## Known limits

- The corpus is very small (7 summary sections, about 460 words), so
  chunk size differences are smaller than they would be on a large
  document collection.
- TF-IDF matches words, not meaning. A question using very different
  words from the corpus can score low even when the answer exists.
- Some dates appear on both the calendar and key dates pages, so
  those questions accept either source as correct.
- Ambiguous questions that do not name a term may be answered for
  one term or both; the assistant does not ask a clarifying question
  yet.
- Dates are from the pages as accessed on 12 December 2026 and are
  subject to change on the original site.