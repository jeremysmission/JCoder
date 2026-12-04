# Document libraries

A library is a searchable index built from your own documents: textbooks,
handbooks, slide decks, papers, notes. JCoder answers from it with numbered
sources that name the document, section and page.

Building and searching a library needs no model server and no GPU. A chat
model is only used when you ask a question with `ask` or the agent.

## Quick start

```
python main.py library add D:/books D:/course-slides --name reference
python main.py library list --name reference
python main.py library search "why does the simple range equation overestimate range" --name reference
python main.py ask "..." --index-name reference
```

| Command | What it does |
|---|---|
| `library add PATH... --name N` | Add files or folders. Safe to repeat: unchanged files are skipped and a changed file replaces its earlier version. Sources are only read. |
| `library list [--name N]` | The libraries, or the documents in one, with page and passage counts and warnings. |
| `library search QUERY --name N` | Show the passages a question retrieves. `--plain` shows raw ranked hits, `--json` is for scripts. |
| `library eval --name N --questions FILE` | Measure retrieval on a question file. |
| `library embed --name N` | Optional: add vectors for hybrid search. Loads the embedding model. Resumable. |
| `library remove SELECTOR --name N` | Remove documents by title, path or id. |

`library search` also reads the code and knowledge indexes built by `ingest`
and `ingest-corpus` (for example `--name python_docs`), by keyword and without
a model. Those indexes have no sections, pages or neighbouring passages, so
hits are shown as they rank.

The index is one file, `data/indexes/<name>.fts5.db` (plus `<name>.vec.faiss`
after `embed`). `data/` is not tracked by git. The agent's federated search
picks a library up automatically because it lives in the index folder.

### File types

PDF, Word (`.docx`), PowerPoint (`.pptx`, `.ppt`), EPUB, OpenDocument,
Markdown and plain text. Archives are listed in the report and not opened.
Install the parsers with `pip install -e ".[ingest]"`.

### Versions of the same document

Folders of course material usually hold several copies of one file
(`notes_v2.pdf`, `notes_final.pdf`, `notes (1).pdf`). By default only the
newest copy of each is indexed, so an answer does not quote a superseded
slide. `--all-versions` keeps every copy.

## What happens to a document

1. **Parsing with structure.** Headings, paragraphs, lists, tables, captions
   and code are told apart, from the PDF's bookmarks when it has them and from
   font size and numbering when it does not. Repeated page headers and footers
   are dropped, two-column pages are read in column order, and hyphenated line
   breaks are joined.
2. **Font repair.** Some PDFs carry fonts without a character map, so their
   text extracts as glyph numbers ("4HE" for "The", digits missing). Three
   common glyph orders are recognised and decoded, including symbol fonts
   (Greek letters and operators). A font that matches none is left out and
   reported, because its text would only add noise to the index.
3. **Chunking by section.** Passages follow section boundaries and are not cut
   mid-sentence. Tables and code stay whole. Each passage carries its place in
   the document as a breadcrumb, for example
   `Handbook > Chapter 2 MTI Radar > 2.14 Adaptive MTI`, and its page range.
4. **Indexing.** Passage text and breadcrumb go into a SQLite FTS5 index with
   stemming. The breadcrumb is a separate, more heavily weighted column: a
   question word in a section title says more than the same word once in the
   body. Abbreviations defined in the text ("pulse repetition frequency
   (PRF)") are collected into a per-library glossary.
5. **Quality report.** Each document gets a text-quality score. Scans with no
   text layer, badly recognised scans and documents with unreadable fonts are
   listed under "needs attention" with the reason.

## What happens to a question

1. **Plain keyword search** over the question's content words (BM25).
2. **Expanded search** as a second opinion: the same words plus a bonus for
   question words found close together, plus abbreviations spelled out and
   long forms shortened from the glossary. The two rankings are fused with the
   expanded one at half weight (`core/query_processing.py`).
3. **Vectors**, when the library has them, are fused with the keyword ranking.
4. **Selection.** Near-duplicate passages are removed and the rest are chosen
   for relevance and variety (MMR), so five results are not five copies of one
   paragraph.
5. **Neighbours.** Each chosen passage is joined with the passage before and
   after it in the same section, up to a size limit, so the model reads a
   complete argument and not a fragment.
6. **Ordering and labels.** Passages are numbered and labelled with document,
   section and pages. The strongest go first and last in the prompt, where
   models attend best. The answer cites them as `[1]`, `[2]`, and `ask` prints
   the source table.

Settings are under `retrieval:` in `config/default.yaml`: `context_builder`,
`mmr_lambda`, `neighbor_window`, `max_passage_chars`, `context_order`,
`local_rerank`.

## Measured effect

Measured in December 2026 on a technical library of 287 documents (textbooks,
handbooks, slide decks, papers; 89,827 passages) with 62 questions written from
sampled passages and reworded the way a reader would ask. Keyword search only,
no vectors, no chat model. "First" is the share of questions whose right
passage came back first; "top 5" and "top 10" likewise; "text" is the average
number of characters returned for ten results.

| Configuration | First | Top 5 | Top 10 | MRR | Text |
|---|---|---|---|---|---|
| Full pipeline (defaults) | 0.60 | 0.81 | 0.85 | 0.68 | 19,800 |
| Bare keyword search | 0.31 | 0.66 | 0.69 | 0.44 | 9,200 |
| No neighbouring passages | 0.35 | 0.68 | 0.79 | 0.49 | 8,800 |
| Neighbours two each side | 0.60 | 0.85 | 0.87 | 0.69 | 29,100 |
| Section titles not searched | 0.53 | 0.74 | 0.82 | 0.62 | 21,000 |
| Section titles weighted x4 | 0.58 | 0.82 | 0.87 | 0.67 | 19,400 |
| No query expansion | 0.58 | 0.79 | 0.85 | 0.67 | 19,700 |
| Expanded query alone, not fused | 0.44 | 0.79 | 0.84 | 0.57 | 19,000 |
| No variety selection | 0.60 | 0.81 | 0.85 | 0.68 | 19,600 |

How to read it:

- **Searching section titles** and **joining neighbours** are the two changes
  that matter. Neighbours also double the text returned: the full pipeline's
  top 5 finds about as much as plain search's top 10 for the same amount of
  text. The gain is that the right material arrives first and in one piece.
- **Query expansion** is worth about one question in 62 when fused, which is
  inside the noise. Used alone, as it first was, it cost ten first-place
  answers: glossary pages and common word pairs outranked the passage that
  answered the question. It is kept, fused, because it does find passages
  that only use the abbreviation.
- **Variety selection** made no measurable difference on this set, which has
  one right passage per question and so does not test for duplicates.
- With 62 questions one question is 1.6 points. Differences of two or three
  points are not evidence.

Not measured: vectors (hybrid search), the local reranker (no model file was
on the test machine) and answer quality with a chat model.

### Measuring your own library

Write a question file, one JSON object per line:

```
{"question": "What limits the range of a pulse radar?", "expect": ["maximum unambiguous range"]}
{"question": "...", "expect": ["a fragment", "another acceptable fragment"], "doc": "part of the title"}
```

`expect` is text the right passage must contain. Reword the question; do not
copy the passage's own sentence, or keyword search will look better than it
is. Then:

```
python main.py library eval --name reference --questions questions.jsonl --show-misses
python main.py library eval --name reference --questions questions.jsonl --ablation
```

`--ablation` prints the table above for your library. The code is in
`evaluation/retrieval_metrics.py`.

## Limits

- **Equations** from PDFs come out as approximate text. Faithful mathematics
  needs a vision-based converter, which this pipeline does not use.
- **Scanned pages** without a text layer are skipped unless `--ocr` is given
  and the `tesseract` program is installed. Poorly recognised scans are
  indexed as they are and flagged.
- **Fonts without a character map** in a glyph order other than the three
  handled are dropped and reported.
- **Headings** in PDFs without bookmarks are inferred, and a running header
  or an author line is occasionally taken for one.
- **Figures** are represented by their captions only.

## Recency

Reference libraries are not aged: an old textbook is not a worse textbook.
Recency bias applies to the indexes whose content does age, such as what the
agent has learned and research feeds, and is set in `config/memory.yaml` under
`federated_search.recency`. Between two passages of similar relevance the
newer one ranks first; a clearly better old passage still wins. Indexes
without stored dates use the order their rows were added in.

## Papers consulted for the design

Rank fusion, chunking with document context, neighbour expansion and
result ordering follow published work on retrieval pipelines:

- https://arxiv.org/abs/2210.11934
- https://arxiv.org/pdf/2407.01219
- https://arxiv.org/pdf/2504.19754
- https://arxiv.org/html/2601.05264
- https://arxiv.org/pdf/2603.25333

Which of these techniques earn their place on a given library is an
empirical question; the table above is the answer for one.
