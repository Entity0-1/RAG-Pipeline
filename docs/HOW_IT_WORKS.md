# How Grounded Search Works

This guide follows one document from disk to a ranked search result. The system
uses deterministic text statistics rather than an LLM, embedding model, vector
database, or hosted API.

Strictly speaking, this is the **retrieval** portion of a RAG pipeline. A complete
RAG system would pass the retrieved evidence to a generative model. Grounded
Search stops before that step and returns the original evidence directly.

## 1. Load documents

`loaders.py` discovers supported files and converts them into `DocumentSection`
records:

- TXT becomes one section named `document`.
- Markdown is split at headings such as `section: Projects`.
- PDF is split by page, retaining labels such as `page 3`.
- DOCX is split at heading styles and includes text found in tables.

Every section carries its source name and location. That provenance is captured
before text is divided, so later results can always cite their origin.

Loaders normalize repeated spaces and line endings, but they do not paraphrase
or summarize source content. Image-only PDFs need OCR and are rejected with an
explanation instead of producing an empty index.

## 2. Create overlapping chunks

`chunking.py` splits each section into windows of at most 180 whitespace-delimited
words. Adjacent windows repeat 30 words by default:

```text
chunk 1: words   0 through 179
chunk 2: words 150 through 329
chunk 3: words 300 through 479
```

Overlap prevents a fact near word 175 from losing the context immediately after
the boundary. Each `Chunk` stores:

- original source and section/page;
- zero-based position within that section;
- source word start and end positions;
- original excerpt text;
- a deterministic ID derived from its origin and content.

Rebuilding unchanged content therefore creates the same chunk IDs.

## 3. Convert text into searchable tokens

`tokenization.py` applies Unicode NFKC normalization and case folding. It then
extracts lexical terms with a regular expression. Capitalization no longer
matters, while meaningful technical punctuation is preserved:

```text
Input:  Built C++ and Node.js services with CI/CD.
Tokens: built, c++, and, node.js, services, with, ci/cd
```

There is no learned tokenizer and no stop-word list. Removing a common English
word such as `go` would also remove the Go programming language. The ranking
formulas naturally reduce the weight of terms that appear everywhere.

## 4. Build the inverted index

`indexing.py` creates a map from every token to its occurrences. Given these two
chunks:

```text
chunk 0: python python api
chunk 1: python sql
```

the relevant postings are:

```text
api    -> (chunk 0, frequency 1)
python -> (chunk 0, frequency 2), (chunk 1, frequency 1)
sql    -> (chunk 1, frequency 1)
```

The index also records each chunk's token count. It validates that all postings
reconstruct those counts, every frequency is positive, document positions are
ordered, and chunk IDs are unique.

`storage.py` saves this structure as readable JSON. The save uses a temporary
file followed by atomic replacement, which protects an older valid index if a
rebuild is interrupted. Loading validates the file format, schema version,
tokenizer version, summary statistics, chunks, and postings.

## 5. Establish a keyword baseline

`retrieval.py` includes an exact keyword-coverage scorer for evaluation. It
deduplicates the query terms, gives each an equal share of one point, and awards
that share to every chunk containing the term. Unknown terms remain in the
denominator. A chunk therefore scores 1.0 only when it contains every unique
query keyword.

This deliberately simple method is a baseline, not the default production
ranking. It answers an important evaluation question: do TF-IDF, BM25, and the
hybrid ranker improve on straightforward term overlap?

## 6. Calculate TF-IDF cosine similarity

TF-IDF rewards a term when it appears in a chunk but not in many other chunks.
Grounded Search uses these values:

```text
TF(term, chunk)  = 1 + ln(term count in chunk)
IDF(term)        = ln((number of chunks + 1) / (chunks containing term + 1)) + 1
TF-IDF           = TF × IDF
```

The logarithmic TF prevents a term repeated 20 times from being treated as 20
times more informative. The added ones in IDF are smoothing, preventing division
by zero and keeping weights positive.

The query and every chunk become sparse vectors of TF-IDF weights. Cosine
similarity measures the angle between the query and chunk vectors:

```text
cosine = dot(query, chunk) / (length(query) × length(chunk))
```

The result ranges from zero to one for these non-negative vectors. Zero means no
shared direction; one means identical term proportions.

## 7. Calculate BM25 relevance

BM25 separately scores matching query terms. For each term it considers:

- how rare the term is across all chunks;
- how often it occurs in this chunk;
- the chunk length compared with the average length;
- diminishing returns for repeated occurrences.

The implementation uses the common defaults `k1 = 1.5` and `b = 0.75`:

```text
IDF = ln(1 + (N - document_frequency + 0.5)
             / (document_frequency + 0.5))

term score = IDF × (frequency × (k1 + 1))
                   / (frequency + k1 × (1 - b + b × length / average_length))
```

`k1` controls how quickly repeated terms stop adding value. `b` controls how
strongly chunk length changes the score.

## 8. Combine and rank

`retrieval.py` divides each method's scores by that method's maximum score. This
puts both on a zero-to-one scale for the current query. The default final score
is:

```text
combined = 0.45 × normalized TF-IDF + 0.55 × normalized BM25
```

Only chunks containing a known query token become candidates. Results are sorted
by combined score, then TF-IDF, BM25, and original index position. The final
fallback makes ties reproducible.

Every result includes the combined score, raw component scores, matched terms,
unchanged excerpt, chunk ID, and citation. If no indexed terms match, the system
returns no evidence. It never substitutes or invents text.

## 9. Use the pipeline

`pipeline.py` defines three application operations:

```text
build_corpus   -> load, chunk, index, and save
inspect_corpus -> validate and summarize a saved index
search_corpus  -> load, rank, and return cited evidence
```

`cli.py` exposes those operations as terminal commands. `web.py` exposes the same
operations to the local browser interface, so neither interface implements its
own retrieval algorithm. Retrieved `SearchResult` values contain the original
chunk, citation, matched terms, and component scores; a separate chatbot can use
those values as context without changing this retrieval layer.

The web server binds only to `127.0.0.1`. It does not accept source paths from the
browser, refuses cross-origin state-changing requests, limits request size, and
makes no outbound requests. Indexed text is inserted into the page with DOM
`textContent`, not executable HTML.

The browser's **Add documents** control sends selected file bytes to a local
`/api/upload` endpoint. Base64 is used only so arbitrary PDF or DOCX bytes fit in
the JSON request; it is transport encoding, not encryption. The endpoint accepts
only a filename—not a client-supplied destination path—and applies these checks:

- the name must be a single safe basename with a supported extension;
- each decoded file must be non-empty and no larger than 10 MB;
- replacing an existing same-name file requires an explicit checkbox;
- the normal document loader must successfully extract text before the upload
  is accepted.

Each upload is first written beside the document corpus as a temporary file. It
is validated there and atomically moved to its final filename only after loading
succeeds. The temporary file is removed after errors, so a malformed replacement
cannot destroy a valid document. Uploads and index builds share a lock, which
prevents a rebuild from observing a partially written file. After a browser batch
finishes, the interface requests one complete index rebuild.

## 10. Evaluate and benchmark retrieval

`evaluation.py` compares a ranked list with human-authored relevance judgments.
Grades above zero count as relevant for the binary metrics, while nDCG preserves
the full zero-to-three relevance scale:

```text
Precision@K = relevant results in the first K / K
Recall@K    = relevant results in the first K / all relevant results
MRR@K       = 1 / rank of the first relevant result
DCG@K       = sum((2^grade - 1) / log2(rank + 1))
nDCG@K      = actual DCG / ideal DCG
```

Metrics are calculated per query and then macro-averaged so each query has equal
weight. A fixed K is used in the precision denominator; returning fewer results
does not receive credit for the empty ranks.

`benchmark_data/general_software_engineering.json` contains 32 synthetic
documents, 35 queries, and explicit graded judgments. It includes close-topic
distractors and paraphrases that can defeat exact lexical matching. Stable
document IDs connect judgments to results without depending on generated chunk
hashes.

`benchmarking.py` loads and validates that versioned dataset, builds one-chunk
benchmark documents, and runs keyword, TF-IDF, BM25, and hybrid retrieval against
the same cases. It preserves each ranking as well as the aggregate metrics.

`benchmark_runner.py` adds efficiency measurements:

- index build time uses a high-resolution monotonic clock;
- serialized size comes from an index written by the real storage layer;
- median and nearest-rank p95 query latency use repeated searches against an
  already-built in-memory index;
- peak traced memory covers one index build and one complete query sweep;
- the JSON report records Python and platform information, settings, aggregate
  scores, individual rankings, and per-query metrics.

Python's traced-memory value covers Python-managed allocations rather than total
operating-system process memory. Build time excludes index serialization, and
query timing excludes dataset loading and index construction. These boundaries
keep each number specific and reproducible.

## 11. What the tests prove

The standard-library test suite covers each stage independently and then repeats
the entire lifecycle using temporary documents and a real loopback HTTP server.
The mathematical tests compare keyword, TF-IDF, BM25, DCG, and nDCG output with
hand-calculated expected values. Benchmark tests also pin expected recall on the
included dataset, validate report serialization, and run the CLI end to end.

The HTTP tests also verify successful upload-to-search behavior, collision and
overwrite handling, path-traversal rejection, extension filtering, and the rule
that malformed content cannot replace an existing document.

Deterministic tests do not prove that every query will feel semantically perfect.
They prove that the documented lexical algorithm behaves consistently and that
loading, citations, storage, evaluation, reporting, interfaces, and error
handling work together.

## 12. Limitations

- Synonyms do not match automatically: `frontend` and `user interface` only
  relate when the source/query share terms.
- Spelling mistakes are not corrected.
- Image-only documents require a future OCR stage.
- Exact excerpts are returned instead of synthesized answers.
- Rebuilding currently processes the whole corpus rather than updating only
  changed files.
- The included benchmark is synthetic and judged by the project author; broader
  claims require larger domain-specific datasets and independent judgments.

These constraints are intentional and visible. A future semantic or generative
component can be added behind a separate interface without changing the trusted
document-loading and citation pipeline.
