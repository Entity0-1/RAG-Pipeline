# Grounded Search

[![Tests](https://github.com/Entity0-1/RAG-Pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Entity0-1/RAG-Pipeline/actions/workflows/tests.yml)

Grounded Search is a local, model-free document retrieval engine. It finds and
ranks passages from your own files, then returns the original evidence with a
source citation. No OpenAI service, hosted API, language model, embedding model,
or vector database is used.

Document loading, chunking, indexing, ranking, persistence, evaluation, and
benchmarking are separate modules, so each stage can be inspected and tested on
its own.

## What it does

```text
PDF / DOCX / Markdown / text
              |
              v
        extracted pages
              |
              v
       overlapping chunks
              |
              v
      TF-IDF + BM25 indexes
              |
              v
       ranked source excerpts
```

This project implements the retrieval portion of retrieval-augmented generation
(RAG). It deliberately stops before generation and returns grounded evidence
directly. The ranked `SearchResult` objects can also be passed to a separately
built chatbot or local generator without changing ingestion or retrieval.

## Design goals

- Run locally after normal Python dependencies are installed.
- Keep private documents and generated indexes out of version control.
- Implement chunking, TF-IDF, BM25, and ranking in readable Python.
- Return verbatim evidence instead of generating unsupported claims.
- Attach the source filename and page or section to every result.
- Produce deterministic results that can be tested without network access.
- Support any document collection, not only software-engineering resumes.

## Project layout

```text
.
|-- data/
|   |-- documents/       # private input files
|   `-- index/           # generated local index
|-- docs/                # algorithm walkthrough
|-- examples/            # fictional demonstration corpus
|-- src/grounded_search/
|   |-- benchmark_data/  # packaged benchmark corpus and relevance labels
|   |-- benchmarking.py  # dataset loading and strategy comparison
|   |-- benchmark_runner.py # timing, memory, and JSON reports
|   |-- evaluation.py    # Precision, Recall, MRR, and nDCG
|   |-- loaders.py       # text extraction
|   |-- chunking.py      # passage creation
|   |-- tokenization.py  # deterministic term extraction
|   |-- indexing.py      # term frequencies and inverted postings
|   |-- storage.py       # validated JSON index persistence
|   |-- retrieval.py     # query scoring and ranking
|   |-- pipeline.py      # end-to-end orchestration
|   |-- web.py           # loopback-only HTTP interface
|   |-- web_assets/      # dependency-free browser interface
|   `-- cli.py           # terminal commands
|-- tests/
|-- pyproject.toml
`-- README.md
```

## Retrieval approach

The search layer combines two lexical techniques:

1. **TF-IDF cosine similarity** rewards words that are important in both the
   query and a document chunk.
2. **BM25** improves keyword ranking by accounting for document length and
   diminishing returns when a word appears repeatedly.

Both algorithms use numeric vectors and statistics, but neither requires a
trained model. Their scores are normalized and combined into one ranking.

The implementation uses sublinear term frequency and smoothed inverse document
frequency for TF-IDF. BM25 uses `k1 = 1.5` and `b = 0.75`. Each method's result
set is divided by its maximum score, then the normalized scores are combined as
45% TF-IDF and 55% BM25. These values are defaults rather than hidden constants:
callers can change them for an individual search.

For evaluation, the project also exposes a simple keyword-coverage baseline.
That baseline gives each unique query term equal weight. Running every strategy
against the same relevance labels shows whether the more sophisticated ranking
actually improves results.

## Benchmark retrieval quality and efficiency

Run the included general software-engineering benchmark:

```powershell
grounded-search benchmark
```

Save the complete environment, per-query rankings, metrics, and measurements as
machine-readable JSON:

```powershell
grounded-search benchmark --runs 100 --warmup-runs 10 `
  --output benchmark-report.json
```

The report measures:

- **Precision@K:** relevant results divided by the requested ranking depth.
- **Recall@K:** relevant documents retrieved out of all labeled relevant documents.
- **MRR@K:** reciprocal rank of the first relevant document.
- **nDCG@K:** ranking quality that preserves graded relevance from 1 to 3.
- **Median and p95 latency:** ranking time against an already-built in-memory index.
- **Build time, index size, and peak traced memory:** index construction cost,
  actual JSON index bytes, and peak Python allocations during a build/query sweep.

The following snapshot used Python 3.12.14 on Windows 11, `K = 3`, 10 warmup
runs, and 100 measured runs for each of the 35 queries per strategy:

| Strategy | Precision@3 | Recall@3 | MRR@3 | nDCG@3 | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Keyword | 0.400 | 0.576 | 0.852 | 0.765 | 0.0107 ms | 0.0129 ms |
| TF-IDF | 0.457 | 0.638 | 0.933 | 0.812 | 0.2487 ms | 0.2917 ms |
| BM25 | 0.438 | 0.619 | 0.938 | 0.805 | 0.0257 ms | 0.0390 ms |
| Hybrid | 0.438 | 0.619 | 0.938 | 0.804 | 0.2903 ms | 0.3836 ms |

That run built the 32-document, 831-term index in 1.737 ms. Its serialized size
was 95.40 KiB and peak traced Python memory was 261.79 KiB. TF-IDF had the
highest nDCG@3 in this run; BM25 was much faster with a slightly lower score.
The hybrid did not outperform its components here, which is a useful result:
combining scores should be justified by evidence, not assumed to help.

The expanded dataset includes topic collisions and paraphrases that expose
lexical search limitations. For example, a question about a record showing an
old value after an edit ranks search-index refresh above cache consistency, and
a paraphrased CPU-bottleneck query misses its ideal result near the top. The
corpus is still synthetic and manually judged by the project author, so these
figures are a reproducible case study—not a claim of statistical superiority or
production-scale performance. Timing varies by machine; compare systems with
the same dataset, cutoff, run counts, and environment.

See [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) for the dataset schema,
measurement boundaries, fair-comparison checklist, and an example adapter for
scoring another retrieval pipeline with the same metric implementation.

## Privacy boundary

Files placed in `data/documents/` and indexes generated in `data/index/` stay on
the local computer. Those paths are ignored by Git. The browser interface uses
an HTTP server bound only to `127.0.0.1`; it contains no outbound networking or
cloud-service integration. Browser uploads go only to that local server and are
saved in its configured documents folder.

## Install

Python 3.11 or newer is required. From PowerShell in this project directory:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --editable .
```

The install adds only the PDF and DOCX text readers listed in `pyproject.toml`.
It also creates the `grounded-search` terminal command.

## Build an index

Place supported `.txt`, `.md`, `.pdf`, or `.docx` files in `data/documents/`,
then run:

```powershell
grounded-search build
```

The default output is `data/index/search-index.json`. Rebuilding atomically
replaces that generated index; it never modifies the source documents.

## Search

Pass a keyword phrase or natural-language question in quotes:

```powershell
grounded-search search "Which projects used Python and SQL?"
```

The command returns ranked original excerpts, their source citations, matched
terms, and a TF-IDF/BM25 score breakdown. It does not compose a generated answer.

Useful options include:

```powershell
grounded-search search "deployment automation" --limit 3 --min-score 0.2
grounded-search inspect
grounded-search build --max-words 140 --overlap-words 25
grounded-search benchmark
grounded-search --help
```

The equivalent module form is `python -m grounded_search <command>`.

## Use the browser interface

Start the loopback-only server:

```powershell
grounded-search serve
```

Then open `http://127.0.0.1:8765`. The interface can rebuild the default corpus,
inspect its current status, upload your own files, and search them. In the
**Add documents** area, choose one or more TXT, Markdown, PDF, or DOCX files,
then select **Upload and rebuild**. Each file can be up to 10 MB. Existing files
are protected unless **Replace files with the same name** is checked.

The upload is copied into whichever folder was passed through `--documents`
(`data/documents/` by default), validated, and then the browser rebuilds the
index once for the whole selected batch. Press `Ctrl+C` in the terminal to stop
the server. A different local port can be selected with `--port`.

To run directly from the source checkout without installing the terminal
command, start in the project directory and use:

```powershell
cd src
python -m grounded_search serve
```

## Try the fictional example corpus

The repository includes two explicitly fictional documents for a safe first run:

```powershell
grounded-search build `
  --documents examples/sample_documents `
  --index data/index/example-index.json

grounded-search search "Python deployment pipeline" `
  --index data/index/example-index.json
```

To use those examples in the browser:

```powershell
grounded-search serve `
  --documents examples/sample_documents `
  --index data/index/example-index.json
```

See [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) for a stage-by-stage explanation
of the index structure, TF-IDF and BM25 formulas, ranking, evaluation metrics,
benchmark methodology, citations, tests, and known limitations.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

## Current status

Document loaders, deterministic chunking and tokenization, the inverted index,
validated persistence, keyword/TF-IDF/BM25/hybrid ranking, relevance evaluation,
performance benchmarking, terminal commands, and the loopback-only browser
interface are implemented. All 77 deterministic tests pass locally, and both
Windows and Linux are covered by the GitHub Actions test matrix. Version 0.1
builds as an installable wheel. Add personal documents through the browser or
copy them into `data/documents/` and rebuild to search your own material.
