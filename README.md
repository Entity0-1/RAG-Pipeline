# Grounded Search

Grounded Search is a local, model-free document retrieval project. It finds and
ranks passages from your own files, then returns the original evidence with a
source citation. No OpenAI service, hosted API, language model, embedding model,
or vector database is used.

The project is being built as an educational implementation: document loading,
chunking, indexing, ranking, persistence, and evaluation will remain separate so
each stage can be inspected and tested on its own.

## What it will do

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

The initial version is retrieval-only. Calling it a full RAG system would be
slightly imprecise because there is no generative model yet. Its architecture
will include an optional answer-generator boundary, so a local generator can be
added later without rewriting ingestion or search.

## Design goals

- Run locally after normal Python dependencies are installed.
- Keep private documents and generated indexes out of version control.
- Implement chunking, TF-IDF, BM25, and ranking in readable Python.
- Return verbatim evidence instead of generating unsupported claims.
- Attach the source filename and page or section to every result.
- Produce deterministic results that can be tested without network access.
- Support any document collection, not only software-engineering resumes.

## Planned project layout

```text
.
|-- data/
|   |-- documents/       # private input files
|   `-- index/           # generated local index
|-- docs/                # algorithm walkthrough
|-- examples/            # fictional demonstration corpus
|-- src/grounded_search/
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

## Privacy boundary

Files placed in `data/documents/` and indexes generated in `data/index/` stay on
the local computer. Those paths are ignored by Git. The browser interface uses
an HTTP server bound only to `127.0.0.1`; it contains no outbound networking or
cloud-service integration. Browser uploads go only to that local server and are
saved in its configured documents folder.

## Install

Python 3.11 or newer is required. From PowerShell in this project directory:

```powershell
py -3.11 -m venv .venv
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
of the index structure, TF-IDF and BM25 formulas, ranking, citations, tests, and
known limitations.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

## Current status

The foundation, document loaders, chunker, technical-term tokenizer, inverted
index, validated JSON persistence, TF-IDF/BM25 retrieval, orchestration layer,
terminal interface, and loopback-only browser interface are implemented. Their
60 deterministic tests pass. Version 0.1 builds as an installable wheel and has
been verified with the fictional mixed-document corpus. Add personal documents
through the browser or copy them into `data/documents/` and rebuild when you are
ready to use your own material.
