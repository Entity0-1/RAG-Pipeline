# Benchmarking Grounded Search

The benchmark separates two questions:

1. **Quality:** Does a strategy place the labeled relevant documents near the top?
2. **Efficiency:** How much time, memory, and storage does that strategy require?

Use the same dataset, cutoff, and machine when comparing implementations. A
faster result from different hardware or a higher Recall@10 than Recall@3 is not
an equivalent comparison.

## Run the included benchmark

```powershell
grounded-search benchmark
```

The defaults use `K = 3`, five warmup runs, and 50 measured runs per query. A
longer run with a complete JSON record is:

```powershell
grounded-search benchmark --cutoff 3 --runs 100 --warmup-runs 10 `
  --output benchmark-report.json
```

Use `--dataset path/to/dataset.json` to evaluate another compatible corpus.

## Dataset format

A benchmark is a versioned JSON object containing documents and queries:

```json
{
  "schema_version": 1,
  "name": "Example benchmark",
  "description": "What this corpus is intended to test.",
  "documents": [
    {
      "id": "database-recovery",
      "title": "Database recovery",
      "text": "Restore a base backup and replay archived logs."
    }
  ],
  "queries": [
    {
      "id": "restore-database",
      "query": "How do I restore the database?",
      "relevance": {
        "database-recovery": 3
      }
    }
  ]
}
```

Document IDs and query IDs must be unique. Every relevance key must identify a
document in the same file. Grades are non-negative integers; omitted documents
are treated as irrelevant. A useful convention is:

- `3`: directly answers the query;
- `2`: strongly relevant supporting information;
- `1`: related or partially useful;
- `0` or omitted: irrelevant.

Write judgments before tuning ranking parameters. Otherwise the benchmark can
reward choices fitted to its expected results rather than general retrieval
quality.

## Measurements

Quality is macro-averaged across queries:

- Precision@K uses K as a fixed denominator.
- Recall@K counts every judgment with a grade above zero as relevant.
- MRR@K measures the rank of the first relevant result.
- nDCG@K rewards placing higher relevance grades closer to rank one.

Efficiency measurements have explicit boundaries:

- build time creates the in-memory inverted index but does not serialize it;
- serialized size is the byte size of the real JSON index format;
- query latency ranks against an already-built in-memory index;
- p95 uses the nearest-rank percentile over every timed query execution;
- peak traced memory measures Python-managed allocations during one build and
  one query sweep, not total operating-system process memory.

The JSON report includes these settings and the Python/platform description so
results can be compared under equivalent conditions.

## Compare another retriever

An external retriever only needs to return benchmark document IDs in ranked
order. Its output can use the same metric implementation:

```python
from pathlib import Path

from grounded_search.benchmarking import load_benchmark
from grounded_search.evaluation import evaluate_ranking, summarize_metrics

dataset = load_benchmark(Path("my-benchmark.json"))
per_query = []

for case in dataset.cases:
    ranked_ids = my_retriever.search(case.query, limit=3)
    per_query.append(evaluate_ranking(case, ranked_ids, cutoff=3))

summary = summarize_metrics(per_query)
print(summary)
```

Keep document segmentation consistent across systems. If one system ranks whole
documents and another ranks overlapping passages, define a shared mapping before
comparing them. Also report whether latency includes network calls, model loading,
embedding, index loading, reranking, or answer generation.

## Interpreting the included corpus

The packaged software-engineering corpus contains 32 synthetic documents and 35
manually judged queries. It deliberately includes overlapping subjects (such as
cache speed versus cache consistency) and paraphrased questions that lexical
retrieval may miss. This makes failures inspectable instead of giving every
strategy a perfect first hit.

The labels were authored for this project, not independently reviewed. The
dataset protects behavior from regressions and demonstrates the benchmark
workflow, but it does not establish production-scale performance or statistical
superiority over semantic, vector, or generative systems. Those claims require a
larger representative corpus, independent judgments, repeated trials, and
confidence intervals.
