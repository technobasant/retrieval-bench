# 4. Three BEIR datasets with licences checked at the source

Status: accepted · 2026-10

## Context

The repository is public and its results are derived from the data, so every dataset has
to allow that. The BEIR mirror on Hugging Face tags every subset with one licence, which
is not the licence of the original release. The datasets also need to cover both
questions: retrieval quality (needs human judgements) and ANN behaviour at a size where
an index matters (needs hundreds of thousands of documents).

## Decision

* **SciFact** (5,183 abstracts, 300 test claims): quality. Claims CC BY 4.0, abstracts
  ODC-By 1.0.
* **ArguAna** (8,674 arguments, 1,406 queries): quality. CC BY 4.0. BEIR's convention of
  dropping the query's own document from its results is applied.
* **Touché 2020 / args.me** (382,545 arguments, 49 topics): quality on a large corpus,
  and the corpus for every ANN, filtering, build and concurrency run. Corpus, topics and
  judgements are CC BY 4.0.
* ANN runs use the first 1,000 ArguAna queries against the args.me corpus. Recall there
  is measured against exact kNN, which needs no judgements, and 49 topics are too few
  for a p95. Both are arguments on controversial topics, so the queries are in-domain.
* Both collections scraped idebate.org, so 98.5% of those queries have a near-identical
  document in args.me (cosine ≥ 0.95). The 986 such documents are left out of the ANN
  corpus (381,559 rows remain), as ANN benchmarks hold test queries out of the index.
  Afterwards the median similarity of a query to its nearest document is 0.861; for
  Touché's own 49 question-style topics against the full corpus it is 0.866.
* Recall for those 49 topics is also checked at every sweep point: they are short
  questions, the shape of real RAG queries.
* Corpora are downloaded by `rbench download`; nothing from them is committed.
* Filtering uses a synthetic `bucket` attribute, 0–99, derived from a hash of the
  document id: `bucket < 50`, `< 10`, `< 1` keep 50%, 10% and 1% of rows, uncorrelated
  with content.

## Why not

* **NFCorpus, NQ**: the original licence could not be confirmed from the source.
* **MS MARCO**: released for non-commercial research only.
* **A real metadata field** (date, author): its correlation with content would make the
  filtered runs measure the data, not the engine. A hash is the worst case for a graph
  index and the cleanest test.

## Consequences

* The 49 Touché topics give a noisy nDCG; it is reported, labelled as such.
