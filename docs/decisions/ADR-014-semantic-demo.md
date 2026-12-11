# ADR-014: Semantic search demo — model and corpus choice

**Status:** Accepted (Phase X3). Proposed by the builder; owner review pending.

## Context

Phase X3 requires a semantic search demo using sentence-transformers on a public text
corpus. The demo should show that our vector index works end-to-end with real text
embeddings and meaningful queries.

## Options Considered

### Model

| Model | Dim | Size | Licence | Quality |
|-------|-----|------|---------|---------|
| all-MiniLM-L6-v2 (chosen) | 384 | 80 MB | Apache 2.0 | Good general-purpose |
| all-mpnet-base-v2 | 768 | 420 MB | Apache 2.0 | Higher quality, larger |
| e5-small-v2 | 384 | 130 MB | MIT | Good, requires "query:" prefix |

Decision: **all-MiniLM-L6-v2**. Small download (80 MB), Apache 2.0 licence, 384 dimensions
work well with our HNSW index, and it embeds 35 texts in ~4 seconds on this machine.

### Corpus

| Corpus | Size | Licence |
|--------|------|---------|
| Custom 30 sentences (chosen) | 30 | Public domain (original) |
| WikiText-2 | ~600 paragraphs | CC BY-SA 3.0 |
| MS MARCO | ~8.8M passages | MIT |

Decision: **30 original sentences** covering technology, geography, science, and NLP topics.
Small enough to embed in seconds, diverse enough to show meaningful search results. No
licence restrictions since the sentences are original.

## Results

The demo runs in two modes:
- **Standalone**: builds an HNSW index (angular metric) and searches directly
- **Service**: creates a collection via the REST API and queries it

Sample results for "How do vector search engines work?":
1. [0.47] Vector databases store embeddings for similarity search.
2. [0.61] Information retrieval systems rank documents by relevance.
3. [0.64] An inverted index maps terms to the documents that contain them.

## Consequences

- sentence-transformers is an optional dependency (`pip install .[demo]`)
- The model downloads ~80 MB on first run
- Angular metric is used (cosine similarity via normalised embeddings)
- No GPU required — inference is fast enough on CPU for 35 texts

## When I Would Choose Differently

For a production demo: use a larger corpus (WikiText or MS MARCO), a stronger model
(e5-large or Cohere embed), and async embedding. For this learning project, 30 sentences
demonstrate the concept without infrastructure overhead.
