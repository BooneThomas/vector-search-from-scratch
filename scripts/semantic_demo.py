"""Semantic search demo: embed text, index it, and query interactively.

Uses sentence-transformers (all-MiniLM-L6-v2, Apache 2.0) to embed a small
corpus of sentences, indexes them with HNSW, and runs queries through the
vecsearch service.

Usage:
    uv run python -I scripts/semantic_demo.py           # standalone mode
    uv run python -I scripts/semantic_demo.py --service  # via REST API
"""

from __future__ import annotations

import argparse
import time

import numpy as np

CORPUS = [
    "The cat sat on the mat and watched the birds outside.",
    "A dog chased its tail in the garden for ten minutes.",
    "Machine learning models can recognise images of animals.",
    "Neural networks are inspired by the structure of the brain.",
    "Python is a popular programming language for data science.",
    "The Eiffel Tower is located in Paris, France.",
    "Amsterdam has many canals and a rich cultural history.",
    "Vector databases store embeddings for similarity search.",
    "HNSW is an approximate nearest neighbour algorithm.",
    "Product quantisation compresses vectors to save memory.",
    "The weather in the Netherlands is often rainy and windy.",
    "Coffee is the most popular drink in the world after water.",
    "Deep learning requires large datasets and GPU compute.",
    "The Mediterranean Sea borders Europe, Africa, and Asia.",
    "Kubernetes orchestrates containers across a cluster.",
    "Transfer learning lets you reuse pre-trained models.",
    "The human brain has approximately 86 billion neurons.",
    "Information retrieval systems rank documents by relevance.",
    "An inverted index maps terms to the documents that contain them.",
    "Cosine similarity measures the angle between two vectors.",
    "Natural language processing helps computers understand text.",
    "The speed of light is approximately 300,000 km per second.",
    "Graph databases model relationships between entities.",
    "Attention mechanisms allow models to focus on relevant parts.",
    "The Great Wall of China is visible from space only as a myth.",
    "Dimensionality reduction techniques include PCA and t-SNE.",
    "Tokenisation splits text into words or sub-word units.",
    "The internet was invented in the late 20th century.",
    "Embedding models convert text into fixed-length vectors.",
    "Gradient descent optimises model parameters iteratively.",
]

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QUERIES = [
    "How do vector search engines work?",
    "Tell me about animals",
    "What is the capital of France?",
    "How does the brain work?",
    "Programming languages for AI",
]


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Embedding {len(texts)} texts...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(embeddings, dtype=np.float32)


def demo_standalone(corpus_emb: np.ndarray, query_emb: np.ndarray) -> None:
    """Run semantic search using vecsearch directly."""
    from vecsearch.hnsw import HNSWIndex

    dim = corpus_emb.shape[1]
    idx = HNSWIndex(dim=dim, metric="angular", M=16, ef_construction=100, ef_search=50)
    ids = list(range(len(CORPUS)))
    idx.add(ids, corpus_emb)

    print(f"\n{'=' * 70}")
    print("Semantic Search Demo (standalone, HNSW angular)")
    print(f"{'=' * 70}")

    for i, query in enumerate(QUERIES):
        result_ids, dists = idx.search(query_emb[i], k=3)
        print(f'\nQuery: "{query}"')
        for rank, (rid, d) in enumerate(zip(result_ids, dists, strict=False), 1):
            print(f"  {rank}. [{d:.4f}] {CORPUS[int(rid)]}")


def demo_service(corpus_emb: np.ndarray, query_emb: np.ndarray) -> None:
    """Run semantic search through the FastAPI service."""
    from starlette.testclient import TestClient

    from vecsearch.service.app import app

    dim = corpus_emb.shape[1]
    client = TestClient(app)

    client.post(
        "/collections",
        json={
            "name": "semantic",
            "dim": dim,
            "metric": "angular",
            "index": "hnsw",
            "params": {"M": 16, "ef_construction": 100},
        },
    )

    items = [{"id": f"doc_{i}", "vector": corpus_emb[i].tolist()} for i in range(len(CORPUS))]
    client.post("/collections/semantic/vectors", json={"items": items})

    print(f"\n{'=' * 70}")
    print("Semantic Search Demo (via REST API)")
    print(f"{'=' * 70}")

    for i, query in enumerate(QUERIES):
        resp = client.post(
            "/collections/semantic/query",
            json={"vector": query_emb[i].tolist(), "k": 3},
        )
        results = resp.json()["results"]
        print(f'\nQuery: "{query}"')
        for rank, r in enumerate(results, 1):
            doc_idx = int(r["id"].split("_")[1])
            print(f"  {rank}. [{r['distance']:.4f}] {CORPUS[doc_idx]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search demo")
    parser.add_argument(
        "--service", action="store_true", help="Use REST API instead of direct index"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    all_texts = list(CORPUS) + list(QUERIES)
    embeddings = embed_texts(all_texts)
    corpus_emb = embeddings[: len(CORPUS)]
    query_emb = embeddings[len(CORPUS) :]
    print(f"Embedding took {time.perf_counter() - t0:.1f}s")
    print(f"Embedding dimension: {corpus_emb.shape[1]}")

    if args.service:
        demo_service(corpus_emb, query_emb)
    else:
        demo_standalone(corpus_emb, query_emb)


if __name__ == "__main__":
    main()
