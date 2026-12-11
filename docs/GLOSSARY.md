# Glossary

Terms used in this project, each with an example from the codebase.

---

**Vector embedding** — A fixed-length array of floats that represents an item (image, word,
document) in a continuous space where similar items are close together. In this project,
Fashion-MNIST images are 784-dimensional vectors and GloVe words are 25-dimensional.

**Ground truth** — The correct answer for a query, computed by exhaustive (exact) search.
Used to measure whether an approximate method returns the right neighbours. In this project,
ground truth is computed by `flat.py` or verified from the ann-benchmarks HDF5 file.

**Recall@k** — The fraction of the true top-k neighbours that an approximate method actually
returns, averaged over all queries. `recall@10 = 0.95` means 9.5 out of 10 true neighbours
are found on average. Computed by `eval.py`.

**QPS** — Queries per second. Measured as `n_queries / wall_clock_seconds`, single-threaded,
one query per call. In this project, 100 warm-up queries are discarded before measuring.
Computed by `eval.measure_queries()`.

**p95 latency** — The 95th percentile of per-query latency in milliseconds. 95% of queries
complete within this time. Useful for understanding the worst-case user experience.

**Proximity graph** — A graph where nodes are vectors and edges connect nodes that are
close in the metric space. HNSW is a layered proximity graph: layer 0 connects nearby
nodes densely, higher layers form sparse "express lanes" for fast navigation.

**Greedy search** — A search that always moves to the closest unvisited neighbour. In
HNSW, greedy search (beam width 1) is used on the upper layers to find a good starting
point for the beam search on layer 0.

**Beam search** — A search that keeps the `ef` best candidates instead of just one. On
HNSW layer 0, beam search with `ef_search` candidates explores more of the graph,
trading speed for recall.

**Entry point** — The node where every search starts. In HNSW, it is the node with the
highest layer. All queries begin at this node and descend through the layers.

**ef (ef_search, ef_construction)** — The beam width. `ef_construction` controls how many
candidates are considered during insert (more = better graph, slower build).
`ef_search` controls the beam width during query (more = higher recall, slower search).

**M** — The maximum number of connections per node per layer. Layer 0 uses M0 = 2*M. In
this project, M=16 means each node connects to at most 16 neighbours on upper layers
and 32 on layer 0.

**Neighbour selection heuristic** — HNSW Algorithm 4: instead of keeping the M closest
candidates, it walks from closest to farthest and keeps a candidate only if it is closer
to the query than to every already-kept neighbour. This promotes diversity — it avoids
redundant connections to a cluster of nearby nodes and prefers connections that "reach"
different parts of the space.

**CSR (Compressed Sparse Row)** — A compact storage format for sparse graphs. Instead of
a list of lists, CSR stores all targets in one flat array and uses an offsets array to mark
where each node's neighbours start and end. Used in persist.py for saving HNSW links.

**Small world** — A graph where most nodes can be reached from any other in a small number
of hops. HNSW achieves this by combining long-range connections (upper layers) with
dense local connections (layer 0).

**k-means** — A clustering algorithm that partitions n vectors into k clusters by
iteratively assigning each vector to the nearest centroid and recomputing centroids. Used
by IVF-Flat to create the inverted lists. In this project: `kmeans.py`.

**Centroid** — The mean vector of a cluster. In IVF, each inverted list corresponds to one
centroid. At query time, the nprobe nearest centroids determine which lists to scan.

**Inverted list** — In IVF, a list of vector indices assigned to a cluster. Named "inverted"
because it maps from cluster → vectors (rather than vector → cluster).

**nprobe** — The number of clusters to scan during an IVF query. nprobe=1 is fastest but
may miss neighbours in adjacent clusters. nprobe=nlist scans everything (exact search).

**Voronoi cell** — The region of space closer to one centroid than to any other. In IVF,
each cell corresponds to one inverted list. Increasing nprobe scans more cells.

**Angular distance** — A distance metric between vectors: `1 − cos(θ)`, equivalent to
`1 − dot(a/‖a‖, b/‖b‖)`. Zero for identical directions, 1 for orthogonal vectors, 2 for
opposite. In this project, vectors are L2-normalised once at insert time, then distance is
`1 − dot`. GloVe-25 uses angular distance.

**Collection** — In the service API, a named container that holds vectors of a fixed
dimension with a chosen metric and index type. Each collection maps to one index internally.
Example: `POST /collections {"name": "images", "dim": 784, "metric": "l2", "index": "hnsw"}`.

**Upsert** — An operation that inserts a new item or updates it if the id already exists.
The current service only supports insert (duplicates raise an error). A production system
would typically support upsert to allow corrections without delete-then-insert.

**Filtered search** — A nearest-neighbour query that also applies a metadata predicate,
returning only vectors whose metadata passes the filter. Example: "find the 10 nearest
images where category = shoes". In this project, `filtered.py` implements both pre-filter
(exclude before search) and post-filter (search, then exclude) strategies.

**Pre-filter** — Apply the metadata filter before or during distance computation. For flat
indexes, this means computing distances only against matching vectors. For HNSW, it means
skipping non-matching nodes during graph traversal. Fast when selectivity is low, but can
hurt HNSW recall by disrupting graph connectivity.

**Post-filter** — Search the full index with over-fetch (larger ef), then discard results
that don't match the filter. Preserves graph connectivity and recall but wastes computation
on non-matching vectors.

**Product Quantisation (PQ)** — A vector compression method that splits each D-dimensional
vector into M sub-vectors, clusters each sub-space into K centroids using k-means, and
encodes each sub-vector as the index of its nearest centroid. A vector becomes M bytes
(when K=256) instead of D×4 bytes. In this project: `pq.py` with `PQIndex`.

**ADC (Asymmetric Distance Computation)** — A PQ search strategy where the query vector
is NOT quantised. Instead, distances from each query sub-vector to all K centroids are
precomputed in a lookup table (M×K entries). The approximate distance to a stored vector
is then the sum of M table lookups — fast and more accurate than symmetric DC.

**Codebook** — The set of K centroids for one sub-space in PQ. There are M codebooks total,
each of shape (K, sub_dim). Learned by k-means during training.

**Compression ratio** — Raw vector bytes divided by compressed bytes. PQ with M=8, K=256
on 64-D vectors gives 12× compression (256 bytes → 21 bytes per vector, including codebook
amortisation).

**Selectivity** — The fraction of vectors that pass a filter. 10% selectivity means only
1 in 10 vectors match. Low selectivity favours pre-filtering (fewer distances), high
selectivity makes the strategies converge.

**Tombstone** — A marker that indicates a vector has been logically deleted without
physically removing it from the index. In HNSW, the deleted node's links remain in the
graph (preserving connectivity for search) but it is excluded from results. Over time,
tombstones degrade recall because search paths waste effort visiting dead nodes.

**Compaction** — Rebuilding an index to physically remove tombstoned entries and reclaim
memory. After compaction, the graph is as good as freshly built. Triggered when the
tombstone ratio exceeds a threshold (e.g. 50%).

**Recall–QPS curve** — A plot with recall@k on the x-axis and queries per second on the
y-axis (log scale). Each point is one parameter setting (e.g. one ef_search value). The
curve shows the tradeoff: increasing ef_search raises recall but lowers QPS. Used in
`docs/BENCHMARK.md` and the showcase site to compare methods.

**Pareto front** — The set of points on a recall–QPS curve where no other point is both
faster and more accurate. In the benchmark plots, the Pareto-optimal configurations are
the ones worth considering — everything else is dominated.

**Warm-up queries** — Queries run before measurement begins, to fill CPU caches and
trigger any lazy initialisation. In this project, 100 warm-up queries are discarded before
the timed run. Without warm-up, the first queries would be slower (cold) and inflate
p95 latency. See `eval.measure_queries()`.
