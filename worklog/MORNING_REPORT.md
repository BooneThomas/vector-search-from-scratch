# Ochtendrapport

**Datum:** 2026-12-11
**Sessie:** 02:49 – 04:00 CET (lopend)

## Wat is er gebouwd

### Fasen afgerond
Alle 11 fasen (0 t/m 10) zijn afgerond. Het project bevat:

1. **Drie vector-indexes** (flat, HNSW, IVF-Flat) volledig in Python
2. **Benchmark** op Fashion-MNIST 20k: recall-curves matchen hnswlib
3. **FastAPI service** met collections, insert, query, persistentie
4. **CLI** voor download, build, query, benchmark
5. **Statische showcase site** met interactieve HNSW-demo
6. **73 tests**, ruff + mypy clean, reproduce.sh werkt
7. **11 ADRs** en volledige documentatie
8. **Studiegids in het Nederlands** voor interview-voorbereiding

### Kernresultaat benchmark
| Methode | Recall@10 | QPS | Build |
|---------|-----------|-----|-------|
| HNSW heuristic (ef=40) | 0.997 | 813 | 131s |
| hnswlib (ef=40) | 0.998 | 2.792 | 15s |

Onze implementatie matcht de recall van hnswlib. Het QPS-verschil (3-4×) komt door
Python vs. C++ overhead.

## Wat moet je nog doen

### Verplicht
1. **Push workflow-bestanden**: `.github/workflows/ci.yml` en `pages.yml` met een token
   dat de `workflow` scope heeft
2. **GitHub Pages inschakelen**: Settings → Pages → Source: GitHub Actions
3. **Repo publiek maken** (als je de site wilt tonen)
4. **README-commando's testen** vanuit een schone clone

### Optioneel
- GloVe-25 benchmark draaien (als tijd over is)
- Site-screenshots maken voor de README
- Extensions (Phase X): filtered search, product quantisation, semantic demo

## Bekende beperkingen
- **FAISS** kon niet gebenchmarkt worden: `numpy.distutils` is verwijderd in NumPy 2.x
- **GloVe-25** benchmark overgeslagen (tijdsbeperking)
- Benchmark op **20k vectors** (niet volledige 60k) vanwege HNSW build-tijd
- Pure Python — C++ referenties zijn 3-4× sneller

## Waar vind je wat

| Wat | Waar |
|-----|------|
| Alle code | `src/vecsearch/` |
| Tests | `tests/` (73 tests) |
| Benchmark resultaten | `bench/results/fashion-mnist/` |
| Benchmark analyse | `docs/BENCHMARK.md` |
| Studiegids (NL) | `docs/STUDY_GUIDE.md` |
| Showcase site | `site/` |
| Alle ADRs | `docs/decisions/` |
| Reproduceer alles | `scripts/reproduce.sh` |
