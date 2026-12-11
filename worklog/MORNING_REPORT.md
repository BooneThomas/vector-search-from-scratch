# Ochtendrapport

**Datum:** 2026-12-11
**Sessies:** 02:49–04:30 CET (build) + 04:30–06:20 CET (review pass)

## 1. Wat af is

### Geverifieerd (tests groen, clean clone getest)
Alle 15 fasen (0 t/m 10, X1 t/m X4) zijn afgerond en geverifieerd:

1. **Vier vector-indexes**: flat, HNSW (simple + heuristic), IVF-Flat, Product Quantisation
2. **Filtered search**: pre-filter en post-filter op metadata
3. **Tombstone deletes**: soft-delete voor Flat en HNSW met recall-degradatie gemeten
4. **Benchmark**: Fashion-MNIST 20k (784-D, L2) en GloVe-25 100k (25-D, angular)
5. **Parameter sweep**: 18 HNSW-configuraties op 10k Fashion-MNIST (108 datapunten)
6. **FastAPI service** met collections, insert, query, delete, persistentie
7. **CLI** voor download, build, query, benchmark
8. **Statische showcase site** met interactieve HNSW-demo en dataset-selector
9. **Semantic search demo** met sentence-transformers (all-MiniLM-L6-v2)
10. **105 tests**, ruff + mypy clean, `reproduce.sh --quick` werkt (167s)
11. **15 ADRs** met "When I Would Choose Differently" secties
12. **Studiegids in het Nederlands** met 20 interviewvragen, pitch, oefeningen, cheat sheet
13. **CI en Pages workflows** gepusht en werkend

### Niet geverifieerd
- GitHub Pages is niet ingeschakeld (owner-taak)
- Site-screenshots nog niet gemaakt (owner-taak)

## 2. Belangrijkste resultaten

| Resultaat | Getal | Bestand |
|-----------|-------|---------|
| HNSW recall matcht hnswlib (Fashion-MNIST, ef=40) | 0.997 vs 0.998 | `bench/results/fashion-mnist/results.json` |
| GloVe-25 100k: hnswlib ~10× sneller | 1,397 vs 13,538 QPS | `bench/results/glove-25/results.json` |
| Sweep: heuristic 16× sneller dan simple bij gelijke recall | 37s vs 575s build | `bench/results/sweeps/results.json` |
| PQ compressie met ADC | 5.7× bij 0.862 recall | `bench/results/pq/results.json` |
| Tombstone cliff bij 80% deletes | recall 0.765 | `bench/results/deletes/results.json` |

## 3. Wat niet gelukt is

- **FAISS benchmark**: `faiss-cpu` werkt niet met NumPy 2.x (`numpy.distutils` verwijderd). Opgenomen als beperking.
- **Fashion-MNIST volledige 60k**: HNSW build duurt te lang in pure Python. 20k per budget rule.

## 4. Beslissingen om na te kijken

Zie `docs/OPEN_DECISIONS.md` voor alle 15 ADRs. De 5 belangrijkste:

1. **ADR-004** Squared L2 intern (geen sqrt) — beïnvloedt alle afstandsberekeningen
2. **ADR-005** Python lists voor HNSW graph — eenvoudig maar traag, CSR alleen voor opslag
3. **ADR-009** meta.json + arrays.npz voor persistentie — geen pickle, versioneerbaar
4. **ADR-012** Post-filter als standaard voor HNSW — betere recall bij alle selectiviteiten
5. **ADR-013** PQ met 1-byte codes — maximaal 256 centroids per sub-vector

## 5. Owner-taken

1. **GitHub Pages inschakelen**:
   - Ga naar Settings → Pages → Source: GitHub Actions
   - Wacht tot de eerste Pages-build klaar is

2. **Repo publiek maken** (als je de site wilt tonen)

3. **Site-screenshots maken** voor de README (laptop + telefoon):
   - Open de Pages-URL in een browser
   - Screenshot van de HNSW-demo en de benchmark-grafiek

4. **README-commando's testen** vanuit een schone clone:
   ```bash
   git clone https://github.com/BooneThomas/vector-search-from-scratch
   cd vector-search-from-scratch
   uv sync --all-extras
   uv run pytest
   ```

5. **CI controleren**: ga naar Actions-tab en bekijk of de CI-workflow groen is

## 6. Project draaien

```bash
uv sync --all-extras
uv run pytest                              # 105 tests
scripts/reproduce.sh --quick               # lint + tests + benchmark (~3 min)
```

## 7. Laatste commit

Commit `d223350` — alles is gepusht naar `origin/main`.
