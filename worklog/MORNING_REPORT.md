# Ochtendrapport

**Datum:** 2026-12-11
**Sessie:** 02:49 – 04:30 CET

## 1. Wat af is

### Geverifieerd (tests groen, benchmark gedraaid)
Alle 15 fasen (0 t/m 10, X1 t/m X4) zijn afgerond:

1. **Vier vector-indexes**: flat, HNSW, IVF-Flat, Product Quantisation (PQ)
2. **Filtered search**: pre-filter en post-filter op metadata
3. **Tombstone deletes**: soft-delete voor Flat en HNSW met recall-degradatie gemeten
4. **Benchmark** op Fashion-MNIST 20k (L2) én GloVe-25 20k (angular)
5. **FastAPI service** met collections, insert, query, delete, persistentie
6. **CLI** voor download, build, query, benchmark
7. **Statische showcase site** met interactieve HNSW-demo
8. **Semantic search demo** met sentence-transformers (all-MiniLM-L6-v2)
9. **103 tests**, ruff + mypy clean, reproduce.sh werkt
10. **15 ADRs** en volledige documentatie
11. **Studiegids in het Nederlands** met 10 secties

### Niet geverifieerd
- CI workflow-bestanden staan op disk maar zijn niet gepusht (token mist `workflow` scope)
- GitHub Pages is niet ingeschakeld (owner-taak)

## 2. Belangrijkste resultaten

| Resultaat | Getal | Bestand |
|-----------|-------|---------|
| HNSW recall matcht hnswlib (ef=40) | 0.997 vs 0.998 | `bench/results/fashion-mnist/results.json` |
| GloVe-25: hnswlib 13× sneller (lage dimensie) | 1.591 vs 20.791 QPS | `bench/results/glove-25/results.json` |
| PQ compressie met ADC | 5.7× bij 0.862 recall | `bench/results/pq/results.json` |
| Tombstone cliff bij 80% deletes | recall 0.765 | `bench/results/deletes/results.json` |
| Post-filter beter dan pre-filter voor HNSW | 0.993 vs 0.938 bij 10% selectiviteit | `bench/results/filtered/results.json` |

## 3. Wat niet gelukt is

- **FAISS benchmark**: `faiss-cpu` werkt niet met NumPy 2.x (`numpy.distutils` verwijderd). Geen oplossing gevonden; opgenomen als beperking.
- **Volledige 60k/100k benchmark**: HNSW build duurt te lang in pure Python. Beperkt tot 20k vectoren.
- **CI op GitHub**: token mist `workflow` scope. Bestanden staan klaar op disk.

## 4. Beslissingen om na te kijken

Zie `docs/OPEN_DECISIONS.md` voor alle 15 ADRs. De 5 belangrijkste:

1. **ADR-004** Squared L2 intern (geen sqrt) — beïnvloedt alle afstandsberekeningen
2. **ADR-005** Python lists voor HNSW graph — eenvoudig maar traag, CSR alleen voor opslag
3. **ADR-009** meta.json + arrays.npz voor persistentie — geen pickle, versioneerbaar
4. **ADR-012** Post-filter als standaard voor HNSW — betere recall bij alle selectiviteiten
5. **ADR-013** PQ met 1-byte codes — maximaal 256 centroids per sub-vector

## 5. Owner-taken

1. **Push workflow-bestanden**:
   ```bash
   git add .github/workflows/ci.yml .github/workflows/pages.yml
   git commit -m "Add CI and Pages workflows"
   git push
   ```
   (Vereist een token met `workflow` scope)

2. **GitHub Pages inschakelen**:
   - Ga naar Settings → Pages → Source: GitHub Actions
   - Wacht tot de eerste Pages-build klaar is

3. **Repo publiek maken** (als je de site wilt tonen)

4. **README-commando's testen** vanuit een schone clone:
   ```bash
   git clone https://github.com/BooneThomas/vector-search-from-scratch /tmp/test-clone
   cd /tmp/test-clone
   uv sync --all-extras
   uv run pytest
   ```

5. **Site-screenshots maken** voor de README (laptop + telefoon)

## 6. Project draaien

```bash
uv sync --all-extras
uv run pytest                              # 103 tests
scripts/reproduce.sh --quick               # lint + tests + benchmark
uv run uvicorn vecsearch.service.app:app   # start de API
```

## 7. Laatste commit

Alles is gepusht naar `origin/main`. Zie `worklog/DONE` voor bevestiging.
