# Session Notes

**Current phase:** Wrap-up
**Last update:** 2026-12-11 04:23 CET

## Completed phases
- Phase 0: Setup ✓
- Phase 1: Data inspection ✓
- Phase 2: Exact baseline + eval ✓
- Phase 3: HNSW core ✓
- Phase 4: Heuristic selection + persistence ✓
- Phase 5: k-means + IVF-Flat ✓
- Phase 6: Benchmark ✓ (Fashion-MNIST 20k + GloVe-25 20k)
- Phase 7: CLI + FastAPI service ✓
- Phase 8: Hardening + reproduce.sh ✓
- Phase 9: Showcase site ✓
- Phase 10: README + Study Guide ✓
- Phase X1: Filtered search ✓
- Phase X2: Product quantisation ✓
- Phase X3: Semantic search demo ✓
- Phase X4: Tombstone deletes ✓

## Stats
- 103 tests passing
- 15 ADRs written (ADR-001 through ADR-015)
- ruff, mypy, pytest all clean
- reproduce.sh --quick: ~90 seconds
- Benchmarks: Fashion-MNIST 20k (L2) + GloVe-25 20k (angular)

## Owner tasks remaining
- Push .github/workflows/ci.yml and pages.yml (token needs workflow scope)
- Enable GitHub Pages (Settings → Pages → Source: GitHub Actions)
- Make repo public
- Run every README command from a fresh clone
- Review study guide
- Take site screenshots for README

## Open problems
- FAISS incompatible with NumPy 2.x (numpy.distutils removed)
