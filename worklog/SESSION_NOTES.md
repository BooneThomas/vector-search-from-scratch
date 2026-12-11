# Session Notes

**Current phase:** Phase 10 — Final polish (nearly complete)
**Last update:** 2026-12-11 04:00 CET

## Completed phases
- Phase 0: Setup ✓
- Phase 1: Data inspection ✓
- Phase 2: Exact baseline + eval ✓
- Phase 3: HNSW core ✓
- Phase 4: Heuristic selection + persistence ✓
- Phase 5: k-means + IVF-Flat ✓
- Phase 6: Benchmark ✓ (Fashion-MNIST 20k; GloVe skipped for time)
- Phase 7: CLI + FastAPI service ✓
- Phase 8: Hardening + reproduce.sh ✓
- Phase 9: Showcase site ✓
- Phase 10: README + Study Guide ✓

## Stats
- 73 tests passing
- 11 ADRs written
- ruff, mypy, pytest all clean
- reproduce.sh --quick: 88 seconds
- Benchmark: Fashion-MNIST 20k, 5 methods + hnswlib reference

## Owner tasks remaining
- Push .github/workflows/ci.yml and pages.yml (token needs workflow scope)
- Enable GitHub Pages (Settings → Pages → Source: GitHub Actions)
- Make repo public
- Run every README command from a fresh clone
- Review study guide
- Take site screenshots for README

## Open problems
- FAISS incompatible with NumPy 2.x (numpy.distutils removed)
- GloVe-25 benchmark not run (time constraint)
