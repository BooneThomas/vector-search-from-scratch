# Session Notes

**Current phase:** Review Pass (complete, awaiting wrap-up at 11:30)
**Last update:** 2026-12-11 06:15 CET

## Review Pass Progress

### Completed
- Reopened build (removed worklog/DONE)
- Pushed .github/workflows/*.yml and uv.lock (token now has workflow scope)
- Fixed 4 bench files: ruff format applied
- Added "When I Would Choose Differently" to ADR-008, ADR-010, ADR-011
- GloVe-25 benchmark rerun at 100k vectors (was 20k)
  - Full parameter grids (ef 10-320, nprobe 1-64), 3 repeats
  - Key results: heuristic ef=40 → 0.957 recall, 1,397 QPS; hnswlib ~10× faster
  - Updated BENCHMARK.md, README, STUDY_GUIDE, BUILD_LOG with new numbers
  - Regenerated plots and site data
- Expanded STUDY_GUIDE: pitch (30s + 2min), 20 interview questions, weak points,
  numbers to know, demo script, 3 exercises, cheat sheet (196 → 500+ lines)
- Added BUILD_LOG entries for Phases 2, 3, 4, 5, 8, 9, 10 with owner checks
  (was missing 7 of 15 phases)
- Added missing GLOSSARY terms (recall-QPS curve, Pareto front, warm-up queries)
- Updated PROGRESS.md (stale entries about workflows not pushed, uv.lock)
- Fixed export_site_data.py to handle non-benchmark result directories
- Parameter sweep completed: 18 configs (M × ef_c × selection), 108 data points
  - Best heuristic: M=16 ef_c=50 → 0.992 recall, 1,568 QPS, 37s build
  - Best simple: M=32 ef_c=100 → 0.994 recall, 1,318 QPS, 575s build
  - Heuristic achieves equivalent recall with 16× faster build
- Added heuristic selection tests (2 new tests: drops redundant, simple keeps closest)
- Clean clone verified: 105 tests, ruff, format, mypy all pass
- reproduce.sh --quick verified: 167s, 105 passed
- Updated test count from 103 to 105 across all docs
- Review pass audit: all criteria PASS except FAISS (documented NumPy 2.x limitation)

### Still To Do
- Wrap-up at 11:30 CET per BUILD_RULES.md §8

## Stats
- 105 tests passing
- 15 ADRs (all with "When I Would Choose Differently" sections)
- ruff, mypy, format all clean
- reproduce.sh --quick: ~167 seconds
- BUILD_LOG: 15 phases with owner checks (5 questions each)
- STUDY_GUIDE: 20 interview questions, pitch, exercises, cheat sheet
- Benchmarks: Fashion-MNIST 20k (784-D) + GloVe-25 100k (25-D) + sweep (10k)

## Completed phases (from build session)
- Phase 0-10: all complete
- Phase X1-X4: all complete

## Open problems
- FAISS incompatible with NumPy 2.x (numpy.distutils removed) — documented as limitation
