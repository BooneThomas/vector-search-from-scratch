# Session Notes

**Current phase:** Review Pass
**Last update:** 2026-12-11 04:55 CET

## Review Pass Progress

### Completed
- Reopened build (removed worklog/DONE)
- Pushed .github/workflows/*.yml and uv.lock (token now has workflow scope)
- Fixed 4 bench files: ruff format applied
- Added "When I Would Choose Differently" to ADR-008, ADR-010, ADR-011
- Updated GloVe config to 100k vectors with full parameter grids
- Expanded STUDY_GUIDE: pitch (30s + 2min), 20 interview questions, weak points,
  numbers to know, demo script, 3 exercises, cheat sheet (196 → 500+ lines)
- Added BUILD_LOG entries for Phases 2, 3, 4, 5, 8, 9, 10 with owner checks
  (was missing 7 of 15 phases)
- Clean clone verified: 103 tests, ruff, format, mypy all pass

### In Progress
- GloVe-25 100k benchmark rerun (running since ~04:44, estimated 20-30 min total)
  - Config: 100k vectors, full parameter grids (ef 10-320, nprobe 1-64), 3 repeats
  - Budget check: 5k build = 23s → 100k estimated ~10.5 min (within 30 min budget)

### Still To Do
- Process GloVe-25 100k results when benchmark finishes
- Update BENCHMARK.md with new GloVe numbers
- Update README GloVe section
- Regenerate plots and site data
- Write review pass audit section in BUILD_LOG
- Full wrap-up at 11:30

## Stats
- 103 tests passing
- 15 ADRs (all with "When I Would Choose Differently" sections)
- ruff, mypy, format all clean
- reproduce.sh --quick: ~92 seconds
- BUILD_LOG: 15 phases with owner checks (5 questions each)
- STUDY_GUIDE: 20 interview questions, pitch, exercises, cheat sheet

## Completed phases (from build session)
- Phase 0-10: all complete
- Phase X1-X4: all complete

## Open problems
- FAISS incompatible with NumPy 2.x (numpy.distutils removed)
- GloVe-25 benchmark previously at 20k, rerunning at 100k
