# ADR-011: Static Showcase Site

**Status:** Accepted (Phase 9). Proposed by the builder; owner review pending.

## Context

The project plan calls for a static site on GitHub Pages that demonstrates how HNSW works
and shows benchmark results. The site must work without external dependencies and be
readable on mobile (≥ 360px).

## Options Considered

### Option A: Vanilla HTML/CSS/JS with inline SVG (chosen)
- Pros: No build step, no dependencies, works offline, small footprint.
- Cons: More manual SVG code; no component framework.

### Option B: React/Vue SPA
- Pros: Component reuse, state management.
- Cons: Build step, large bundle, overkill for three sections.

### Option C: D3.js for charts
- Pros: Powerful, flexible.
- Cons: External dependency, 70 KB gzipped, complex API.

## Decision

Option A. The site uses:
- Vanilla JS with fetch() for JSON data
- Inline SVG for the HNSW demo (300 points, layer-0 edges, search traces)
- Hand-drawn SVG chart for recall-vs-QPS (log scale QPS axis)
- CSS grid for layout, media queries for mobile

Data comes from two JSON files exported by `bench/export_site_data.py`:
- `site/data/benchmark_summary.json` (~2 KB)
- `site/data/hnsw_demo.json` (~30 KB)

## Consequences

- No build step needed; `site/` is deployed directly by GitHub Pages.
- The HNSW demo uses real traces from `hnsw.search()` with the trace callback.
- Colours are never the only information carrier: the legend labels each method,
  and the results table provides exact numbers.
- Relative paths only (served under `/vector-search-from-scratch/`).

## When I Would Choose Differently

If the site had more than three interactive sections — for example, a live query
playground or parameter tuning interface — a React/Svelte SPA (Option B) would repay
the build-step cost through component reuse and state management. For complex charts
with interactions like brushing and zoom, D3.js (Option C) would be worth the
dependency. The vanilla approach works here because the site is small and static.
