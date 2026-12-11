# Environment

Recorded during Phase 0 on 2026-12-11.

## Hardware

| Property | Value |
|----------|-------|
| CPU | ARM aarch64, 2 cores, 1 thread/core |
| L1d/L1i cache | 128 KiB each (2 instances) |
| L2 cache | 4 MiB (2 instances) |
| L3 cache | 36 MiB |
| RAM | 7.6 GiB total |
| Disk | 100 GB NVMe, ~93 GB free |
| OS | Amazon Linux 2023, kernel 6.18.65-130.183.amzn2023.aarch64 |
| Note | Shared cloud VM (EC2); timings are only comparable within one run |

## Software

| Property | Value |
|----------|-------|
| Python | 3.12.16 (installed via uv) |
| numpy | 1.26.4 |
| numpy BLAS | OpenBLAS (gcc 10.2.1) |
| h5py | 3.12.1 |
| pytest | 8.3.4 |
| hypothesis | 6.119.3 |
| ruff | 0.8.4 |
| mypy | 1.13.0 |
| hnswlib | 0.8.0 |
| faiss-cpu | 1.9.0.post1 |
| FastAPI | 0.115.6 |
| matplotlib | 3.9.3 |

## Reachability

| Service | HTTP status |
|---------|-------------|
| ann-benchmarks.com | 301 (redirect, reachable) |
| pypi.org | 200 |
