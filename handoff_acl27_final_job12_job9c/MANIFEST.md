# ACL27 Final GPU Handoff: Job 12 and Job 9c (`55b7d53`)

- **Repository**: `RenaGao/streaming_memory_training` (Issue #20)
- **Pinned Revision**: `55b7d53d6d18585883b4ad864ecb0cc146ca640f`
- **Hardware**: NVIDIA H20 (96 GB VRAM), 1 visible CUDA GPU per process
- **Failures / Errors**: `0`

## Job Summary

| Job | Model & Task | Parts | Files | Smoke | Wall GPU-h | Policy GPU-h | Max Peak VRAM | Archive SHA-256 |
|---|---|---|---:|---|---:|---:|---:|---|
| 12 (P1) | `Qwen3.5-9B` Video-MME `DSorig` (900 videos) | `smoke 0` + `main 0–39` | 1,844 | `PASS` (`139 s`, `GPU_DONE`) | `36.382 h` | `29.177 h` | `19.90 GB` | `5f47c61ab70b7baaff357e7b8b442d307444d135fc4e5d4e3709dbc89a7a1d74` |
| 9c (P2) | `Qwen3.5-9B` Reversed Screen Activity (30 sessions) | `smoke 0` + `main 0–29` | 63 | `PASS` (`104 s`, `GPU_DONE`) | `3.011 h` | `2.671 h` | `19.72 GB` | `308c3f6287daae051c093716a8abe28145d42d7ef9ca4b24aa96aa3cb8eeee22` |

## Tree Layout

- `55b7d53d6d18585883b4ad864ecb0cc146ca640f/job12/smoke/` — smoke marker (`passed.json`), smoke output JSON, and raw JSONL
- `55b7d53d6d18585883b4ad864ecb0cc146ca640f/job12/main/` — 900 main video JSON files and 900 raw JSONL files (`main/raw/`)
- `55b7d53d6d18585883b4ad864ecb0cc146ca640f/job9c/smoke/` — smoke marker (`passed.json`) and held-out session 33 JSON
- `55b7d53d6d18585883b4ad864ecb0cc146ca640f/job9c/main/` — 30 main session JSON files (`0.json`–`29.json`)
- `55b7d53d6d18585883b4ad864ecb0cc146ca640f/logs/` — 41 Job 12 logs (`12_smoke_0`, `12_main_0..39`) and 31 Job 9c logs (`9c_smoke_0`, `9c_main_0..29`), all exiting `0` with `GPU_DONE`
- `SHA256SUMS_job12_55b7d53.txt` (`sha256: 91b82dec6f1f13efec9d0cae38fbc51c8c6ec6b9af2d2fde6934de84342d78e6`)
- `SHA256SUMS_job9c_55b7d53.txt` (`sha256: befa568319e12acb1b32d4d53c46165ff2d64c181e91232b12ddf2479e79e529`)
