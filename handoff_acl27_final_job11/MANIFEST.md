# ACL27 Final GPU Handoff: Job 11 (`8d87116`)

- **Repository**: `RenaGao/streaming_memory_training` (Issue #20)
- **Rank & Job**: Rank 1 (P0) · Job 11 (`Qwen3-VL-8B-Instruct` LVBench: `base`, `recent`, `rand`, `arrival`, `sum`)
- **Pinned Revision**: `8d87116dee1fed5208d29e8f25e94c5421222633` (separate clean retry checkout; earlier `55b7d53` smoke failure log preserved separately)
- **Hardware**: NVIDIA H20 (96 GB VRAM), 1 visible CUDA GPU per process
- **Parts**: `smoke 0` + `main 0–31` (`103` videos)
- **Files**: `139` (`103` main JSON + smoke video JSON + `smoke/passed.json` + `33` canonical `8d87116` logs all `GPU_DONE` + `1` preserved `55b7d53` initial smoke failure log)
- **Smoke Gate**: `PASS` (`86 s`, `peak_gb=48.13`, `GPU_DONE`)
- **Elapsed GPU-Hours**: `47.922 h` wall (`45.772 h` policy GPU-h)
- **Max Peak VRAM**: `48.13 GB` (smoke FP32 copy) / `19.14 GB` (main BF16 FlashAttention 2)
- **Failures / Errors (`8d87116`)**: `0`
- **Preserved Prior Log (`55b7d53`)**: `55b7d53d6d18585883b4ad864ecb0cc146ca640f/logs/11_smoke_0_local_1798374113_506105.log`
- **Archive SHA-256 (`acl27_job11_8d87116.tar.gz`)**: `ae9b361b147c40cb954fe6891166e15a20e5106a51ce140d020cc9d4721fb6a5`
- **Manifest SHA-256 (`SHA256SUMS_job11_8d87116.txt`)**: `f0992e2d0e4df3cfde7fb5bfa4918bf0b32958c799f2ba5138b8578474ff5c4b`
