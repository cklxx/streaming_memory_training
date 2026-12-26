# ACL27 GPU Checks Raw Delivery (`d8eb361`)

Pinned commit: `d8eb3610267c38f7689e560e44688492edc54cca`
Runbook: `tasks/ACL27_GPU.md`
Tracking issue: https://github.com/RenaGao/streaming_memory_training/issues/20

Large binary outputs (Job 4 `.npz` and Job 8 `.png` frames) are kept off Git and published as a GitHub Release archive:
- Archive (`152 MB`, 296 files): https://github.com/cklxx/streaming_memory_training/releases/download/acl27-checks-d8eb361/acl27_checks_d8eb361.tar.gz
- Archive SHA256: `d90641db428a2282e639fd01d10762ad10e4442274dce00aa6fa6ced98e38183`
- Per-file checksums (all 296 files): `handoff_acl27_checks/SHA256SUMS.txt`

## Completed Checks

| Job | Stage | Part | GPU | Scheduler ID | Wall time | GPU-hours | Exit | Marker | Raw outputs in archive |
|---|---|---:|---|---|---:|---:|---:|---|---|
| 4 | `smoke` | 0 | NVIDIA H20 (96 GB) | local (no SLURM) | 552 s | 0.153 | 0 | `GPU_DONE 4 smoke 0` | `job4/smoke/{iA_69g87Ilw,LLSJrEgOOtw,QWXlvx1GoTY}.{json,npz}` |
| 9 | `smoke` | 0 | NVIDIA H20 (96 GB) | local (no SLURM) | 286 s | 0.079 | 0 | `GPU_DONE 9 smoke 0` | `job9/smoke/30.json` |
| 9 | `read` | 0 | NVIDIA H20 (96 GB) | local (no SLURM) | 142 s | 0.039 | 0 | `GPU_DONE 9 read 0` | `job9/read/{30,31,32,33}.json`, `job9/read-blank/{30,31,32,33}.json` |
| 8 | `smoke` | 0 | NVIDIA H20 (96 GB) | local (no SLURM) | 921 s | 0.256 | 0 | `GPU_DONE 8 smoke 0` | `job8/smoke-5/00/run.json`, `0000.png`–`0275.png` (276 frames) |

## Environment Notes

- Jobs 4 and 9: Python 3.10, `torch==2.10.0+cu128`, `transformers==5.5.4`, `flash-attn==2.8.3+cu128torch2.10`, `fla-core==0.5.2`, `accelerate==1.13.0`, `decord==0.6.0`, local `Qwen3.5-9B`.
- Job 8: separate Python 3.11.15 environment, `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`, `transformers==5.5.4`, `accelerate==1.13.0`, `diffusers @ 0fe91f0368fa636e43701120873fd4270a2e0915`, `H3_CODE @ 781fd16dcd4f5b9d313d978d0ba5eccc0b0bb648`, `H3_MODEL @ 12253298adb81e36757eabebb81d2ba1c0cc70cc`. Note: pinned `diffusers@0fe91f03` disables safetensors when `safetensors==0.7.0` (`requires safetensors>=0.8.0`), so `safetensors==0.8.0` was installed.
