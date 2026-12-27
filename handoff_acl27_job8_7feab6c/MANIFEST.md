# ACL27 Job 8 Corrected Calibration Outputs (`7feab6c`, PR #23)

- **Revision**: `7feab6cdaff26f2019d83e1249b4b5281295c0b8` (PR #23 `fix-acl27-job8-scene-cut`)
- **H3_CODE**: `6e8436a70b7f83a4191d4986a8f404b1ad7cb0fc`
- **Included stages & parts** (not repeated at `061d6de` per Issue #20 instructions):
  - `smoke` part `0` (5 chunks, subject 5, `frozen`)
  - `pilot` parts `4–7` (6 chunks, subject 6, `recent` / `random` / `decay` / `frozen`, with `latents.pt`)
  - `reference` parts `0–1` (6 chunks, subjects 5 & 6, `full`, with `latents.pt`)
- **Hardware**: NVIDIA H20 (96 GB), 1 GPU per process, `local` scheduler (no SLURM)
- **Completion**: 7/7 `exit 0` with `GPU_DONE`; `0.997` GPU-hours compute (`3,587.9 s` summed denoise+prefill+decode)
- **Full archive with PNG frames and `latents.pt` (2,282 files, 1.342 GiB, off Git)**: https://github.com/cklxx/streaming_memory_training/releases/tag/acl27-job8-7feab6c
