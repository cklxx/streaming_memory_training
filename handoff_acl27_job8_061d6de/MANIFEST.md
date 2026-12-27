# ACL27 GPU Handoff — Job 8 `pilot` (0–3) + `main` (0–39, `H3_CHUNKS=12`)

- **Pinned commit**: `061d6de758163517285d9a2d55ee163562bc5d8b` (unmodified `dev`)
- **H3_CODE commit**: `6e8436a70b7f83a4191d4986a8f404b1ad7cb0fc` (unmodified)
- **Environment**: Separate Python 3.11.15 H3 environment (`torch==2.10.0+cu128`, `diffusers@0fe91f03`, `safetensors==0.8.0`)
- **Hardware**: NVIDIA H20 (96 GB), 1 GPU per process, `local` scheduler (no SLURM)
- **Stages & parts**:
  - `pilot` (6 chunks): parts `0–3` (4/4 `exit 0`, `GPU_DONE`, `0.738` wall GPU-h / `0.549` infer GPU-h, `23.05 GB` peak)
  - `main` (`H3_CHUNKS=12`): parts `0–39` (40/40 `exit 0`, `GPU_DONE`, `14.606` wall GPU-h / `11.803` infer GPU-h, `23.05 GB` peak)
  - **Total `061d6de`**: `15.343` wall GPU-h (`12.352` infer GPU-h), `27,856` raw files (44 `run.json`, 44 logs, 4 `latents.pt`, 27,764 PNG frames)
- **PR #23 calibration runs (`smoke`, `pilot 4–7`, `reference 0–1`)**: Kept separate at original revision `7feab6cdaff26f2019d83e1249b4b5281295c0b8` in https://github.com/cklxx/streaming_memory_training/releases/tag/acl27-job8-7feab6c and https://github.com/cklxx/streaming_memory_training/tree/handoff-acl27-job8-7feab6c/handoff_acl27_job8_7feab6c (`6eecc71`).

## Full archives (PNG frames and pilot `latents.pt` kept off Git)

Download all archives from https://github.com/cklxx/streaming_memory_training/releases/tag/acl27-job8-061d6de and reconstruct:

```bash
tar -xzf acl27_job8_061d6de_json_and_logs.tar.gz
tar -xf acl27_job8_061d6de_pilot_0_3.tar
for i in 01 02 03 04 05 06 07 08 09 10; do
  tar -xf "acl27_job8_061d6de_main_shard${i}_of_10.tar"
done
sha256sum -c SHA256SUMS_061d6de.txt
```
