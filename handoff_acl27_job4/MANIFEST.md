# ACL27 GPU Handoff — Job 4 `main` (parts 0–31, 103 videos)

- **Pinned commit**: `d8eb3610267c38f7689e560e44688492edc54cca` (unmodified `dev`)
- **Job / Stage / Parts**: Job `4`, stage `main`, parts `0–31` (all 103 LVBench videos, 1,549 questions × 4 shifts, 6 policies)
- **Hardware**: NVIDIA H20 (96 GB), 1 GPU per process, `local` scheduler (no SLURM)
- **Completion**: 32/32 parts exited `0` with `GPU_DONE 4 main P d8eb3610267c38f7689e560e44688492edc54cca`
- **GPU-hours**: `55.057` wall GPU-hours across all 32 parts (`52.409` GPU-hours summed across the 618 policy runs; part 6 completed cleanly via built-in resume after an external container restart)
- **Integrity**: 238/238 files (103 JSON + 103 NPZ + 32 logs) verified with SHA-256 and `np.isfinite` on all floating arrays; verified verbatim against `scripts/acl27/team.py <root> job4`

## Contents in this Git branch (text-only; zero `.npz` binaries)

- `d8eb3610267c38f7689e560e44688492edc54cca/job4/main/*.json` (103 files)
- `d8eb3610267c38f7689e560e44688492edc54cca/logs/4_main_*.log` (32 canonical `GPU_DONE` logs)
- `SHA256SUMS.txt` (all 238 files, including the 103 `.npz` trace files)

## Full `.npz` trace archives (GitHub Release, split under 2 GiB per asset)

Download all 6 archives from https://github.com/cklxx/streaming_memory_training/releases/tag/acl27-job4-d8eb361 and reconstruct the exact directory layout:

```bash
tar -xzf acl27_job4_d8eb361_json_and_logs.tar.gz
for i in 1 2 3 4 5; do
  tar -xf "acl27_job4_d8eb361_npz_shard${i}_of_5.tar"
done
sha256sum -c SHA256SUMS.txt
```
