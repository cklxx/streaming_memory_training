# GPU Handoff 2026-12-23 — Raw Audit Manifest

## Environment & Provenance

- **Upstream base commit**: `0f23eb0bab6efc50c352cdeffd98bb76e9b2a9c6` (`dev`, zero code modifications)
- **Python environment**: `Python 3.10.20` (`arle`) / `3.10.22` (`h20b`), `torch==2.10.0+cu128`, `transformers==5.5.4`, `flash-attn==2.8.3`, `flash-linear-attention==0.5.2`, `fla-core==0.5.2`, `decord==0.6.0`, `av==13.1.0`, `qwen-vl-utils==0.0.14`
- **Hardware**: NVIDIA H20 96 GB (12 GPUs across two nodes; zero OOM, zero exit code 3, zero retries)
- **Checksums**: [SHA256SUMS.txt](SHA256SUMS.txt) covers all 392 output and log files across `job1/`, `job2/`, and `job3/`

## Completeness (§6)

```
Job 1 62 videos, missing: []
Job 2 47 videos, missing: []
Job 3 103 videos, missing: []
```

## Job 1 — Qwen3.5-9B Main Comparison (`m161.py`, parts 12–31 / 32)

- **Smoke CHECK**: `CHECK {"stream150_base_eq_stream100": true, "other_self_eq_base": "3/3", "other_shift_eq_base": "3/3", "other_shift_maxdiff": 0.125, "C_zero_bias_eq_base": "3/3", "pass": true, "content_control_ok": true}`
- **Coverage**: 62 videos, 942 questions, 62 `.jsonl`, 62 `.store.npz`, 20 first-video `.other.jsonl` (`other@o0` 942/942), `P=14` on all 62 videos, `27.55` GPU-h

### Subset Summary (parts 12–31, 62 videos / 942 questions)

| Stream | Orig. Correct | Orig. % | 4-Order Mean % |
|---|---:|---:|---:|
| `base` | 520 | 55.20 | 55.84 |
| `DSorig` | 453 | 48.09 | 49.50 |
| `Brand` | 444 | 47.13 | 48.54 |
| `Brec` | 357 | 37.90 | 39.73 |
| `other` | 299 | 31.74 | 34.08 |
| `Q` | 256 | 27.18 | 28.95 |

| Comparison | Orig. [95% CI] | 4-Order [95% CI] |
|---|---|---|
| `base - Brand` | +8.07 [+5.49, +10.68] | +7.30 [+5.19, +9.45] |
| `base - Brec` | +17.30 [+13.15, +21.18] | +16.11 [+13.04, +19.62] |
| `base - DSorig` | +7.11 [+4.21, +10.09] | +6.34 [+4.31, +8.48] |
| `base - other` | +23.46 [+19.59, +27.39] | +21.76 [+18.75, +24.87] |
| `base - Q` | +28.03 [+23.56, +32.37] | +26.88 [+23.54, +30.35] |

### All 20 Full-Part CHECK Records

| Part | `pass` | `eq_stream100` | `other_self` | `other_shift` | `maxdiff` | `content_control_ok` | `ALL_DONE161` |
|---|---|---|---|---|---:|---|---|
| p12 | True | True | 13/13 | 13/13 | 0.125 | True | True |
| p13 | True | True | 19/19 | 19/19 | 0.125 | True | True |
| p14 | True | True | 13/13 | 13/13 | 0.1251 | True | True |
| p15 | True | True | 20/20 | 20/20 | 0.125 | True | True |
| p16 | True | True | 13/13 | 12/13 | 0.25 | False | True |
| p17 | True | True | 15/15 | 15/15 | 0.125 | True | True |
| p18 | True | True | 17/17 | 16/17 | 0.125 | False | True |
| p19 | True | True | 18/18 | 18/18 | 0.25 | True | True |
| p20 | True | True | 16/16 | 15/16 | 0.125 | False | True |
| p21 | True | True | 13/13 | 13/13 | 0.125 | True | True |
| p22 | True | True | 18/18 | 17/18 | 0.125 | False | True |
| p23 | True | True | 20/20 | 20/20 | 0.125 | True | True |
| p24 | True | True | 15/15 | 15/15 | 0.125 | True | True |
| p25 | True | True | 18/18 | 18/18 | 0.125 | True | True |
| p26 | True | True | 13/13 | 13/13 | 0.375 | False | True |
| p27 | True | True | 26/26 | 26/26 | 0.25 | True | True |
| p28 | True | True | 14/14 | 14/14 | 0.125 | True | True |
| p29 | True | True | 18/18 | 18/18 | 0.125 | True | True |
| p30 | True | True | 11/11 | 11/11 | 0.125 | True | True |
| p31 | True | True | 18/18 | 18/18 | 0.125 | True | True |

## Job 2 — Qwen3.5-9B Score Weighting (`m173.py`, parts 23–39 / 40, `--mode seq`)

- **Smoke CHECK**: `CHECK {"weight_mean_dev": 2.384185791015625e-07, "over_base_max": 0, "seq_base_eq_stream100": true, "sal_one_score_maxrel": 3.691069139222236e-07, "sal_one_tokens_vs_base": 0.9866555462885738, "sal_one_answers_eq_base": "14/14", "pass": true, "sal_weights_eq_m172": true, "batch_answers_eq_seq": 0.9892857142857143, "batch_tokens_vs_seq_min": 0.9715214067278287, "batch_letter_maxdiff": 0.375, "batch_speedup": 2.17, "BATCH_OK": false, "gb_peak": 21.3}`
- **Coverage**: 47 videos, 712 questions, 17/17 parts `ALL_DONE173`, `P=14` on all 47 videos, `19.84` GPU-h

### All 17 Full-Part Completion Records

| Part | Videos | End Token | Clean Pass |
|---|---:|---|---|
| p23 | 3 | `ALL_DONE173` | True |
| p24 | 3 | `ALL_DONE173` | True |
| p25 | 3 | `ALL_DONE173` | True |
| p26 | 3 | `ALL_DONE173` | True |
| p27 | 3 | `ALL_DONE173` | True |
| p28 | 3 | `ALL_DONE173` | True |
| p29 | 3 | `ALL_DONE173` | True |
| p30 | 3 | `ALL_DONE173` | True |
| p31 | 3 | `ALL_DONE173` | True |
| p32 | 3 | `ALL_DONE173` | True |
| p33 | 2 | `ALL_DONE173` | True |
| p34 | 2 | `ALL_DONE173` | True |
| p35 | 2 | `ALL_DONE173` | True |
| p36 | 2 | `ALL_DONE173` | True |
| p37 | 3 | `ALL_DONE173` | True |
| p38 | 3 | `ALL_DONE173` | True |
| p39 | 3 | `ALL_DONE173` | True |

### Official `an173.py` Output (47-video subset)

```
questions 712 videos 47 video rows 47 | expected 1549 / 103
GPU types (videos): {'NVIDIA H20': 47}
videos run on Spartan: 0 | on the handoff cluster: 47
mode: {'seq': 47} | WCAP {5.0} | TOPF {0.25}
per-video checks: max |weight mean - 1| 2.384185791015625e-07 | max over_base 0 | videos missing checks 0
same number of stored entries per layer in all 5 streams, every video: True
GPU-hours (sum of per-video totals): 19.84 | peak GB 20.4

| stream | correct (orig.) | orig. % | mean of 4 orders % |
|---|---|---|---|
| base | 387 | 54.35 | 54.74 |
| sal | 379 | 53.23 | 53.76 |
| shuf | 392 | 55.06 | 54.88 |
| top | 385 | 54.07 | 53.30 |
| rand25 | 385 | 54.07 | 54.67 |
| Q | 189 | 26.54 | 28.44 |

| comparison | orig. order [95% CI] | flips + / - (orig.) | mean of 4 orders [95% CI] |
|---|---|---|---|
| sal - base | -1.12 [-3.00, +0.99] | +23 / -31 | -0.98 [-2.27, +0.36] |
| sal - shuf | -1.83 [-3.77, +0.29] | +20 / -33 | -1.12 [-2.43, +0.15] |
| shuf - base | +0.70 [-0.70, +2.16] | +17 / -12 | +0.14 [-0.65, +1.00] |
| top - base | -0.28 [-2.12, +1.63] | +31 / -33 | -1.44 [-2.87, +0.07] |
| top - rand25 | +0.00 [-2.51, +2.62] | +31 / -31 | -1.37 [-2.96, +0.21] |
| rand25 - base | -0.28 [-2.23, +1.67] | +21 / -23 | -0.07 [-0.97, +0.86] |
| base - Q | +27.81 [+22.97, +32.94] | +249 / -51 | +26.30 [+22.61, +30.28] |

T018 §0 outcome (original order):
  sal: not measurable at this size (report count and CI; no method change)
  top: not measurable at this size (report count and CI; no method change)

longer half of the videos (> 4121 chunks = 68.7 min; 365 q) vs shorter half (347 q), orig. order | 4-order mean:
| sal - base | longer: -1.64 [-3.92, +0.77] | -0.68 [-2.79, +1.25] | shorter: -0.58 [-3.68, +2.79] | -1.30 [-3.00, +0.51] |
| sal - shuf | longer: -2.19 [-4.91, +0.60] | -0.89 [-2.96, +1.07] | shorter: -1.44 [-4.37, +1.71] | -1.37 [-3.17, +0.26] |
| shuf - base | longer: +0.55 [-1.39, +2.37] | +0.21 [-1.03, +1.54] | shorter: +0.86 [-1.38, +3.13] | +0.07 [-0.95, +1.07] |
| top - base | longer: -0.55 [-2.27, +1.37] | -1.10 [-3.13, +0.95] | shorter: +0.00 [-3.19, +3.60] | -1.80 [-3.91, +0.46] |
| top - rand25 | longer: +0.27 [-2.22, +2.99] | -1.03 [-2.83, +0.67] | shorter: -0.29 [-4.56, +4.74] | -1.73 [-4.40, +1.10] |
| rand25 - base | longer: -0.82 [-3.17, +1.34] | -0.07 [-1.10, +0.94] | shorter: +0.29 [-2.98, +3.35] | -0.07 [-1.55, +1.51] |

per question type, stream - base, orig. order [95% CI] (questions):
| entity recognition (282) | base 52.5 % | sal +1.06 [-1.73, +4.33] | shuf +1.06 [-1.18, +3.62] | top +1.42 [-2.01, +5.22] | rand25 +1.06 [-2.18, +4.62] |
| event understanding (250) | base 56.8 % | sal -2.00 [-5.73, +1.87] | shuf +2.40 [+0.00, +4.91] | top -0.40 [-3.83, +3.21] | rand25 +0.40 [-2.03, +2.60] |
| key information retrieval (74) | base 63.5 % | sal -1.35 [-6.10, +3.12] | shuf -1.35 [-4.48, +0.00] | top -1.35 [-8.11, +4.62] | rand25 -1.35 [-7.55, +4.35] |
| reasoning (54) | base 53.7 % | sal +0.00 [-6.90, +7.41] | shuf +1.85 [+0.00, +6.12] | top -1.85 [-7.84, +4.26] | rand25 -1.85 [-8.57, +4.48] |
| summarization (20) | base 35.0 % | sal -5.00 [-26.32, +11.76] | shuf -5.00 [-18.18, +0.00] | top -5.00 [-25.00, +12.51] | rand25 +0.00 [-15.81, +13.33] |
| temporal grounding (32) | base 43.8 % | sal -12.50 [-25.00, +0.00] | shuf -9.38 [-19.44, +0.00] | top -6.25 [-18.18, +5.71] | rand25 -12.50 [-23.81, -2.94] |
```

## Job 3 — Gemma 4 E4B Two-Pass Read (`gemma3r.py`, `lvb20` + `lvb_full`)

- **Smoke CHECK_READ**: `CHECK_READ {"ours": {"unlimited_eq_full": true, "ochk_ok": true, "probe_eq": true, "content_prefix_ok": true, "zero_bias_eq": true, "uniform_eq": true, "inf_bias_eq_hidden": true, "onehot_cols_ok": true, "bias_effect_maxdiff": 0.00257, "bias_moves_weights": 0.25488, "bias_effect_ok": true, "random_bias_changes_letters": true, "cache_unchanged": true, "ok": true}, "rand": {"unlimited_eq_full": true, "ochk_ok": true, "probe_eq": true, "content_prefix_ok": true, "zero_bias_eq": true, "uniform_eq": true, "inf_bias_eq_hidden": true, "onehot_cols_ok": true, "bias_effect_maxdiff": 0.00237, "bias_moves_weights": 0.32324, "bias_effect_ok": true, "random_bias_changes_letters": true, "cache_unchanged": true, "ok": true}, "pass": true}`
- **Coverage**: `lvb20` 20/20 (5 parts, 2.25 GPU-h) + `lvb_full` 103/103 (26 parts, 16.17 GPU-h); 32/32 processes `ALL_DONE_GEMMA3R`

### All 31 Full-Part CHECK Records

| Part | `CHECK` | `CHECK_READ` | `ALL_DONE_GEMMA3R` |
|---|---|---|---|
| sub_0 | True | True | True |
| sub_1 | True | True | True |
| sub_2 | True | True | True |
| sub_3 | True | True | True |
| sub_4 | True | True | True |
| full_0 | True | True | True |
| full_1 | True | True | True |
| full_2 | True | True | True |
| full_3 | True | True | True |
| full_4 | True | True | True |
| full_5 | True | True | True |
| full_6 | True | True | True |
| full_7 | True | True | True |
| full_8 | True | True | True |
| full_9 | True | True | True |
| full_10 | True | True | True |
| full_11 | True | True | True |
| full_12 | True | True | True |
| full_13 | True | True | True |
| full_14 | True | True | True |
| full_15 | True | True | True |
| full_16 | True | True | True |
| full_17 | True | True | True |
| full_18 | True | True | True |
| full_19 | True | True | True |
| full_20 | True | True | True |
| full_21 | True | True | True |
| full_22 | True | True | True |
| full_23 | True | True | True |
| full_24 | True | True | True |
| full_25 | True | True | True |

### Official `an_lvb20.out`

```
# gemma-3 results/rg3/lvb20: 20 videos, 314 questions; full LVBench: False; first-video checks recorded: 5
ours: judge layers [(17, 23)]; probe read = plain read 1256/1256; suffix split ok 1256/1256; videos bypassed 0; cr_scale min 1.0
rand: judge layers [(17, 23)]; probe read = plain read 1256/1256; suffix split ok 1256/1256; videos bypassed 0; cr_scale min 1.0

| read | ours, original | ours, mean of orders | rand, original | rand, mean of orders |
|---|---|---|---|---|
| plain | 46.8 | 48.6 | 41.7 | 38.3 |
| raw | 49.0 | 50.2 | 43.3 | 40.1 |
| raw_nogate | 50.0 | 49.6 | 46.2 | 42.2 |
| sub | 49.0 | 50.8 | 43.6 | 39.6 |
| sub_ts | 48.7 | 50.6 | 44.3 | 40.7 |
| other | 47.5 | 47.7 | 42.7 | 38.8 |

| store | difference | original order | flips + / - | mean of orders |
|---|---|---|---|---|
| ours | raw - plain | +2.2 [-1.6, +5.9] | 19 / 12 | +1.6 [-0.5, +3.7] |
| ours | raw_nogate - plain | +3.2 [+0.0, +6.4] | 29 / 19 | +1.0 [-1.8, +3.7] |
| ours | sub - plain | +2.2 [-1.7, +6.3] | 18 / 11 | +2.2 [+0.2, +4.4] |
| ours | sub_ts - plain | +1.9 [-2.3, +6.3] | 17 / 11 | +2.0 [-0.2, +4.2] |
| ours | other - plain | +0.6 [-2.1, +3.6] | 19 / 17 | -0.9 [-2.7, +0.9] |
| ours | sub - raw | +0.0 [-1.5, +1.6] | 4 / 4 | +0.6 [-0.1, +1.3] |
| ours | raw - raw_nogate | -1.0 [-3.5, +1.6] | 10 / 13 | +0.6 [-1.7, +2.6] |
| ours | sub - other | +1.6 [-1.3, +4.5] | 17 / 12 | +3.1 [+1.2, +5.1] |
| rand | raw - plain | +1.6 [-0.3, +3.8] | 6 / 1 | +1.8 [+0.7, +3.1] |
| rand | raw_nogate - plain | +4.5 [+1.2, +8.3] | 26 / 12 | +3.9 [+1.2, +6.7] |
| rand | sub - plain | +1.9 [+0.0, +4.4] | 9 / 3 | +1.4 [-0.3, +3.3] |
| rand | sub_ts - plain | +2.5 [+0.3, +5.0] | 11 / 3 | +2.4 [+0.5, +4.4] |
| rand | other - plain | +1.0 [-0.3, +2.3] | 5 / 2 | +0.5 [-0.3, +1.3] |
| rand | sub - raw | +0.3 [-1.2, +2.1] | 3 / 2 | -0.5 [-1.8, +0.7] |
| rand | raw - raw_nogate | -2.9 [-6.7, +0.7] | 11 / 20 | -2.1 [-4.4, +0.3] |
| rand | sub - other | +1.0 [-0.9, +2.9] | 6 / 3 | +0.9 [-0.8, +2.6] |

plain read, ours - rand: original +5.1 [-0.3, +10.5], mean of orders +10.3 [+6.0, +14.6]

| read | gain(ours) - gain(rand), original | mean of orders |
|---|---|---|
| raw | +0.6 [-3.5, +4.6] | -0.2 [-2.6, +2.0] |
| raw_nogate | -1.3 [-5.2, +2.6] | -2.9 [-6.8, +1.3] |
| sub | +0.3 [-3.5, +4.3] | +0.9 [-1.6, +3.2] |
| sub_ts | -0.6 [-4.7, +3.8] | -0.4 [-2.9, +2.0] |
| other | -0.3 [-3.4, +2.8] | -1.4 [-3.2, +0.5] |

Rules (raw read, mean of orders): G0 False | G1 True | G2 False
Reading: SUBSET, decides nothing; look at the checks, the direction and the evidence table

Evidence (offline): attention on the evidence seconds / stored entries there, median over questions (span <= 120 s, original order; 1 = no better than chance)
| store | layer | raw | sub | raw > 1 | n |
|---|---|---|---|---|---|
| ours | 17 | 2.85 | 3.51 | 0.83 | 264 |
| ours | 23 | 1.97 | 2.02 | 0.83 | 271 |
| rand | 17 | 2.05 | 2.15 | 0.81 | 277 |
| rand | 23 | 1.71 | 1.91 | 0.78 | 277 |

Bias strength (logits, original order): ours.raw -1.77..1.76; ours.raw_nogate -2.77..2.75; ours.sub -1.76..1.51; ours.sub_ts -2.14..2.02; ours.other -1.76..1.51; rand.raw -0.23..0.36; rand.raw_nogate -1.36..2.11; rand.sub -0.43..0.55; rand.sub_ts -1.11..1.50; rand.other -0.43..0.55

GPU time (per-video totals): 2.25 h; peak 21.5 GB; GPUs ['NVIDIA H20']; jobs ['None']
```

### Official `an_full.out`

```
# gemma-3 results/rg3/lvb_full: 103 videos, 1549 questions; full LVBench: True; first-video checks recorded: 26
ours: judge layers [(17, 23)]; probe read = plain read 6196/6196; suffix split ok 6196/6196; videos bypassed 0; cr_scale min 1.0
rand: judge layers [(17, 23)]; probe read = plain read 6196/6196; suffix split ok 6196/6196; videos bypassed 0; cr_scale min 1.0

| read | ours, original | ours, mean of orders | rand, original | rand, mean of orders |
|---|---|---|---|---|
| plain | 43.3 | 44.3 | 34.1 | 34.6 |
| raw | 44.0 | 44.5 | 34.2 | 35.2 |
| raw_nogate | 44.2 | 43.9 | 36.9 | 38.1 |
| sub | 44.7 | 45.1 | 34.5 | 35.4 |
| sub_ts | 44.9 | 45.3 | 34.5 | 35.8 |
| other | 41.5 | 42.2 | 33.7 | 34.7 |

| store | difference | original order | flips + / - | mean of orders |
|---|---|---|---|---|
| ours | raw - plain | +0.6 [-1.0, +2.3] | 91 / 81 | +0.2 [-0.8, +1.2] |
| ours | raw_nogate - plain | +0.9 [-0.9, +2.7] | 137 / 123 | -0.4 [-1.6, +0.7] |
| ours | sub - plain | +1.4 [-0.1, +2.9] | 92 / 71 | +0.8 [-0.1, +1.8] |
| ours | sub_ts - plain | +1.5 [+0.0, +3.1] | 97 / 73 | +1.0 [+0.0, +1.9] |
| ours | other - plain | -1.8 [-3.2, -0.4] | 69 / 97 | -2.1 [-3.1, -1.2] |
| ours | sub - raw | +0.7 [-0.1, +1.5] | 30 / 19 | +0.6 [+0.2, +1.1] |
| ours | raw - raw_nogate | -0.3 [-1.5, +1.1] | 67 / 71 | +0.6 [-0.2, +1.5] |
| ours | sub - other | +3.2 [+1.9, +4.5] | 106 / 57 | +2.9 [+1.9, +4.0] |
| rand | raw - plain | +0.1 [-0.7, +1.0] | 24 / 22 | +0.5 [+0.1, +1.0] |
| rand | raw_nogate - plain | +2.8 [+1.3, +4.5] | 109 / 65 | +3.5 [+2.5, +4.5] |
| rand | sub - plain | +0.4 [-0.7, +1.5] | 37 / 31 | +0.8 [+0.2, +1.4] |
| rand | sub_ts - plain | +0.5 [-0.7, +1.6] | 44 / 37 | +1.1 [+0.5, +1.8] |
| rand | other - plain | -0.4 [-1.3, +0.5] | 20 / 26 | +0.0 [-0.4, +0.5] |
| rand | sub - raw | +0.3 [-0.5, +1.0] | 17 / 13 | +0.2 [-0.2, +0.6] |
| rand | raw - raw_nogate | -2.7 [-4.3, -1.2] | 51 / 93 | -2.9 [-3.9, -2.0] |
| rand | sub - other | +0.8 [-0.3, +1.8] | 39 / 27 | +0.7 [+0.1, +1.3] |

plain read, ours - rand: original +9.2 [+6.8, +11.8], mean of orders +9.7 [+7.7, +11.7]

| read | gain(ours) - gain(rand), original | mean of orders |
|---|---|---|
| raw | +0.5 [-1.3, +2.4] | -0.4 [-1.4, +0.8] |
| raw_nogate | -1.9 [-4.4, +0.5] | -3.9 [-5.5, -2.4] |
| sub | +1.0 [-0.8, +2.8] | +0.0 [-1.0, +1.2] |
| sub_ts | +1.1 [-0.8, +3.1] | -0.2 [-1.3, +1.0] |
| other | -1.4 [-3.1, +0.3] | -2.2 [-3.2, -1.2] |

Rules (raw read, mean of orders): G0 False | G1 True | G2 False
Reading: works on Gemma, but as a read that any store gets

Evidence (offline): attention on the evidence seconds / stored entries there, median over questions (span <= 120 s, original order; 1 = no better than chance)
| store | layer | raw | sub | raw > 1 | n |
|---|---|---|---|---|---|
| ours | 17 | 2.33 | 2.86 | 0.77 | 1104 |
| ours | 23 | 1.75 | 1.60 | 0.79 | 1127 |
| rand | 17 | 1.64 | 1.74 | 0.72 | 1214 |
| rand | 23 | 1.50 | 1.62 | 0.72 | 1213 |

Bias strength (logits, original order): ours.raw -1.89..1.81; ours.raw_nogate -2.87..2.75; ours.sub -1.90..1.65; ours.sub_ts -2.14..2.04; ours.other -1.90..1.65; rand.raw -0.27..0.42; rand.raw_nogate -1.47..2.29; rand.sub -0.50..0.62; rand.sub_ts -1.11..1.41; rand.other -0.50..0.62

GPU time (per-video totals): 16.17 h; peak 23.0 GB; GPUs ['NVIDIA H20']; jobs ['None']
```
