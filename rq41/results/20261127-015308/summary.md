# RQ4.1 final analysis

Generated from 54 checkpoints. Intervals: 95% percentile bootstrap, 10,000 replicates, seed 0; MMLU resampled within subject, bits per byte by window. Plan: `rq41/analysis_plan_v1.json` (decision log d-02 to d-11).

**Notes from extraction**

- duplicate core3 bundle for team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@11444: kept /scratch/gw1b-class/users/hanc26/rq41_outputs/suite-p1-core-20261120-023353/e6a-s0-11444/core3, ignored /scratch/gw1b-class/users/hanc26/rq41_outputs/suite-p6-reproduce-20261126-201934/repro-e6a-s0-11444/core3

## H1 and seed noise: primary_e6_adamw (primary h1 comparison and seed spread (d-02 to d-05))

Earlier step 7630 vs later step 11444 within each seed; spread = range of the three later scores. Holm-Bonferroni across the 8 tested measures.

| Measure | Later scores (s0, s1, s2) | Spread (range) | SD [95% CI] | Gap per seed [95% CI] | Holm p separates | Holm p within spread | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hellaswag acc_norm | 31.00, 30.52, 30.33 | 0.67 | 0.34 [0.18, 2.16] | +1.61 [+1.01, +2.20] pp<br>+1.52 [+0.95, +2.11] pp<br>+1.45 [+0.86, +2.06] pp | 0.0270 | 1.0000 | **separates** |
| arc_easy acc_norm | 45.41, 45.24, 45.54 | 0.29 | 0.15 [0.08, 0.93] | +2.78 [+1.22, +4.34] pp<br>+2.48 [+1.01, +3.96] pp<br>+3.62 [+2.10, +5.18] pp | 0.0108 | 1.0000 | **separates** |
| piqa acc_norm | 61.37, 60.88, 61.10 | 0.49 | 0.25 [0.13, 1.54] | +2.50 [+0.76, +4.19] pp<br>+1.09 [-0.54, +2.72] pp<br>+1.96 [+0.33, +3.59] pp | 0.9955 | 1.0000 | **inconclusive** |
| lambada_openai acc | 24.76, 24.24, 24.49 | 0.52 | 0.26 [0.14, 1.65] | +2.99 [+2.02, +3.96] pp<br>+3.78 [+2.87, +4.70] pp<br>+5.12 [+4.13, +6.11] pp | 0.0008 | 1.0000 | **separates** |
| bpb bits_per_byte | 0.9761, 0.9778, 0.9802 | 0.0041 | 0.0021 [0.0011, 0.0130] | +0.0818 [+0.0805, +0.0832]<br>+0.0799 [+0.0787, +0.0810]<br>+0.0817 [+0.0805, +0.0830] | 0.0008 | 1.0000 | **separates** |
| winogrande acc | 51.85, 50.67, 50.67 | 1.18 | 0.68 [0.36, 4.30] | +1.82 [-1.10, +4.81] pp<br>-1.50 [-4.50, +1.42] pp<br>+0.00 [-3.24, +3.24] pp | 1.0000 | 1.0000 | **inconclusive** |
| arc_challenge acc_norm | 25.85, 24.74, 23.63 | 2.22 | 1.11 [0.58, 6.97] | +2.73 [+0.77, +4.69] pp<br>+0.60 [-1.28, +2.47] pp<br>+1.88 [+0.09, +3.67] pp | 1.0000 | 1.0000 | **inconclusive** |
| mmlu_continuation acc_norm | 26.76, 26.92, 26.99 | 0.24 | 0.12 [0.06, 0.76] | +0.41 [-0.13, +0.95] pp<br>+0.51 [-0.08, +1.08] pp<br>+0.70 [+0.16, +1.24] pp | 0.9955 | 1.0000 | **inconclusive** |

## H1 and seed noise: replication_e1b_adamw (replication under a cosine 1b-token schedule)

Earlier step 2000 vs later step 3814 within each seed; spread = range of the three later scores. Holm-Bonferroni across the 8 tested measures.

| Measure | Later scores (s0, s1, s2) | Spread (range) | SD [95% CI] | Gap per seed [95% CI] | Holm p separates | Holm p within spread | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hellaswag acc_norm | 28.59, 28.53, 28.77 | 0.24 | 0.12 [0.06, 0.78] | +0.99 [+0.43, +1.54] pp<br>+0.81 [+0.25, +1.36] pp<br>+1.21 [+0.67, +1.77] pp | 0.1494 | 1.0000 | **inconclusive** |
| arc_easy acc_norm | 42.80, 43.64, 40.49 | 3.16 | 1.63 [0.85, 10.27] | +4.29 [+2.90, +5.68] pp<br>+3.58 [+2.23, +4.97] pp<br>+2.27 [+0.84, +3.70] pp | 1.0000 | 1.0000 | **inconclusive** |
| piqa acc_norm | 58.76, 58.98, 58.38 | 0.60 | 0.30 [0.16, 1.90] | +1.36 [-0.16, +2.88] pp<br>+1.14 [-0.33, +2.56] pp<br>+1.09 [-0.33, +2.50] pp | 1.0000 | 1.0000 | **inconclusive** |
| lambada_openai acc | 18.69, 19.74, 19.21 | 1.05 | 0.52 [0.27, 3.29] | +3.22 [+2.45, +4.00] pp<br>+4.06 [+3.24, +4.89] pp<br>+3.09 [+2.33, +3.86] pp | 0.0008 | 1.0000 | **separates** |
| bpb bits_per_byte | 1.0358, 1.0333, 1.0429 | 0.0095 | 0.0050 [0.0026, 0.0311] | +0.0741 [+0.0730, +0.0752]<br>+0.0738 [+0.0728, +0.0748]<br>+0.0756 [+0.0745, +0.0768] | 0.0008 | 1.0000 | **separates** |
| winogrande acc | 53.43, 52.64, 52.41 | 1.03 | 0.54 [0.28, 3.38] | -0.16 [-3.08, +2.76] pp<br>+0.55 [-2.45, +3.63] pp<br>-0.47 [-3.39, +2.45] pp | 1.0000 | 1.0000 | **inconclusive** |
| arc_challenge acc_norm | 23.72, 24.23, 23.21 | 1.02 | 0.51 [0.27, 3.22] | +0.77 [-0.94, +2.47] pp<br>+1.96 [+0.17, +3.84] pp<br>-0.17 [-1.96, +1.54] pp | 1.0000 | 1.0000 | **inconclusive** |
| mmlu_continuation acc_norm | 26.77, 26.88, 26.92 | 0.15 | 0.08 [0.04, 0.49] | +0.72 [+0.21, +1.22] pp<br>+0.96 [+0.46, +1.47] pp<br>+0.65 [+0.13, +1.15] pp | 0.1495 | 1.0000 | **inconclusive** |

## H1 and seed noise: secondary_e6_2b_branches (secondary (d-20, added november 25 before branch results existed): branch from each seed's 1.6b trunk checkpoint, decayed to 2b tokens; spread = range of the three 2b branch finals)

Earlier step 6104 vs later step 7629 within each seed; spread = range of the three later scores. Holm-Bonferroni across the 8 tested measures.

| Measure | Later scores (s0, s1, s2) | Spread (range) | SD [95% CI] | Gap per seed [95% CI] | Holm p separates | Holm p within spread | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hellaswag acc_norm | 30.12, 30.22, 29.55 | 0.68 | 0.37 [0.19, 2.30] | +1.25 [+0.66, +1.85] pp<br>+1.29 [+0.73, +1.86] pp<br>+0.82 [+0.25, +1.39] pp | 1.0000 | 1.0000 | **inconclusive** |
| arc_easy acc_norm | 45.33, 44.23, 44.11 | 1.22 | 0.67 [0.35, 4.22] | +4.55 [+3.07, +6.02] pp<br>+2.40 [+0.93, +3.91] pp<br>+3.32 [+1.89, +4.76] pp | 0.4627 | 1.0000 | **inconclusive** |
| piqa acc_norm | 60.61, 60.07, 60.66 | 0.60 | 0.33 [0.17, 2.08] | +2.12 [+0.49, +3.75] pp<br>+1.90 [+0.33, +3.48] pp<br>+1.31 [-0.22, +2.83] pp | 1.0000 | 1.0000 | **inconclusive** |
| lambada_openai acc | 22.84, 22.88, 24.53 | 1.69 | 0.96 [0.50, 6.06] | +3.84 [+2.93, +4.75] pp<br>+0.02 [-0.87, +0.91] pp<br>+5.61 [+4.74, +6.50] pp | 1.0000 | 1.0000 | **inconclusive** |
| bpb bits_per_byte | 0.9933, 0.9945, 0.9979 | 0.0047 | 0.0024 [0.0013, 0.0152] | +0.0730 [+0.0718, +0.0742]<br>+0.0734 [+0.0723, +0.0746]<br>+0.0719 [+0.0707, +0.0731] | 0.0008 | 1.0000 | **separates** |
| winogrande acc | 50.51, 51.38, 50.43 | 0.95 | 0.53 [0.27, 3.30] | +0.95 [-2.05, +3.95] pp<br>+0.47 [-2.45, +3.55] pp<br>-0.39 [-3.31, +2.53] pp | 1.0000 | 1.0000 | **inconclusive** |
| arc_challenge acc_norm | 23.98, 23.89, 23.12 | 0.85 | 0.47 [0.24, 2.95] | +1.88 [+0.09, +3.67] pp<br>-1.96 [-3.75, -0.09] pp<br>-0.68 [-2.56, +1.19] pp | 1.0000 | 1.0000 | **inconclusive** |
| mmlu_continuation acc_norm | 26.67, 26.88, 26.58 | 0.31 | 0.16 [0.08, 0.99] | +0.26 [-0.28, +0.79] pp<br>+0.98 [+0.44, +1.52] pp<br>+0.33 [-0.19, +0.87] pp | 1.0000 | 1.0000 | **inconclusive** |

## Ladder (adamw, final checkpoints, Holm across all steps)

| Measure | 50M | 100M | 200M | 350M | Monotone (all steps improve, Holm p <= 0.05) |
| --- | --- | --- | --- | --- | --- |
| hellaswag acc_norm | 27.20 | 28.59 | 31.17 | 35.13 | yes |
| arc_easy acc_norm | 37.75 | 42.80 | 45.41 | 48.15 | yes |
| piqa acc_norm | 57.89 | 58.76 | 61.04 | 63.06 | no |
| lambada_openai acc | 16.84 | 18.69 | 24.37 | 27.60 | yes |
| bpb bits_per_byte | 1.1186 | 1.0358 | 0.9671 | 0.9100 | yes |
| winogrande acc | 53.12 | 53.43 | 50.67 | 50.91 | no |
| arc_challenge acc_norm | 22.61 | 23.72 | 25.17 | 25.43 | no |
| mmlu_continuation acc_norm | 25.92 | 26.77 | 27.46 | 27.99 | no |

## Ladder (muon, final checkpoints, Holm across all steps)

| Measure | 50M | 100M | 200M | 350M | Monotone (all steps improve, Holm p <= 0.05) |
| --- | --- | --- | --- | --- | --- |
| hellaswag acc_norm | 27.80 | 29.61 | 32.78 | 37.58 | yes |
| arc_easy acc_norm | 40.49 | 43.73 | 47.22 | 51.05 | yes |
| piqa acc_norm | 58.27 | 59.79 | 63.28 | 66.05 | no |
| lambada_openai acc | 19.39 | 21.95 | 26.00 | 32.27 | yes |
| bpb bits_per_byte | 1.0813 | 1.0045 | 0.9344 | 0.8805 | yes |
| winogrande acc | 51.54 | 51.46 | 49.72 | 51.14 | no |
| arc_challenge acc_norm | 24.57 | 23.38 | 24.74 | 25.68 | no |
| mmlu_continuation acc_norm | 26.38 | 26.81 | 27.70 | 28.79 | no |

## Muon minus AdamW at each size (paired, Holm across all)

| Size | Measure | AdamW | Muon | Muon minus AdamW [95% CI] (positive = Muon better) | Holm p |
| --- | --- | --- | --- | --- | --- |
| 50m | hellaswag acc_norm | 27.20 | 27.80 | +0.61 [+0.04, +1.19] pp | 0.5609 |
| 50m | arc_easy acc_norm | 37.75 | 40.49 | +2.74 [+1.26, +4.25] pp | 0.0132 |
| 50m | piqa acc_norm | 57.89 | 58.27 | +0.38 [-1.14, +1.90] pp | 1.0000 |
| 50m | lambada_openai acc | 16.84 | 19.39 | +2.54 [+1.73, +3.36] pp | 0.0064 |
| 50m | bpb bits_per_byte | 1.1186 | 1.0813 | +0.0373 [+0.0365, +0.0380] | 0.0064 |
| 50m | winogrande acc | 53.12 | 51.54 | -1.58 [-4.74, +1.58] pp | 1.0000 |
| 50m | arc_challenge acc_norm | 22.61 | 24.57 | +1.96 [+0.17, +3.84] pp | 0.5609 |
| 50m | mmlu_continuation acc_norm | 25.92 | 26.38 | +0.46 [-0.06, +0.98] pp | 1.0000 |
| 100m | hellaswag acc_norm | 28.59 | 29.61 | +1.02 [+0.48, +1.56] pp | 0.0132 |
| 100m | arc_easy acc_norm | 42.80 | 43.73 | +0.93 [-0.55, +2.40] pp | 1.0000 |
| 100m | piqa acc_norm | 58.76 | 59.79 | +1.03 [-0.44, +2.50] pp | 1.0000 |
| 100m | lambada_openai acc | 18.69 | 21.95 | +3.26 [+2.37, +4.15] pp | 0.0064 |
| 100m | bpb bits_per_byte | 1.0358 | 1.0045 | +0.0312 [+0.0305, +0.0319] | 0.0064 |
| 100m | winogrande acc | 53.43 | 51.46 | -1.97 [-5.29, +1.26] pp | 1.0000 |
| 100m | arc_challenge acc_norm | 23.72 | 23.38 | -0.34 [-2.22, +1.54] pp | 1.0000 |
| 100m | mmlu_continuation acc_norm | 26.77 | 26.81 | +0.04 [-0.50, +0.58] pp | 1.0000 |
| 200m | hellaswag acc_norm | 31.17 | 32.78 | +1.61 [+1.06, +2.18] pp | 0.0064 |
| 200m | arc_easy acc_norm | 45.41 | 47.22 | +1.81 [+0.46, +3.16] pp | 0.1344 |
| 200m | piqa acc_norm | 61.04 | 63.28 | +2.23 [+0.65, +3.81] pp | 0.1088 |
| 200m | lambada_openai acc | 24.37 | 26.00 | +1.63 [+0.68, +2.60] pp | 0.0190 |
| 200m | bpb bits_per_byte | 0.9671 | 0.9344 | +0.0327 [+0.0320, +0.0334] | 0.0064 |
| 200m | winogrande acc | 50.67 | 49.72 | -0.95 [-4.26, +2.21] pp | 1.0000 |
| 200m | arc_challenge acc_norm | 25.17 | 24.74 | -0.43 [-2.39, +1.54] pp | 1.0000 |
| 200m | mmlu_continuation acc_norm | 27.46 | 27.70 | +0.24 [-0.34, +0.83] pp | 1.0000 |
| 350m | hellaswag acc_norm | 35.13 | 37.58 | +2.45 [+1.86, +3.04] pp | 0.0064 |
| 350m | arc_easy acc_norm | 48.15 | 51.05 | +2.90 [+1.39, +4.38] pp | 0.0092 |
| 350m | piqa acc_norm | 63.06 | 66.05 | +2.99 [+1.41, +4.57] pp | 0.0132 |
| 350m | lambada_openai acc | 27.60 | 32.27 | +4.68 [+3.63, +5.74] pp | 0.0064 |
| 350m | bpb bits_per_byte | 0.9100 | 0.8805 | +0.0295 [+0.0288, +0.0302] | 0.0064 |
| 350m | winogrande acc | 50.91 | 51.14 | +0.24 [-3.08, +3.63] pp | 1.0000 |
| 350m | arc_challenge acc_norm | 25.43 | 25.68 | +0.26 [-1.71, +2.13] pp | 1.0000 |
| 350m | mmlu_continuation acc_norm | 27.99 | 28.79 | +0.79 [+0.26, +1.32] pp | 0.0792 |

## H2: do scoring formats change rankings? (8 ladder finals)

| Format pair | Kendall tau-b [95% CI] | Significant reversals | Verdict |
| --- | --- | --- | --- |
| hellaswag raw vs normalized | 1.000 [0.929, 1.000] | 0 | **not supported** |
| arc_easy raw vs normalized | 1.000 [0.857, 1.000] | 0 | **not supported** |
| piqa raw vs normalized | 0.929 [0.643, 1.000] | 0 | **inconclusive** |
| arc_challenge raw vs normalized | 0.643 [0.036, 0.837] | 0 | **inconclusive** |
| mmlu cloze raw vs normalized | 1.000 [0.714, 1.000] | 0 | **inconclusive** |
| mmlu lettered vs cloze | 0.214 [-0.500, 0.571] | 0 | **inconclusive** |
| arc_easy lettered vs cloze | -0.371 [-0.718, 0.519] | 0 | **inconclusive** |
| arc_challenge lettered vs cloze | 0.000 [-0.519, 0.616] | 0 | **inconclusive** |
| piqa lettered vs cloze | 0.071 [-0.296, 0.473] | 0 | **inconclusive** |
| hellaswag lettered vs cloze | 0.296 [-0.546, 0.643] | 0 | **inconclusive** |

Lettered tasks (d-22): does each model just repeat one letter? Descriptive, no test.

| Lettered task | Model | Acc | Chance | Most picked letter (share) | Always-that-letter acc |
| --- | --- | --- | --- | --- | --- |
| rq41_hc_arc_easy_lettered | 50m adamw | 25.04 | 25.02 | A (99.9%) | 25.08 |
| rq41_hc_arc_easy_lettered | 100m adamw | 25.13 | 25.02 | A (99.5%) | 25.08 |
| rq41_hc_arc_easy_lettered | 200m adamw | 25.13 | 25.02 | A (99.5%) | 25.08 |
| rq41_hc_arc_easy_lettered | 350m adamw | 24.71 | 25.02 | A (91.3%) | 25.08 |
| rq41_hc_arc_easy_lettered | 50m muon | 25.08 | 25.02 | A (99.7%) | 25.08 |
| rq41_hc_arc_easy_lettered | 100m muon | 24.96 | 25.02 | A (99.4%) | 25.08 |
| rq41_hc_arc_easy_lettered | 200m muon | 25.04 | 25.02 | A (99.2%) | 25.08 |
| rq41_hc_arc_easy_lettered | 350m muon | 24.83 | 25.02 | A (79.5%) | 25.08 |
| rq41_hc_arc_challenge_lettered | 50m adamw | 22.87 | 25.02 | A (99.7%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 100m adamw | 22.78 | 25.02 | A (99.1%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 200m adamw | 22.78 | 25.02 | A (99.1%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 350m adamw | 22.87 | 25.02 | A (90.3%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 50m muon | 22.70 | 25.02 | A (99.3%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 100m muon | 22.53 | 25.02 | A (99.1%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 200m muon | 22.95 | 25.02 | A (99.1%) | 22.70 |
| rq41_hc_arc_challenge_lettered | 350m muon | 22.61 | 25.02 | A (79.3%) | 22.70 |
| rq41_hc_piqa_lettered | 50m adamw | 49.51 | 50.00 | A (100.0%) | 49.51 |
| rq41_hc_piqa_lettered | 100m adamw | 49.46 | 50.00 | A (99.0%) | 49.51 |
| rq41_hc_piqa_lettered | 200m adamw | 50.44 | 50.00 | A (94.4%) | 49.51 |
| rq41_hc_piqa_lettered | 350m adamw | 50.00 | 50.00 | A (58.1%) | 49.51 |
| rq41_hc_piqa_lettered | 50m muon | 49.78 | 50.00 | A (98.6%) | 49.51 |
| rq41_hc_piqa_lettered | 100m muon | 49.67 | 50.00 | A (99.4%) | 49.51 |
| rq41_hc_piqa_lettered | 200m muon | 49.62 | 50.00 | A (97.3%) | 49.51 |
| rq41_hc_piqa_lettered | 350m muon | 49.56 | 50.00 | A (99.9%) | 49.51 |
| rq41_hc_hellaswag_lettered | 50m adamw | 25.01 | 25.00 | A (99.9%) | 25.04 |
| rq41_hc_hellaswag_lettered | 100m adamw | 25.00 | 25.00 | A (98.5%) | 25.04 |
| rq41_hc_hellaswag_lettered | 200m adamw | 24.99 | 25.00 | A (98.9%) | 25.04 |
| rq41_hc_hellaswag_lettered | 350m adamw | 25.03 | 25.00 | A (96.7%) | 25.04 |
| rq41_hc_hellaswag_lettered | 50m muon | 24.95 | 25.00 | A (98.3%) | 25.04 |
| rq41_hc_hellaswag_lettered | 100m muon | 25.01 | 25.00 | A (98.7%) | 25.04 |
| rq41_hc_hellaswag_lettered | 200m muon | 24.99 | 25.00 | A (98.5%) | 25.04 |
| rq41_hc_hellaswag_lettered | 350m muon | 25.02 | 25.00 | A (95.9%) | 25.04 |

## H3: lettered MMLU vs 25% chance (TOST, margin 2 points, 90% interval)

Gold letter shares: A 22.9%, B 24.6%, C 25.5%, D 26.9%. an always-same-letter model scores exactly that letter's gold share.

| Checkpoint | Acc | 90% CI | Equivalent to chance | 95% CI excludes 25% | Most common predicted letter |
| --- | --- | --- | --- | --- | --- |
| team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0@1000 | 22.95 | [22.36, 23.52] | no | yes | A (99.8%) |
| team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0@1907 | 22.95 | [22.36, 23.53] | no | yes | A (99.8%) |
| team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0@1000 | 22.99 | [22.40, 23.57] | no | yes | A (99.4%) |
| team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0@1907 | 23.01 | [22.43, 23.59] | no | yes | A (99.1%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@2000 | 22.95 | [22.35, 23.54] | no | yes | A (99.9%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@3000 | 22.92 | [22.33, 23.52] | no | yes | A (98.1%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@3814 | 22.97 | [22.40, 23.57] | no | yes | A (99.2%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@2000 | 22.97 | [22.40, 23.57] | no | yes | A (99.5%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@3000 | 22.97 | [22.40, 23.54] | no | yes | A (99.8%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@3814 | 22.99 | [22.41, 23.57] | no | yes | A (99.6%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@2000 | 23.00 | [22.42, 23.58] | no | yes | A (99.9%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@3000 | 23.00 | [22.41, 23.59] | no | yes | A (99.6%) |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@3814 | 23.00 | [22.41, 23.57] | no | yes | A (99.7%) |
| team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0@2000 | 22.99 | [22.41, 23.57] | no | yes | A (99.2%) |
| team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0@3814 | 22.91 | [22.33, 23.49] | no | yes | A (99.1%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s0@7629 | 23.01 | [22.43, 23.59] | no | yes | A (98.9%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s1@7629 | 22.92 | [22.35, 23.51] | no | yes | A (98.8%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s2@7629 | 23.05 | [22.46, 23.64] | no | yes | A (98.6%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@1526 | 22.97 | [22.40, 23.57] | no | yes | A (99.9%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@3052 | 22.99 | [22.40, 23.57] | no | yes | A (99.4%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@4578 | 22.96 | [22.37, 23.54] | no | yes | A (98.7%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@6104 | 23.02 | [22.43, 23.59] | no | yes | A (99.4%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@7630 | 22.95 | [22.38, 23.53] | no | yes | A (97.7%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@9156 | 22.96 | [22.38, 23.54] | no | yes | A (99.8%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@10682 | 23.02 | [22.44, 23.61] | no | yes | A (98.4%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@11444 | 22.97 | [22.40, 23.54] | no | yes | A (99.2%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@1526 | 22.97 | [22.37, 23.54] | no | yes | A (99.8%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@3052 | 22.90 | [22.33, 23.48] | no | yes | A (99.3%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@4578 | 22.98 | [22.40, 23.56] | no | yes | A (99.6%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@6104 | 22.96 | [22.38, 23.54] | no | yes | A (99.4%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@7630 | 22.95 | [22.37, 23.52] | no | yes | A (99.3%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@9156 | 23.11 | [22.53, 23.69] | no | yes | A (97.6%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@10682 | 22.94 | [22.35, 23.52] | no | yes | A (99.7%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@11444 | 22.94 | [22.35, 23.53] | no | yes | A (99.7%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@1526 | 22.90 | [22.33, 23.48] | no | yes | A (99.5%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@3052 | 22.97 | [22.39, 23.55] | no | yes | A (98.0%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@4578 | 23.00 | [22.40, 23.59] | no | yes | A (99.2%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@6104 | 22.97 | [22.40, 23.54] | no | yes | A (99.6%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@7630 | 22.95 | [22.38, 23.53] | no | yes | A (99.5%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@9156 | 22.96 | [22.39, 23.54] | no | yes | A (99.4%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@10682 | 23.01 | [22.41, 23.59] | no | yes | A (99.0%) |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@11444 | 23.11 | [22.53, 23.69] | no | yes | A (98.7%) |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3000 | 23.00 | [22.42, 23.58] | no | yes | A (98.8%) |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3500 | 22.95 | [22.36, 23.53] | no | yes | A (99.3%) |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3814 | 22.99 | [22.43, 23.57] | no | yes | A (98.6%) |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3000 | 22.96 | [22.38, 23.55] | no | yes | A (99.8%) |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3500 | 22.89 | [22.30, 23.47] | no | yes | A (99.4%) |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3814 | 22.90 | [22.33, 23.47] | no | yes | A (99.2%) |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6250 | 23.13 | [22.55, 23.73] | no | yes | A (90.4%) |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6500 | 22.97 | [22.40, 23.55] | no | yes | A (92.4%) |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6675 | 23.12 | [22.54, 23.70] | no | yes | A (92.5%) |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6250 | 22.87 | [22.29, 23.45] | no | yes | A (97.6%) |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6500 | 23.12 | [22.55, 23.70] | no | yes | A (75.4%) |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6675 | 23.02 | [22.43, 23.59] | no | yes | A (84.5%) |

Every sub-1B checkpoint equivalent to chance: **no**

## Correct answer's log-probability (playbook phase 3, step 4; descriptive)

Change from the earlier to the later checkpoint within each seed, on identical questions. Share: the correct answer's probability among the options (softmax over their log-likelihoods), the fairer measure of preferring the right answer. Log-prob: mean log-likelihood of the correct answer (nats, summed over its tokens), which also rises when text in general becomes more likely and is larger for long answers. 95% bootstrap intervals against zero, not against seed spread; not part of the H1 family.

**primary_e6_adamw**

| Task | Accuracy change per seed (points) | Share change per seed [95% CI] (points) | Share rises in every seed | Log-prob change per seed [95% CI] |
| --- | --- | --- | --- | --- |
| hellaswag | +1.61, +1.52, +1.45 | +1.00 [+0.64, +1.36]<br>+0.92 [+0.57, +1.27]<br>+0.84 [+0.49, +1.21] | yes | +7.363 [+7.239, +7.483]<br>+6.615 [+6.501, +6.730]<br>+7.440 [+7.315, +7.569] |
| arc_easy | +2.78, +2.48, +3.62 | +4.24 [+3.35, +5.12]<br>+3.57 [+2.70, +4.46]<br>+4.23 [+3.36, +5.10] | yes | +0.069 [-0.023, +0.165]<br>+0.376 [+0.283, +0.471]<br>+1.381 [+1.288, +1.476] |
| piqa | +2.50, +1.09, +1.96 | +1.28 [+0.30, +2.28]<br>+1.39 [+0.48, +2.32]<br>+1.45 [+0.49, +2.42] | yes | +7.199 [+6.746, +7.673]<br>+5.992 [+5.564, +6.434]<br>+6.146 [+5.728, +6.591] |
| lambada_openai | +2.99, +3.78, +5.12 | n/a<br>n/a<br>n/a | n/a | +0.536 [+0.494, +0.575]<br>+0.587 [+0.546, +0.629]<br>+0.890 [+0.845, +0.935] |
| winogrande | +1.82, -1.50, +0.00 | +0.53 [-0.42, +1.45]<br>+0.05 [-0.87, +0.98]<br>+0.16 [-0.82, +1.12] | no | +1.137 [+1.021, +1.254]<br>+0.822 [+0.713, +0.934]<br>+0.998 [+0.882, +1.113] |
| arc_challenge | +2.73, +0.60, +1.88 | +2.11 [+0.99, +3.23]<br>+1.54 [+0.48, +2.62]<br>+1.00 [-0.07, +2.03] | no | +0.492 [+0.338, +0.644]<br>+0.637 [+0.484, +0.791]<br>+1.507 [+1.350, +1.668] |
| mmlu_continuation | +0.41, +0.51, +0.70 | +0.45 [+0.15, +0.74]<br>+0.49 [+0.19, +0.78]<br>+0.63 [+0.33, +0.94] | yes | +1.961 [+1.900, +2.024]<br>+1.684 [+1.625, +1.742]<br>+2.583 [+2.524, +2.642] |
| mmlu | +0.02, -0.01, +0.16 | -0.13 [-0.27, -0.00]<br>-0.07 [-0.14, +0.01]<br>+0.14 [+0.05, +0.24] | no | +0.675 [+0.666, +0.684]<br>+0.310 [+0.302, +0.318]<br>+0.688 [+0.679, +0.696] |

**replication_e1b_adamw**

| Task | Accuracy change per seed (points) | Share change per seed [95% CI] (points) | Share rises in every seed | Log-prob change per seed [95% CI] |
| --- | --- | --- | --- | --- |
| hellaswag | +0.99, +0.81, +1.21 | +0.67 [+0.35, +1.01]<br>+0.65 [+0.32, +0.98]<br>+0.58 [+0.24, +0.90] | yes | +6.071 [+5.969, +6.176]<br>+7.001 [+6.891, +7.111]<br>+6.723 [+6.614, +6.832] |
| arc_easy | +4.29, +3.58, +2.27 | +3.30 [+2.52, +4.07]<br>+3.82 [+3.03, +4.59]<br>+2.87 [+2.07, +3.68] | yes | +1.955 [+1.883, +2.030]<br>+1.506 [+1.422, +1.591]<br>+1.530 [+1.450, +1.612] |
| piqa | +1.36, +1.14, +1.09 | +1.02 [+0.15, +1.93]<br>+1.59 [+0.74, +2.44]<br>+1.26 [+0.40, +2.10] | yes | +5.424 [+5.046, +5.816]<br>+6.248 [+5.886, +6.613]<br>+5.879 [+5.435, +6.324] |
| lambada_openai | +3.22, +4.06, +3.09 | n/a<br>n/a<br>n/a | n/a | +0.817 [+0.778, +0.856]<br>+0.877 [+0.838, +0.917]<br>+0.731 [+0.691, +0.770] |
| winogrande | -0.16, +0.55, -0.47 | +0.84 [-0.02, +1.68]<br>+0.19 [-0.65, +1.02]<br>-0.02 [-0.87, +0.81] | no | +1.112 [+1.013, +1.213]<br>+1.131 [+1.021, +1.241]<br>+1.091 [+0.988, +1.190] |
| arc_challenge | +0.77, +1.96, -0.17 | +0.66 [-0.30, +1.62]<br>+1.34 [+0.45, +2.24]<br>+0.71 [-0.28, +1.69] | no | +2.010 [+1.883, +2.133]<br>+1.652 [+1.524, +1.786]<br>+1.758 [+1.622, +1.895] |
| mmlu_continuation | +0.72, +0.96, +0.65 | +0.39 [+0.13, +0.65]<br>+0.44 [+0.19, +0.71]<br>+0.50 [+0.23, +0.76] | yes | +3.081 [+3.028, +3.135]<br>+2.631 [+2.579, +2.685]<br>+2.985 [+2.934, +3.038] |
| mmlu | +0.03, +0.01, +0.00 | +0.11 [+0.02, +0.20]<br>-0.25 [-0.36, -0.14]<br>+0.07 [+0.00, +0.14] | no | +0.338 [+0.332, +0.345]<br>+0.261 [+0.253, +0.269]<br>+0.246 [+0.238, +0.254] |

**secondary_e6_2b_branches**

| Task | Accuracy change per seed (points) | Share change per seed [95% CI] (points) | Share rises in every seed | Log-prob change per seed [95% CI] |
| --- | --- | --- | --- | --- |
| hellaswag | +1.25, +1.29, +0.82 | +0.26 [-0.07, +0.60]<br>+0.55 [+0.20, +0.89]<br>+0.62 [+0.28, +0.96] | no | +6.068 [+5.959, +6.175]<br>+6.054 [+5.945, +6.162]<br>+6.390 [+6.282, +6.497] |
| arc_easy | +4.55, +2.40, +3.32 | +4.12 [+3.28, +4.96]<br>+2.88 [+2.06, +3.68]<br>+2.86 [+2.02, +3.68] | yes | +1.022 [+0.933, +1.111]<br>+1.539 [+1.459, +1.622]<br>+1.163 [+1.081, +1.247] |
| piqa | +2.12, +1.90, +1.31 | +1.66 [+0.78, +2.56]<br>+1.57 [+0.65, +2.51]<br>+2.36 [+1.42, +3.31] | yes | +5.759 [+5.301, +6.230]<br>+5.871 [+5.482, +6.278]<br>+6.714 [+6.335, +7.113] |
| lambada_openai | +3.84, +0.02, +5.61 | n/a<br>n/a<br>n/a | n/a | +0.768 [+0.727, +0.808]<br>+0.435 [+0.397, +0.474]<br>+0.702 [+0.662, +0.742] |
| winogrande | +0.95, +0.47, -0.39 | -0.01 [-0.90, +0.89]<br>-0.02 [-0.90, +0.88]<br>+0.52 [-0.31, +1.33] | no | +0.748 [+0.646, +0.849]<br>+0.841 [+0.741, +0.941]<br>+1.074 [+0.971, +1.180] |
| arc_challenge | +1.88, -1.96, -0.68 | +0.44 [-0.60, +1.45]<br>+0.36 [-0.61, +1.35]<br>+0.30 [-0.68, +1.28] | no | +1.288 [+1.141, +1.437]<br>+1.844 [+1.702, +1.989]<br>+1.383 [+1.252, +1.517] |
| mmlu_continuation | +0.26, +0.98, +0.33 | +0.38 [+0.10, +0.65]<br>+0.35 [+0.08, +0.63]<br>+0.35 [+0.08, +0.63] | yes | +2.324 [+2.268, +2.380]<br>+2.623 [+2.568, +2.678]<br>+2.741 [+2.687, +2.796] |
| mmlu | -0.01, -0.04, +0.09 | +0.04 [-0.07, +0.15]<br>+0.11 [+0.01, +0.20]<br>+0.36 [+0.24, +0.48] | no | +0.144 [+0.135, +0.153]<br>+0.222 [+0.213, +0.231]<br>+0.848 [+0.839, +0.856] |

## Signal to noise (Heineman et al. 2025)

Signal: relative dispersion of the ladder finals. Noise: mean relative SD over each run's last 3 evaluated checkpoints.

| Measure | Signal | Noise (runs) | SNR |
| --- | --- | --- | --- |
| hellaswag acc_norm | 0.3325 | 0.0158 (10) | 21.1 |
| arc_easy acc_norm | 0.2984 | 0.0265 (10) | 11.3 |
| piqa acc_norm | 0.1337 | 0.0106 (10) | 12.6 |
| lambada_openai acc | 0.6596 | 0.0737 (10) | 9.0 |
| bpb bits_per_byte | 0.2402 | 0.0247 (10) | 9.7 |
| winogrande acc | 0.0720 | 0.0126 (10) | 5.7 |
| arc_challenge acc_norm | 0.1258 | 0.0259 (10) | 4.9 |
| mmlu_continuation acc_norm | 0.1054 | 0.0096 (10) | 11.0 |
