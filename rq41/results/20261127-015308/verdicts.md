# RQ4.1 verdicts (D8)

From `20261127-015308`. Outcome = the result against the hypothesis as the playbook states it.
Logged runs: per-question records under `rq41_outputs/<batch>/`; the batches behind each row are in verdicts.csv.

| Hypothesis | Set | Item | Statistic | Interval | Rule verdict | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | primary_e6_adamw | HellaSwag acc_norm | Holm p (separates) = 0.0270; gaps +1.61 pts, +1.52 pts, +1.45 pts | weakest seed 95% CI [+0.86 pts, +2.06 pts]; spread 0.67 pts | separates | **pass** |
| H1 | primary_e6_adamw | ARC-Easy acc_norm | Holm p (separates) = 0.0108; gaps +2.78 pts, +2.48 pts, +3.62 pts | weakest seed 95% CI [+1.01 pts, +3.96 pts]; spread 0.29 pts | separates | **pass** |
| H1 | primary_e6_adamw | PIQA acc_norm | Holm p (separates) = 0.9955; gaps +2.50 pts, +1.09 pts, +1.96 pts | weakest seed 95% CI [-0.54 pts, +2.72 pts]; spread 0.49 pts | inconclusive | **inconclusive** |
| H1 | primary_e6_adamw | LAMBADA acc | Holm p (separates) = 0.0008; gaps +2.99 pts, +3.78 pts, +5.12 pts | weakest seed 95% CI [+2.02 pts, +3.96 pts]; spread 0.52 pts | separates | **pass** |
| H1 | primary_e6_adamw | Bits per byte bits_per_byte | Holm p (separates) = 0.0008; gaps 0.0818, 0.0799, 0.0817 | weakest seed 95% CI [0.0787, 0.0810]; spread 0.0041 | separates | **pass** |
| H1 | primary_e6_adamw | Winogrande acc | Holm p (separates) = 1.0000; gaps +1.82 pts, -1.50 pts, +0.00 pts | weakest seed 95% CI [-4.50 pts, +1.42 pts]; spread 1.18 pts | inconclusive | **inconclusive** |
| H1 | primary_e6_adamw | ARC-Challenge acc_norm | Holm p (separates) = 1.0000; gaps +2.73 pts, +0.60 pts, +1.88 pts | weakest seed 95% CI [-1.28 pts, +2.47 pts]; spread 2.22 pts | inconclusive | **inconclusive** |
| H1 | primary_e6_adamw | MMLU cloze acc_norm | Holm p (separates) = 0.9955; gaps +0.41 pts, +0.51 pts, +0.70 pts | weakest seed 95% CI [-0.13 pts, +0.95 pts]; spread 0.24 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | HellaSwag acc_norm | Holm p (separates) = 0.1494; gaps +0.99 pts, +0.81 pts, +1.21 pts | weakest seed 95% CI [+0.25 pts, +1.36 pts]; spread 0.24 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | ARC-Easy acc_norm | Holm p (separates) = 1.0000; gaps +4.29 pts, +3.58 pts, +2.27 pts | weakest seed 95% CI [+0.84 pts, +3.70 pts]; spread 3.16 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | PIQA acc_norm | Holm p (separates) = 1.0000; gaps +1.36 pts, +1.14 pts, +1.09 pts | weakest seed 95% CI [-0.33 pts, +2.50 pts]; spread 0.60 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | LAMBADA acc | Holm p (separates) = 0.0008; gaps +3.22 pts, +4.06 pts, +3.09 pts | weakest seed 95% CI [+2.33 pts, +3.86 pts]; spread 1.05 pts | separates | **pass** |
| H1 | replication_e1b_adamw | Bits per byte bits_per_byte | Holm p (separates) = 0.0008; gaps 0.0741, 0.0738, 0.0756 | weakest seed 95% CI [0.0728, 0.0748]; spread 0.0095 | separates | **pass** |
| H1 | replication_e1b_adamw | Winogrande acc | Holm p (separates) = 1.0000; gaps -0.16 pts, +0.55 pts, -0.47 pts | weakest seed 95% CI [-3.39 pts, +2.45 pts]; spread 1.03 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | ARC-Challenge acc_norm | Holm p (separates) = 1.0000; gaps +0.77 pts, +1.96 pts, -0.17 pts | weakest seed 95% CI [-1.96 pts, +1.54 pts]; spread 1.02 pts | inconclusive | **inconclusive** |
| H1 | replication_e1b_adamw | MMLU cloze acc_norm | Holm p (separates) = 0.1495; gaps +0.72 pts, +0.96 pts, +0.65 pts | weakest seed 95% CI [+0.13 pts, +1.15 pts]; spread 0.15 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | HellaSwag acc_norm | Holm p (separates) = 1.0000; gaps +1.25 pts, +1.29 pts, +0.82 pts | weakest seed 95% CI [+0.25 pts, +1.39 pts]; spread 0.68 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | ARC-Easy acc_norm | Holm p (separates) = 0.4627; gaps +4.55 pts, +2.40 pts, +3.32 pts | weakest seed 95% CI [+0.93 pts, +3.91 pts]; spread 1.22 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | PIQA acc_norm | Holm p (separates) = 1.0000; gaps +2.12 pts, +1.90 pts, +1.31 pts | weakest seed 95% CI [-0.22 pts, +2.83 pts]; spread 0.60 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | LAMBADA acc | Holm p (separates) = 1.0000; gaps +3.84 pts, +0.02 pts, +5.61 pts | weakest seed 95% CI [-0.87 pts, +0.91 pts]; spread 1.69 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | Bits per byte bits_per_byte | Holm p (separates) = 0.0008; gaps 0.0730, 0.0734, 0.0719 | weakest seed 95% CI [0.0707, 0.0731]; spread 0.0047 | separates | **pass** |
| H1 | secondary_e6_2b_branches | Winogrande acc | Holm p (separates) = 1.0000; gaps +0.95 pts, +0.47 pts, -0.39 pts | weakest seed 95% CI [-3.31 pts, +2.53 pts]; spread 0.95 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | ARC-Challenge acc_norm | Holm p (separates) = 1.0000; gaps +1.88 pts, -1.96 pts, -0.68 pts | weakest seed 95% CI [-3.75 pts, -0.09 pts]; spread 0.85 pts | inconclusive | **inconclusive** |
| H1 | secondary_e6_2b_branches | MMLU cloze acc_norm | Holm p (separates) = 1.0000; gaps +0.26 pts, +0.98 pts, +0.33 pts | weakest seed 95% CI [-0.28 pts, +0.79 pts]; spread 0.31 pts | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | hellaswag raw vs normalized | tau-b = 1.000; significant reversals 0 | 95% CI [0.929, 1.000] | not supported | **fail** |
| H2 | 8 ladder finals | arc_easy raw vs normalized | tau-b = 1.000; significant reversals 0 | 95% CI [0.857, 1.000] | not supported | **fail** |
| H2 | 8 ladder finals | piqa raw vs normalized | tau-b = 0.929; significant reversals 0 | 95% CI [0.643, 1.000] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | arc_challenge raw vs normalized | tau-b = 0.643; significant reversals 0 | 95% CI [0.036, 0.837] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | mmlu cloze raw vs normalized | tau-b = 1.000; significant reversals 0 | 95% CI [0.714, 1.000] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | mmlu lettered vs cloze | tau-b = 0.214; significant reversals 0 | 95% CI [-0.500, 0.571] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | arc_easy lettered vs cloze | tau-b = -0.371; significant reversals 0 | 95% CI [-0.718, 0.519] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | arc_challenge lettered vs cloze | tau-b = 0.000; significant reversals 0 | 95% CI [-0.519, 0.616] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | piqa lettered vs cloze | tau-b = 0.071; significant reversals 0 | 95% CI [-0.296, 0.473] | inconclusive | **inconclusive** |
| H2 | 8 ladder finals | hellaswag lettered vs cloze | tau-b = 0.296; significant reversals 0 | 95% CI [-0.546, 0.643] | inconclusive | **inconclusive** |
| H3 | 54 sub-1B checkpoints | MMLU lettered acc | acc 22.87% to 23.13%; 0 of 54 equivalent; 54 of 54 significantly below 25% | 90% CI lower ends 22.29% to 22.55%, upper ends 23.45% to 23.73% | every checkpoint equivalent: no | **fail** |
