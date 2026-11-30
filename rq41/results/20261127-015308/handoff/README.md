# RQ4.1 scores: hand-off

From the RQ4.1 final analysis `20261127-015308` (Team 4, RQ4.1, Han Chen). Models trained by Team 3.

- `rq41_scores_all.csv`: 788 rows, every scored checkpoint, task and metric.
- `rq41_scores_350m.csv`: 92 rows, the 350M (E8) runs only, AdamW and Muon.

Columns: `run` and `step` name the Team 3 checkpoint; `tokens` = training tokens at that step;
`n_params` = parameters; `task`, `metric`; `n` = questions (400 windows for bits per byte);
`estimate` = the score, as a fraction from 0 to 1 (bits per byte: bits, lower is better);
`ci95_low`, `ci95_high` = 95% percentile bootstrap interval over questions, 10,000 replicates.

Every task is zero-shot on its complete evaluation split with lm-eval 0.4.13 and pinned dataset
commits. Primary metrics: `acc_norm` (length-normalized) for HellaSwag, ARC-Easy, ARC-Challenge,
PIQA and MMLU cloze (`mmlu_continuation`); `acc` for Winogrande and LAMBADA. Lettered MMLU (`mmlu`)
and the lettered `rq41_hc_*` tasks sit at an always-answer-A baseline below 1B and do not rank models.
Protocol and rules: `rq41/PROTOCOL.md` and `rq41/DECISION_LOG.md` on the `rq41-hc` branch of
hanchen2026/gw1b-f2026.
