# Which Benchmarks Can You Trust Below One Billion Parameters?

Han Chen · November 27, 2026

*GW1B, Fall 2026 · Team 4, RQ4.1 · Models trained by Team 3*

## Abstract

Small-model training decisions are often made by comparing checkpoints on standard benchmarks, which assumes the benchmarks move beyond training noise at small scale. We test that assumption on 54 checkpoints of 50M, 100M, 200M and 350M parameter language models trained by Team 3. Each checkpoint is scored zero-shot on seven benchmarks and bits per byte, keeping every answer's log-likelihood. Three hypotheses and their tests were fixed in a dated decision log before any full result was opened.

H1 is partly supported. Bits per byte separates a 2B-token and a 3B-token checkpoint of the same 100M model beyond three-seed noise in all three seed sets, LAMBADA in two, HellaSwag and ARC-Easy in one, and PIQA, Winogrande, ARC-Challenge and MMLU in none. H2 is not supported: no change of scoring format significantly reverses any pair of models, and lettered scoring carries no ranking at all. H3 fails as stated: lettered MMLU accuracy is 22.9% to 23.1% at all 54 checkpoints, significantly below 25%, because the models answer "A" on 75% to 100% of questions and "A" is correct on 22.9%.

The correct answer's share of probability nevertheless rises in all nine seed comparisons for MMLU cloze and PIQA, whose accuracy never separates checkpoints. For decisions below 1B parameters we recommend bits per byte, LAMBADA, HellaSwag and ARC-Easy, the last two in cloze form. The evaluation used 60.7 V100 GPU-hours. All results, rules and code are in the `rq41-hc` branch of `hanchen2026/gw1b-f2026`.

## 1 Introduction

A benchmark can guide a training decision only if the difference it reports between two checkpoints is larger than the difference that training noise alone produces. Small-scale experiments (choosing a data mix, an optimizer or a schedule) rest on that property, yet many standard benchmarks sit near chance below 1B parameters. When they do, a reported gain may be a seed effect, a formatting effect or no effect at all.

This paper asks which standard benchmarks can be trusted for models below 1B parameters. It tests three hypotheses set by the course playbook:

1. **H1.** HellaSwag, ARC-Easy, PIQA, LAMBADA and bits per byte separate a 2B-token and a 3B-token checkpoint of the same 100M model beyond seed noise; Winogrande, ARC-Challenge and MMLU do not.
2. **H2.** The scoring format (cloze or lettered; raw or length-normalized) changes which model ranks best.
3. **H3.** Lettered MMLU accuracy is within 2 points of the 25% chance level at every sub-1B checkpoint.

The contributions are:

1. A frozen, fully pinned evaluation suite and per-question records for 54 checkpoints, with every test rule fixed in a dated decision log before full results were opened.
2. Paired tests of seed noise in three independent seed sets, with correction for multiple comparisons.
3. Evidence that lettered multiple-choice scoring is uninformative below 1B parameters because of a letter bias, and that the correct answer's probability share detects learning that accuracy misses.
4. A four-measure suite for sub-1B decisions, with its measured compute cost.

## 2 Related work

**Signal and noise.** Heineman et al. (2025) define a benchmark's signal as its ability to separate better from worse models, and its noise as its variability between training steps. They find that benchmarks with a better signal-to-noise ratio make more reliable small-scale decisions, and that continuous metrics such as perplexity can improve both. We report their ratio beside our seed-noise test. Madaan et al. (2024) measure seed variance across initialisations and monotonicity during training on 13 benchmarks, using 7B models that differ only in seed. They find that framing choice tasks such as MMLU as completion tasks can reduce variance for smaller models. Our H1 applies a formal paired test of seed noise at 100M parameters.

**Scoring formats.** OLMES (Gu et al., 2025) notes that smaller base models need the cloze formulation of multiple-choice questions, while larger models can use the original lettered formulation. Zheng et al. (2024) show that language models prefer specific option letters, and trace this selection bias mainly to a prior over the letter tokens. H2 and H3 measure how far this goes below 1B parameters: here the letter prior fully determines lettered accuracy.

**Metrics.** Schaeffer et al. (2023) argue that apparent emergent abilities can come from discontinuous metrics such as accuracy, and that continuous metrics show smooth change. Our probability-share result is a sub-1B case of the same effect: the correct answer gains probability while accuracy does not move.

**Tooling.** All scoring uses the Language Model Evaluation Harness (lm-eval; Biderman et al., 2024), version 0.4.13.

## 3 Models and benchmarks

### 3.1 Models

We score 54 checkpoints from 16 language models, all trained by Team 3 with AdamW (Loshchilov and Hutter, 2019) or Muon (Jordan et al., 2024), a 32k-token vocabulary, peak learning rate 4.8e-3 and weight decay 0.1. The one exception is the 50M Muon run, which used weight decay 0.3. Table 1 lists the runs and how each enters the analysis.

*Table 1. Scored checkpoints. Token counts are training tokens at the checkpoint.*

| Set | Runs | Checkpoints scored | Used for |
| --- | --- | --- | --- |
| E6 trunks | 100M AdamW, seeds 0 to 2, 3.0B tokens, warmup-stable-decay schedule with decay from 2.4B to 3.0B | 8 per seed, 0.4B to 3.0B (24) | H1 primary set: 2.0B to 3.0B |
| E6 2B branches | 100M AdamW, seeds 0 to 2, branched from each trunk at 1.6B and decayed to 2.0B | branch final per seed (3) | H1 secondary set: 1.6B trunk to 2.0B branch |
| E1b | 100M, AdamW seeds 0 to 2 and Muon seed 0, 1.0B tokens, cosine | 0.52B, 0.79B, 1.0B per AdamW seed (9); 0.52B, 1.0B for Muon (2) | H1 replication set: 0.52B to 1.0B; ladder |
| E1 | 50M, AdamW and Muon, 0.5B tokens, cosine | 0.26B, 0.5B (4) | ladder |
| E5 | 200M, AdamW and Muon, 2.0B tokens, cosine | 1.57B, 1.84B, 2.0B (6) | ladder |
| E8 | 350M, AdamW and Muon, 3.5B tokens, cosine | 3.28B, 3.41B, 3.5B (6) | ladder |

The three E6 trunks share every configuration value except the seed. The **ladder** is the final checkpoint of E1, E1b seed 0, E5 and E8 under each optimizer: eight models of 50.2M, 100.1M, 200.6M and 353.6M parameters, each trained on 10 tokens per parameter. Lettered MMLU (H3) is scored at all 54 checkpoints; the other lettered tasks (H2) at the 8 ladder finals.

### 3.2 Benchmarks and scoring formats

Every checkpoint is scored zero-shot on complete evaluation splits with lm-eval 0.4.13 and dataset versions pinned to fixed commits (Table 2). Each question's record keeps the log-likelihood of every answer option.

*Table 2. The frozen suite.*

| Benchmark | Split | Items | Formats | Primary metric |
| --- | --- | --- | --- | --- |
| HellaSwag (Zellers et al., 2019) | validation | 10,042 | cloze, lettered | acc\_norm |
| ARC-Easy (Clark et al., 2018) | test | 2,376 | cloze, lettered | acc\_norm |
| PIQA (Bisk et al., 2020) | validation | 1,838 | cloze, lettered | acc\_norm |
| ARC-Challenge (Clark et al., 2018) | test | 1,172 | cloze, lettered | acc\_norm |
| Winogrande, xl (Sakaguchi et al., 2020) | validation | 1,267 | partial scoring | acc |
| LAMBADA, OpenAI version (Paperno et al., 2016) | test | 5,153 | last word, greedy exact match | acc |
| MMLU (Hendrycks et al., 2021) | test | 14,042 | cloze, lettered | acc\_norm (cloze), acc (lettered) |
| Bits per byte | first 400 windows of 2,048 tokens, FineWeb-Edu (Penedo et al., 2024) 10B validation split | 400 | held-out text | bits per byte, lower is better |

In the **cloze** format the text of each answer is scored as a continuation of the question. Its primary metric, acc\_norm, divides each answer's summed log-likelihood by the answer's length in characters, not tokens; raw acc is also kept. In the **lettered** format the prompt lists the options as "A. text", "B. text", and so on, ends with "Answer:", and each letter is scored as a continuation. Lettered MMLU is lm-eval's own `mmlu` task. The lettered ARC-Easy, ARC-Challenge, PIQA and HellaSwag tasks follow the same layout; their task files were written for this study and frozen by sha256 before any lettered result existed. Every job checks that each lettered task holds exactly the same documents as its cloze twin.

## 4 Statistical methods

### 4.1 Pre-registration

Every test rule below was written into a dated decision log on November 20, 2026, before any full-split result was opened; only small pilots (500 and 50 questions) had been seen. Later entries are dated and were each written before the results they govern exist, except one entry that reports the reproduction result. No rule was changed after its results were seen. Decision-log entries are cited as D-xx.

### 4.2 Intervals

All intervals are percentile bootstraps over questions with 10,000 replicates (D-09): MMLU is resampled within subject and bits per byte by window. Comparisons between two checkpoints are paired, resampling the same questions for both. We use 10,000 replicates rather than the playbook's 1,000 because the smallest Holm threshold, 0.05/8, leaves only about 6 replicates in the tail at 1,000.

### 4.3 H1: separation beyond seed noise

For measure *b* and seed *s*, the gap *g* is the later checkpoint's score minus the earlier one's on identical questions, signed so that positive means better. The seed spread tau is the range (maximum minus minimum) of the later checkpoint's score across the three seeds. A one-sided paired bootstrap gives each seed's p-value against the spread, and a measure's p-value is the largest over seeds, so all three seeds must clear it:

```math
p_{b,s} = \Pr^{*}\left(g^{*}_{b,s} \le \tau_b\right), \qquad p_b = \max_{s} p_{b,s}
```

Holm-Bonferroni correction (Holm, 1979) runs across the eight measures at 0.05 (D-05). A measure **separates** when its adjusted p is at most 0.05. It **does not separate** when, in every seed, its adjusted interval for the gap lies inside the spread band from minus tau to plus tau. Otherwise it is **inconclusive**. The rule is applied separately to each of the three seed sets in Table 1.

### 4.4 H2: ranking under two formats

For each benchmark and pair of formats, we rank the 8 ladder finals under each format and compute Kendall's tau-b (Kendall, 1945) with a paired bootstrap interval (D-10). H2 is **supported** if some pair of models reverses order between formats with both paired 95% intervals excluding zero. It is **not supported** if no such reversal exists and the lower end of the tau interval is at least 0.8. Otherwise it is **inconclusive**. Ten format pairs are tested: raw against length-normalized accuracy for HellaSwag, ARC-Easy, PIQA, ARC-Challenge and MMLU cloze, and lettered acc against cloze acc\_norm for MMLU, ARC-Easy, ARC-Challenge, PIQA and HellaSwag.

### 4.5 H3: MMLU against chance

Lettered MMLU accuracy is tested for equivalence to 25% with two one-sided tests (TOST; Schuirmann, 1987) and a margin of 2 points: a checkpoint is equivalent to chance if its 90% interval lies inside \[23%, 27%\] (D-11). H3 holds only if every one of the 54 checkpoints passes. We also report whether each 95% interval excludes 25%, and the share of each predicted letter.

### 4.6 Descriptive measures

Three measures are reported outside the test families. The **probability share** of the correct answer (D-24) uses each option's summed log-likelihood:

```math
\pi_i = \frac{\exp(\ell_{i,\mathrm{gold}})}{\sum_{j} \exp(\ell_{i,j})}
```

For each seed, the paired change in mean share from the earlier to the later checkpoint gets a 95% bootstrap interval; a seed counts as rising when that interval lies above zero. This bar is weaker than H1's, which requires clearing the seed spread. The **signal-to-noise ratio** follows Heineman et al. (2025): signal is the range of the 8 ladder finals divided by their mean, and noise is the relative standard deviation over each run's last three checkpoints, averaged over the 10 runs that have three. **Cost** is GPU-hours from Slurm accounting, and training compute is estimated as 6 x parameters x tokens (Kaplan et al., 2020).

## 5 Results

Table 3 gives every pre-registered verdict, judged against each hypothesis exactly as stated. The full table of 35 tests, with the logged runs behind each row, is in the results folder (Section 9).

*Table 3. Verdicts.*

| Hypothesis | Test | Result | Verdict |
| --- | --- | --- | --- |
| H1: five named measures separate checkpoints beyond seed noise; three do not | paired gap per seed against the seed spread, Holm over 8 measures, in 3 seed sets | primary set: 4 of the 5 predicted measures separate (adjusted p 0.0008 to 0.027); across all 24 tests, 7 separate, 17 inconclusive, 0 do not separate | partly supported |
| H2: the scoring format changes which model ranks best | Kendall tau-b over the 8 ladder finals; a reversal significant in both formats | tau-b from -0.37 to 1.00; no significant reversal in any of 10 pairs; 2 not supported, 8 inconclusive | not supported |
| H3: lettered MMLU within 2 points of 25% at every checkpoint | TOST, 90% interval inside \[23%, 27%\] at each of 54 checkpoints | accuracy 22.87% to 23.13%; 0 of 54 equivalent; 54 of 54 significantly below 25% | fails |

### 5.1 H1: which benchmarks separate checkpoints beyond seed noise

Bits per byte separates checkpoints in all three seed sets, LAMBADA in two, HellaSwag and ARC-Easy only in the primary set, and PIQA, MMLU, ARC-Challenge and Winogrande in none (Table 4, Figure 1). In the primary set, four of the five measures H1 predicts separate; PIQA's gains of 1.1 to 2.5 points do not clear the correction. No measure meets the bar for "does not separate", which requires every seed's interval to lie inside the spread. Winogrande's per-seed intervals are about 6 points wide and ARC-Challenge's about 4, so these tests cannot show an absence of separation.

*Table 4. H1 by seed set. Gaps are later minus earlier checkpoint; seed spread is the range of the three later scores.*

| Measure | Primary (2.0B to 3.0B) | Gap per seed, primary | Replication (E1b) | 2B branches | Seed spread: primary / E1b / branches |
| --- | --- | --- | --- | --- | --- |
| Bits per byte | separates | 0.080 to 0.082 bits | separates | separates | 0.004 / 0.010 / 0.005 bits |
| LAMBADA acc | separates | +3.0 to +5.1 pts | separates | inconclusive | 0.5 / 1.1 / 1.7 pts |
| HellaSwag acc\_norm | separates | +1.5 to +1.6 pts | inconclusive | inconclusive | 0.7 / 0.2 / 0.7 pts |
| ARC-Easy acc\_norm | separates | +2.5 to +3.6 pts | inconclusive | inconclusive | 0.3 / 3.2 / 1.2 pts |
| PIQA acc\_norm | inconclusive | +1.1 to +2.5 pts | inconclusive | inconclusive | 0.5 / 0.6 / 0.6 pts |
| MMLU cloze acc\_norm | inconclusive | +0.4 to +0.7 pts | inconclusive | inconclusive | 0.2 / 0.2 / 0.3 pts |
| ARC-Challenge acc\_norm | inconclusive | +0.6 to +2.7 pts | inconclusive | inconclusive | 2.2 / 1.0 / 0.9 pts |
| Winogrande acc | inconclusive | -1.5 to +1.8 pts | inconclusive | inconclusive | 1.2 / 1.0 / 1.0 pts |

![Figure 1: each seed's 2.0B-to-3.0B gain with its 95% interval for the 8 measures, against the seed spread](results/20261127-015308/figures/h1_primary_e6_adamw.png)

*Figure 1. Primary set (100M AdamW, 2.0B to 3.0B tokens). Each dot is one seed's paired gain with its 95% interval; the gray band is the seed spread. A measure separates when every seed clears the band after Holm correction.*

Three cases explain why the smaller comparisons fall short. In the replication set, ARC-Easy seed 2 ends 3 points below the others, so the spread (3.2 points) exceeds seed 2's own gain (2.3 points) and sits inside the other two seeds' intervals (gains 3.6 and 4.3 points). In the branch set, LAMBADA seed 1's 1.6B starting checkpoint already scored 22.9% where the other seeds scored 19.0%, so its branch gained only 0.02 points; its bits per byte was normal, so this is a checkpoint-to-checkpoint fluctuation rather than a defect. In the replication set, every seed's HellaSwag gain clears the seed spread before correction (lower bounds 0.25 to 0.67 points against a 0.24-point spread), but not after Holm correction across eight measures (adjusted p 0.149).

### 5.2 Size ladder and optimizer

HellaSwag, ARC-Easy, LAMBADA and bits per byte improve at every step (50M to 100M, 100M to 200M, 200M to 350M) under both optimizers, with each step significant after Holm correction (Table 5, Figure 2). These are the same four measures that separate checkpoints in H1, so the two checks agree.

*Table 5. Ladder finals at 50M, 100M, 200M and 350M (seed 0). Accuracies in percent; bits per byte in bits.*

| Measure | AdamW: 50M / 100M / 200M / 350M | Muon: 50M / 100M / 200M / 350M | Every step significant |
| --- | --- | --- | --- |
| HellaSwag acc\_norm | 27.2 / 28.6 / 31.2 / 35.1 | 27.8 / 29.6 / 32.8 / 37.6 | yes, both optimizers |
| ARC-Easy acc\_norm | 37.8 / 42.8 / 45.4 / 48.2 | 40.5 / 43.7 / 47.2 / 51.1 | yes, both optimizers |
| LAMBADA acc | 16.8 / 18.7 / 24.4 / 27.6 | 19.4 / 22.0 / 26.0 / 32.3 | yes, both optimizers |
| Bits per byte | 1.119 / 1.036 / 0.967 / 0.910 | 1.081 / 1.005 / 0.934 / 0.881 | yes, both optimizers |
| PIQA acc\_norm | 57.9 / 58.8 / 61.0 / 63.1 | 58.3 / 59.8 / 63.3 / 66.1 | no |
| MMLU cloze acc\_norm | 25.9 / 26.8 / 27.5 / 28.0 | 26.4 / 26.8 / 27.7 / 28.8 | no |
| ARC-Challenge acc\_norm | 22.6 / 23.7 / 25.2 / 25.4 | 24.6 / 23.4 / 24.7 / 25.7 | no |
| Winogrande acc | 53.1 / 53.4 / 50.7 / 50.9 | 51.5 / 51.5 / 49.7 / 51.1 | no |

![Figure 2: score by model size for the 8 measures, AdamW and Muon, with 95% intervals](results/20261127-015308/figures/ladder.png)

*Figure 2. Score against model size for the eight measures, AdamW and Muon, with 95% intervals. The dotted line is chance.*

Muon is ahead of AdamW wherever the difference is significant after Holm correction, and AdamW is never significantly ahead. Muon leads on bits per byte and LAMBADA at all four sizes, on HellaSwag from 100M upward, on ARC-Easy at 50M and 350M, and on PIQA at 350M. The largest gap is LAMBADA at 350M, +4.7 points \[3.6, 5.7\]. The 50M Muon run used weight decay 0.3 rather than 0.1, so its gap mixes optimizer and weight decay.

### 5.3 H2: scoring format and ranking

No change of format significantly reverses any pair of models, so nothing supports H2 (Table 6). Length normalization leaves the HellaSwag and ARC-Easy rankings identical, with tau intervals above the 0.8 floor, so H2 is not supported there; the other eight pairs are inconclusive.

*Table 6. Kendall tau-b between the rankings of the 8 ladder finals under two formats.*

| Format pair | Kendall tau-b \[95% CI\] | Verdict |
| --- | --- | --- |
| HellaSwag, raw vs normalized | 1.00 \[0.93, 1.00\] | not supported |
| ARC-Easy, raw vs normalized | 1.00 \[0.86, 1.00\] | not supported |
| PIQA, raw vs normalized | 0.93 \[0.64, 1.00\] | inconclusive |
| MMLU cloze, raw vs normalized | 1.00 \[0.71, 1.00\] | inconclusive |
| ARC-Challenge, raw vs normalized | 0.64 \[0.04, 0.84\] | inconclusive |
| HellaSwag, lettered vs cloze | 0.30 \[-0.55, 0.64\] | inconclusive |
| MMLU, lettered vs cloze | 0.21 \[-0.50, 0.57\] | inconclusive |
| PIQA, lettered vs cloze | 0.07 \[-0.30, 0.47\] | inconclusive |
| ARC-Challenge, lettered vs cloze | 0.00 \[-0.52, 0.62\] | inconclusive |
| ARC-Easy, lettered vs cloze | -0.37 \[-0.72, 0.52\] | inconclusive |

The lettered and cloze rankings clearly disagree: every upper bound is at most 0.64, far below the 0.8 floor. They disagree because the lettered ranking is noise, not a rival ranking (Figure 3). Every model up to 200M answers "A" on 94% to 100% of lettered questions, so its score equals the share of questions whose key is A: 25.0% on ARC-Easy and HellaSwag, 22.7% on ARC-Challenge and 49.5% on PIQA. At 350M the models begin to vary their letters (A on 58% of PIQA for AdamW, 79% of ARC for Muon), still with no gain in accuracy. The pre-registered rule requires a reversal significant in both formats, which noise cannot produce, so the verdict is inconclusive rather than supported.

![Figure 3: each ladder model's cloze score and lettered score; lettered scores collapse to chance](results/20261127-015308/figures/h2_formats.png)

*Figure 3. Each ladder model's cloze score (left) and lettered score (right); A = AdamW, M = Muon. Cloze scores spread out by size; lettered scores collapse to the chance level.*

### 5.4 H3: lettered MMLU against chance

No checkpoint passes the equivalence test, because all 54 sit about 2 points below chance rather than near it (Figure 4). Accuracy ranges from 22.87% to 23.13%. Every 90% interval starts between 22.29% and 22.55%, outside the 23% to 27% band, and every 95% interval excludes 25%.

![Figure 4: lettered MMLU accuracy at all 54 checkpoints with 90% intervals, against the 23% to 27% band and the always-A score](results/20261127-015308/figures/h3_mmlu.png)

*Figure 4. Lettered MMLU accuracy at all 54 checkpoints with 90% intervals. The gray region is the 23% to 27% equivalence band; the dashed line is the score of always answering A.*

The cause is a letter bias (Figure 5). Every checkpoint answers "A" on 75% to 100% of questions, and A is the correct answer on 22.9% of MMLU questions (B 24.6%, C 25.5%, D 26.9%). A model that always answers A scores exactly 22.9%, which is where every checkpoint lands. H3 therefore fails as written but holds in substance: no sub-1B checkpoint shows MMLU knowledge in lettered form.

![Figure 5: share of each predicted letter on lettered MMLU for the 8 ladder finals, against the answer key](results/20261127-015308/figures/mmlu_letters.png)

*Figure 5. Share of each predicted letter on lettered MMLU for the 8 ladder finals, against the answer key (top row).*

### 5.5 Learning that accuracy misses

For MMLU cloze and PIQA, the correct answer gains probability over the wrong options in all 9 seed comparisons, although their accuracy separates checkpoints in none (Table 7, Figure 6). The MMLU cloze gains are small, +0.35 to +0.63 points of share, but consistent. Winogrande shows no movement at all. The raw log-probability of the correct answer also rises almost everywhere, but it rises whenever text in general becomes more likely, and long answers inflate it, so it is not used for conclusions.

*Table 7. Probability share of the correct answer across the 9 seed comparisons (3 seed sets x 3 seeds).*

| Task | Seeds where the share rises (of 9) | Seed sets where accuracy separates (of 3) |
| --- | --- | --- |
| ARC-Easy | 9 | 1 |
| PIQA | 9 | 0 |
| MMLU cloze | 9 | 0 |
| HellaSwag | 8 | 1 |
| ARC-Challenge | 3 | 0 |
| Winogrande | 0 | 0 |
| MMLU lettered | mixed: rises in some seeds, falls significantly in two | not tested |

![Figure 6: change in the correct answer's probability share per seed with 95% intervals, for each seed set](results/20261127-015308/figures/gold_logprob.png)

*Figure 6. Change in the correct answer's probability share per seed, with 95% intervals, for each seed set. Right of zero means the model prefers the correct answer more.*

### 5.6 Signal to noise

HellaSwag has the best signal-to-noise ratio (21.1) and ARC-Challenge the worst (4.9) (Table 8).

*Table 8. Signal-to-noise ratio after Heineman et al. (2025).*

| Measure | Signal | Noise (10 runs) | SNR |
| --- | --- | --- | --- |
| HellaSwag | 0.333 | 0.016 | 21.1 |
| PIQA | 0.134 | 0.011 | 12.6 |
| ARC-Easy | 0.298 | 0.027 | 11.3 |
| MMLU cloze | 0.105 | 0.010 | 11.0 |
| Bits per byte | 0.240 | 0.025 | 9.7 |
| LAMBADA | 0.660 | 0.074 | 9.0 |
| Winogrande | 0.072 | 0.013 | 5.7 |
| ARC-Challenge | 0.126 | 0.026 | 4.9 |

This noise is the fluctuation between checkpoints within one run, not the spread between seeds, so the ranking differs from H1's. MMLU cloze scores well here only because its scores barely move between checkpoints; it still fails every H1 test. LAMBADA has the largest noise, which matches the seed 1 fluctuation in Section 5.1.

## 6 Recommended suite and cost

### 6.1 A compact suite for sub-1B models

For checkpoints below 1B parameters, four measures carry the decisions: bits per byte, LAMBADA, HellaSwag and ARC-Easy, the last two in cloze form with length normalization (Table 9). Every other measure either never separates checkpoints or carries no ranking at this scale.

*Table 9. Recommendation per measure.*

| Measure | Recommendation | Evidence |
| --- | --- | --- |
| Bits per byte | keep, primary | separates in 3 of 3 seed sets; every ladder step significant; no format choices |
| LAMBADA | keep | separates in 2 of 3 seed sets; every ladder step significant; largest optimizer gaps |
| HellaSwag, cloze | keep | separates in the primary set; best signal to noise (21.1); every ladder step significant |
| ARC-Easy, cloze | keep | separates in the primary set; every ladder step significant; seed spread can reach 3 points |
| PIQA, cloze | secondary; read the probability share | accuracy never separates; share rises in 9 of 9 seed comparisons |
| MMLU, cloze | optional; report the probability share only | accuracy flat; share rises in 9 of 9; 14,042 questions, the costliest task |
| ARC-Challenge | drop below 1B | never separates; worst signal to noise (4.9) |
| Winogrande | drop below 1B | never separates; no growth with size; share never moves |
| Any lettered format, MMLU included | drop below 1B | every model scores the always-A baseline |

ARC-Challenge, MMLU and the lettered formats should be revisited at 1B parameters and above. At 350M the first models stop answering only "A", which is where these tests may begin to work; the only 1B-scale checkpoints available came from an unfinished run and were not scored (D-26), so this remains untested.

### 6.2 Compute cost

The whole evaluation used 60.7 V100 GPU-hours across 80 Slurm jobs, measured with Slurm accounting (Table 10). Scoring one checkpoint on the full suite takes about 1 GPU-hour at 100M, 1.8 at 200M and 2.2 at 350M.

*Table 10. Evaluation cost by batch. Rows are rounded; the total is computed from unrounded values.*

| Batch | Jobs | V100 GPU-hours |
| --- | --- | --- |
| Core tasks, first wave | 7 | 5.3 |
| Full suite, priority checkpoints | 26 | 18.2 |
| Full suite, priority checkpoints rerun after a rate-limit failure | 7 | 5.2 |
| Full suite, remaining checkpoints | 25 | 25.5 |
| Full suite, 2B branches | 3 | 2.9 |
| Lettered tasks | 8 | 3.6 |
| 350M smoke tests | 4 | 0.2 |
| **Total** | **80** | **60.7** |

Training compute of the scored checkpoints, estimated as 6 x parameters x tokens, runs from 1.5e17 FLOPs (50M final) to 7.4e18 FLOPs (350M final). The course budget is about 40 A100-hours; because an A100 is faster than a V100, the A100-equivalent use is lower than 60.7 hours. The reproduction job in Appendix A is not included in the total.

## 7 Limitations

**Seed noise at one size.** Seed noise was measured only at 100M parameters; every other size has a single run, so the 100M spread stands in for the noise at 50M, 200M and 350M (D-12). This assumption is untested.

**Learning-rate decay inside the primary comparison.** The E6 runs decay the learning rate from 2.4B to 3.0B tokens, and most of the 2.0B-to-3.0B gain arrives during that decay (seed 0 bits per byte: 1.058 at 2.0B, 1.053 at 2.4B, 0.976 at 3.0B). The primary gaps therefore measure more tokens plus annealing. A comparison inside the constant learning-rate phase would likely show smaller gaps and fewer separations.

**Seed-noise models.** The playbook's dedicated three-seed 100M runs were never trained. Team 3's E6 trunks, which differ only in seed, replace them (D-02).

**Lettered task files.** The lettered ARC, PIQA and HellaSwag task files were written for this study rather than taken from another team member, and frozen by hash before any lettered result existed (D-22). Their layout copies lm-eval's lettered MMLU, but other lettered layouts could behave differently.

**Reproduction by the same author.** The playbook asks for a cold reproduction by someone outside the study; the reproduction here was run by the author from a fresh copy of the code (D-23). It matched every question's outcome but not the stated log-likelihood tolerance (Appendix A).

**Inputs not available.** No finished checkpoint at or above 1B parameters, no contamination flags and no GW held-out tasks reached this study by the cut-off dates (D-15, D-16, D-21). The only 1.15B checkpoints available by then came from Team 3's run `team3-e10-resv-test` (Muon), which stopped about halfway through its schedule; its last saved checkpoint is at 5.77B tokens. They were not scored, a departure from D-16, because one unfinished single-seed run cannot be compared with the ladder or tested against seed noise (D-26). The findings therefore cover the 50M, 100M, 200M and 350M models on public benchmarks only.

**Descriptive measures.** The probability-share result is tested against zero, not against the seed spread, so it shows the direction of learning, not separation beyond noise (D-24).

**Bootstrap size.** We used 10,000 bootstrap replicates instead of the playbook's 1,000, a deviation fixed before results (D-09).

## 8 Conclusion

Below 1B parameters, only a few standard measures move beyond seed noise. Bits per byte is the most reliable, separating a 2B and a 3B-token checkpoint in every seed set; LAMBADA, HellaSwag and ARC-Easy follow, and the same four improve at every step of the size ladder. PIQA, MMLU, ARC-Challenge and Winogrande accuracy never separate checkpoints at this scale.

Scoring format matters less than expected for cloze tasks: length normalization never significantly reverses two models. Lettered scoring, however, carries no information below 1B parameters, because every model answers mostly "A" and scores exactly the always-A baseline. Lettered MMLU therefore sits below chance, not at it, at all 54 checkpoints.

Accuracy also hides real learning. The correct answer's probability share rises consistently on MMLU cloze and PIQA while their accuracy stays flat. Small-scale studies should report bits per byte, LAMBADA, HellaSwag and ARC-Easy, read PIQA and MMLU through probability share, and defer lettered formats until models reach 1B parameters.

## 9 Data and code availability

Every number, table and figure in this paper comes from one frozen analysis run, `20261127-015308` (November 27, 2026), committed to the `rq41-hc` branch of the repository `hanchen2026/gw1b-f2026`. Table 11 maps each result to its file; all paths are relative to the repository root.

*Table 11. Where each result lives in the repository.*

| Result | Path |
| --- | --- |
| Table 3, and the full 35-test verdict table with the logged runs behind each row | `rq41/results/20261127-015308/verdicts.md`, `verdicts.csv` |
| Tables 4 to 8: every gap, interval, Holm-adjusted p, tau, H3 flag, letter share, probability share and signal-to-noise value | `rq41/results/20261127-015308/summary.md` (readable), `results.json` (machine-readable) |
| Every score with its 95% interval: 788 rows of checkpoint, task and metric | `rq41/results/20261127-015308/scores.csv` |
| Figures 1 to 6, as PNG and SVG, with captions | `rq41/results/20261127-015308/figures/`: `h1_primary_e6_adamw`, `ladder`, `h2_formats`, `h3_mmlu`, `mmlu_letters`, `gold_logprob`; `captions.md` |
| H1 figures for the replication and branch sets, and the tau intervals of Table 6 | same folder: `h1_replication_e1b_adamw`, `h1_secondary_e6_2b_branches`, `h2_tau` |
| Table 10, per job and per checkpoint (GPU-hours, training tokens, FLOPs) | `rq41/results/20261127-015308/cost/`: `jobs.csv`, `checkpoints.csv`, `summary.md` |
| Appendix A: independent recomputation, 153 checks | `rq41/results/20261127-015308/verification.txt` |
| Score files shared with other teams | `rq41/results/20261127-015308/handoff/` |
| Pre-registered rules, D-01 to D-25 | `rq41/DECISION_LOG.md`; machine-readable plan `rq41/analysis_plan_v1.json` |
| Protocol and the commands that produce every number | `rq41/PROTOCOL.md` |
| Table 2: frozen suite and dataset pins | `rq41/suite_v1.yaml`; `rq41/pilot_revisions.json`, `rq41/suite_v1_revisions.json`, `rq41/lettered_revisions.json` |
| Lettered task files and the twin-document check | `rq41/lettered_tasks_hc/`; `rq41/lettered.py` |
| Evaluation jobs, one row per checkpoint | `rq41/ops/plans/*.tsv`; `rq41/suite_job.py` |
| Analysis and figure code | `rq41/final_analysis.py`; `rq41/figures.py` |
| Cost, verdict, verification and reproduction scripts | `rq41/ops/cost_table.py`, `verdict_table.py`, `verify_analysis.py`, `compare_repro.py` |

The per-question records (one line per question per checkpoint, with every option's log-likelihood) and the job logs are too large for the repository. They remain on the course cluster under `/scratch/gw1b-class/users/hanc26/rq41_outputs/`, and the original analysis folder is `/scratch/gw1b-class/users/hanc26/rq41_analysis/20261127-015308/`. The model checkpoints belong to Team 3, under `/scratch/gw1b-class/teams/team3/runs/`.

To regenerate the results from the per-question records, follow steps 4 to 8 of `rq41/PROTOCOL.md`: `bash rq41/ops/run_analysis.sh`, then `python3 rq41/ops/verify_analysis.py FOLDER` and `python3 rq41/ops/verdict_table.py FOLDER`. To rescore a checkpoint from scratch, follow its section 4.

## Acknowledgments

Team 3 trained every model evaluated here. Omar built the RQ4.1 evaluation and statistical foundation this work builds on: per-question records, pinned datasets and the paired bootstrap design. Han Chen prepared, ran, verified and analysed the experiments and wrote this paper.

## References

Biderman, S., Schoelkopf, H., Sutawika, L., et al. (2024). [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782). arXiv:2405.14782.

Bisk, Y., Zellers, R., Le Bras, R., Gao, J., and Choi, Y. (2020). [PIQA: Reasoning about Physical Commonsense in Natural Language](https://arxiv.org/abs/1911.11641). AAAI 2020.

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., and Tafjord, O. (2018). [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457). arXiv:1803.05457.

Gu, Y., Tafjord, O., Kuehl, B., Haddad, D., Dodge, J., and Hajishirzi, H. (2025). [OLMES: A Standard for Language Model Evaluations](https://aclanthology.org/2025.findings-naacl.282). Findings of NAACL 2025.

Heineman, D., Hofmann, V., Magnusson, I., Gu, Y., Smith, N. A., Hajishirzi, H., Lo, K., and Dodge, J. (2025). [Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation](https://arxiv.org/abs/2508.13144). NeurIPS 2025.

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. (2021). [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300). ICLR 2021.

Holm, S. (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). Scandinavian Journal of Statistics, 6(2), 65 to 70.

Jordan, K., et al. (2024). [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). Blog post.

Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361). arXiv:2001.08361.

Kendall, M. G. (1945). [The Treatment of Ties in Ranking Problems](https://doi.org/10.1093/biomet/33.3.239). Biometrika, 33(3), 239 to 251.

Loshchilov, I., and Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). ICLR 2019.

Madaan, L., Singh, A. K., Schaeffer, R., Poulton, A., Koyejo, S., Stenetorp, P., Narang, S., and Hupkes, D. (2024). [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229). arXiv:2406.10229.

Paperno, D., Kruszewski, G., Lazaridou, A., et al. (2016). [The LAMBADA dataset: Word prediction requiring a broad discourse context](https://arxiv.org/abs/1606.06031). ACL 2016.

Penedo, G., Kydlíček, H., Ben Allal, L., et al. (2024). [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557). arXiv:2406.17557.

Sakaguchi, K., Le Bras, R., Bhagavatula, C., and Choi, Y. (2020). [WinoGrande: An Adversarial Winograd Schema Challenge at Scale](https://arxiv.org/abs/1907.10641). AAAI 2020.

Schaeffer, R., Miranda, B., and Koyejo, S. (2023). [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) NeurIPS 2023.

Schuirmann, D. J. (1987). [A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability](https://doi.org/10.1007/BF01068419). Journal of Pharmacokinetics and Biopharmaceutics, 15(6), 657 to 680.

Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. (2019). [HellaSwag: Can a Machine Really Finish Your Sentence?](https://arxiv.org/abs/1905.07830) ACL 2019.

Zheng, C., Zhou, H., Meng, F., Zhou, J., and Huang, M. (2024). [Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882). ICLR 2024.

## Appendix A: Verification and reproduction

### A.1 Independent recomputation

Every number and verdict in Section 5 was recomputed by a separate checker that shares no code with the analysis, and all 153 checks pass. The checker, `rq41/ops/verify_analysis.py`, starts from `scores.csv` and the pre-registered plan. It rebuilds the seed scores and spreads, every per-seed gap, every Holm adjustment and each verdict rule. It also rebuilds the ladder and optimizer comparisons, Kendall tau for all 10 format pairs, the H3 flags at all 54 checkpoints and the signal-to-noise ratios. Finally, it confirms that every planned checkpoint has every measure on its full evaluation split (788 rows).

To test the checker itself, single errors were planted one at a time: a changed H1 verdict, Holm value, tau, H3 flag and signal value. Each one made the checker fail. The full report is `rq41/results/20261127-015308/verification.txt`.

### A.2 Reproduction from a fresh copy

A reproduction from a fresh clone of the `rq41-hc` branch, following only the written protocol, matched every question's outcome but not the stated log-likelihood tolerance (D-23, D-25). It rescored HellaSwag, ARC-Easy and PIQA for E6 seed 0 at 3.0B tokens (step 11444). All 14,256 questions gave the same result under both acc and acc\_norm, and all six task scores matched to four decimals.

Answer log-likelihoods differed from the originals by up to 1.2e-4 nats, above the 1e-5 tolerance fixed in advance, so the reproduction is reported as not reproduced within tolerance; the tolerance was not changed afterwards. Only 268 of 53,345 answer log-likelihoods (0.5%) differed by more than 1e-5, and the largest relative difference was 6.6e-7, consistent with 32-bit floating-point rounding between GPU runs; that cause is likely but was not verified. The smallest gap between any question's top two raw log-likelihoods was 1.75e-3, 14 times the largest difference, so no raw-score answer could have changed. The comparison script is `rq41/ops/compare_repro.py` and the job plan `rq41/ops/plans/suite-p6-reproduce.tsv`.

## Appendix B: Pre-registered decisions cited

Table 12 lists the decision-log entries cited in this paper. The full text of each is in `rq41/DECISION_LOG.md`.

*Table 12. Decision-log entries. Entries from November 20 precede every full-split result; later entries precede the results they govern, except D-25.*

| Entry | Date (2026) | What it fixes |
| --- | --- | --- |
| D-02 | Nov 20 | Seed-noise models: Team 3's E6 100M AdamW trunks, seeds 0 to 2 |
| D-03, D-04 | Nov 20 | Primary H1 comparison (2.0B to 3.0B) and the seed spread as the range of the three 3.0B scores |
| D-05 | Nov 20 | H1 rule: one-sided paired test against the spread, maximum over seeds, Holm across 8 measures |
| D-06, D-08 | Nov 20 | Benchmarks, splits, formats and primary metrics |
| D-07 | Nov 20 | Size ladder and the 50M Muon weight-decay mismatch |
| D-09 | Nov 20 | Bootstrap: 10,000 percentile replicates, resampling unit per task |
| D-10 | Nov 20 | H2 rule: Kendall tau-b, significant reversal, 0.8 floor |
| D-11 | Nov 20 | H3 rule: TOST with a 2-point margin at every checkpoint; letter shares reported |
| D-12 | Nov 20 | The 100M seed spread stands in for other sizes |
| D-14 | Nov 20 | Bits per byte: first 400 windows of the validation split |
| D-15, D-16, D-21 | Nov 20 and 25 | External inputs (contamination flags, held-out tasks, 1B checkpoints) reported as not available |
| D-20 | Nov 25 | Secondary H1 set: the E6 2B branches |
| D-22 | Nov 26 | Lettered ARC, PIQA and HellaSwag task files, frozen by sha256 |
| D-23 | Nov 26 | Single-author study; reproduction from a fresh copy replaces the outside reproduction |
| D-24 | Nov 26 | Probability share, cost and figures as descriptive measures |
| D-25 | Nov 27 | Reproduction result reported against the unchanged tolerance |
| D-26 | Nov 29 | Checkpoints of an unfinished 1.15B run found and not scored, a departure from D-16 |
