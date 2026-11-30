# RQ4.1 evaluation cost ledger

Generated 2026-11-26 20:00 from `/scratch/gw1b-class/users/hanc26/rq41_outputs` with Slurm sacct (allocation elapsed time x allocated GPUs).

- Jobs: 80 (0 still running or pending, counted so far)
- GPU-hours, all jobs: **60.7** on v100
- GPU-hours in jobs that did not complete (failed, cancelled, timed out, still running): 1.3
- Playbook evaluation budget: about 40.0 A100-hours. These are v100 hours; an A100 is faster, so the A100-equivalent use is lower than this total.
- Dollars: not computed (pass --usd-per-gpu-hour RATE)

## By batch

| Batch | Jobs | Completed | GPU-hours |
| --- | --- | --- | --- |
| 350m-smoke-t5ql77b6 | 2 | 0 | 0.0 |
| 350m-smoke-wyc72d8v | 2 | 2 | 0.2 |
| full3-all-20261120-014704 | 7 | 7 | 5.3 |
| suite-p1-core-20261120-023353 | 26 | 19 | 18.2 |
| suite-p1-rerun-suite-20261125-223244 | 7 | 7 | 5.2 |
| suite-p2-rest-20261125-223304 | 25 | 25 | 25.5 |
| suite-p4-e6-2b-branches-20261125-225720 | 3 | 3 | 2.9 |
| suite-p5-lettered-20261125-234647 | 8 | 8 | 3.6 |

## Training compute of the scored checkpoints

Training FLOPs use the standard 6 x parameters x training tokens approximation.

| Checkpoint | Parameters | Training tokens | Training FLOPs | Evaluation GPU-hours |
| --- | --- | --- | --- | --- |
| team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0@1000 | 50,213,376 | 262,144,000 | 7.898e+16 | 0.86 |
| team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0@1907 | 50,213,376 | 499,908,608 | 1.506e+17 | 1.22 |
| team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0@1000 | 50,213,376 | 262,144,000 | 7.898e+16 | 0.89 |
| team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0@1907 | 50,213,376 | 499,908,608 | 1.506e+17 | 1.23 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@2000 | 100,092,672 | 524,288,000 | 3.149e+17 | 0.94 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@3000 | 100,092,672 | 786,432,000 | 4.723e+17 | 0.96 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0@3814 | 100,092,672 | 999,817,216 | 6.004e+17 | 1.37 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@2000 | 100,092,672 | 524,288,000 | 3.149e+17 | 0.96 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@3000 | 100,092,672 | 786,432,000 | 4.723e+17 | 0.94 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s1@3814 | 100,092,672 | 999,817,216 | 6.004e+17 | 0.97 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@2000 | 100,092,672 | 524,288,000 | 3.149e+17 | 0.97 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@3000 | 100,092,672 | 786,432,000 | 4.723e+17 | 0.95 |
| team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s2@3814 | 100,092,672 | 999,817,216 | 6.004e+17 | 0.99 |
| team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0@2000 | 100,092,672 | 524,288,000 | 3.149e+17 | 0.95 |
| team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0@3814 | 100,092,672 | 999,817,216 | 6.004e+17 | 1.33 |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3000 | 200,573,952 | 1,572,864,000 | 1.893e+18 | 1.30 |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3500 | 200,573,952 | 1,835,008,000 | 2.208e+18 | 1.23 |
| team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0@3814 | 200,573,952 | 1,999,634,432 | 2.406e+18 | 1.80 |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3000 | 200,573,952 | 1,572,864,000 | 1.893e+18 | 1.30 |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3500 | 200,573,952 | 1,835,008,000 | 2.208e+18 | 1.23 |
| team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0@3814 | 200,573,952 | 1,999,634,432 | 2.406e+18 | 1.78 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s0@7629 | 100,092,672 | 1,999,896,576 | 1.201e+18 | 0.97 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s1@7629 | 100,092,672 | 1,999,896,576 | 1.201e+18 | 0.96 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s2@7629 | 100,092,672 | 1,999,896,576 | 1.201e+18 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@10682 | 100,092,672 | 2,800,222,208 | 1.682e+18 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@11444 | 100,092,672 | 2,999,975,936 | 1.802e+18 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@1526 | 100,092,672 | 400,031,744 | 2.402e+17 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@3052 | 100,092,672 | 800,063,488 | 4.805e+17 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@4578 | 100,092,672 | 1,200,095,232 | 7.207e+17 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@6104 | 100,092,672 | 1,600,126,976 | 9.610e+17 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@7630 | 100,092,672 | 2,000,158,720 | 1.201e+18 | 0.97 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@9156 | 100,092,672 | 2,400,190,464 | 1.441e+18 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@10682 | 100,092,672 | 2,800,222,208 | 1.682e+18 | 0.96 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@11444 | 100,092,672 | 2,999,975,936 | 1.802e+18 | 1.00 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@1526 | 100,092,672 | 400,031,744 | 2.402e+17 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@3052 | 100,092,672 | 800,063,488 | 4.805e+17 | 0.94 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@4578 | 100,092,672 | 1,200,095,232 | 7.207e+17 | 0.96 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@6104 | 100,092,672 | 1,600,126,976 | 9.610e+17 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@7630 | 100,092,672 | 2,000,158,720 | 1.201e+18 | 0.98 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s1@9156 | 100,092,672 | 2,400,190,464 | 1.441e+18 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@10682 | 100,092,672 | 2,800,222,208 | 1.682e+18 | 0.97 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@11444 | 100,092,672 | 2,999,975,936 | 1.802e+18 | 1.00 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@1526 | 100,092,672 | 400,031,744 | 2.402e+17 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@3052 | 100,092,672 | 800,063,488 | 4.805e+17 | 0.95 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@4578 | 100,092,672 | 1,200,095,232 | 7.207e+17 | 0.97 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@6104 | 100,092,672 | 1,600,126,976 | 9.610e+17 | 0.97 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@7630 | 100,092,672 | 2,000,158,720 | 1.201e+18 | 0.96 |
| team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s2@9156 | 100,092,672 | 2,400,190,464 | 1.441e+18 | 0.97 |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6250 | 353,614,080 | 3,276,800,000 | 6.952e+18 | 1.59 |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6500 | 353,614,080 | 3,407,872,000 | 7.230e+18 | 1.50 |
| team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0@6675 | 353,614,080 | 3,499,622,400 | 7.425e+18 | 2.19 |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6250 | 353,614,080 | 3,276,800,000 | 6.952e+18 | 1.65 |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6500 | 353,614,080 | 3,407,872,000 | 7.230e+18 | 1.51 |
| team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0@6675 | 353,614,080 | 3,499,622,400 | 7.425e+18 | 2.24 |
