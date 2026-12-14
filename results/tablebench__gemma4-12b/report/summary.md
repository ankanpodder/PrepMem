# PrepMem report: tablebench__gemma4-12b (dataset tablebench, model gemma4:12b)

Dataset: `tablebench` (task qa). Model: `gemma4:12b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=1000, q_per_table=1000, min_q=1, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 492 | 0.644 | 2.793 | 1.000 | 0.742 | 0.020 | 1.030 | 0.000 | 2318.825 | 304.140 | 12.070 | 11.979 | 0.000 | 0/0/0 | 0 | 0 | 10 |
| prepmem | 492 | 0.646 | 2.811 | 1.000 | 0.732 | 0.030 | 1.030 | 0.018 | 2343.496 | 325.161 | 15.296 | 15.538 | 0.038 | 11/2/1 | 1 | 0 | 10 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 492 | 5 | 6 | 0.010 | 0.012 | 0.002 | [-0.010, 0.016] | 1.000 | 0 | 0 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 364. Exact repeats: 12 (3.3%). Exact-or-semantic (cos >= 0.9) repeats: 13 (3.6%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 121 | 4 | 4 |
| normalize | 243 | 8 | 9 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
