# PrepMem report: wtq__gemma4-12b (dataset wtq, model gemma4:12b)

Dataset: `wtq` (task qa). Model: `gemma4:12b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=25, q_per_table=8, min_q=8, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 200 | 0.555 | 2.885 | 1.000 | 0.750 | 0.100 | 1.035 | 0.000 | 2388.980 | 374.030 | 17.709 | 16.742 | 0.000 | 0/0/0 | 0 | 0 | 3 |
| prepmem | 200 | 0.565 | 2.755 | 1.000 | 0.530 | 0.095 | 1.030 | 0.100 | 2156.760 | 354.790 | 15.356 | 9.981 | 0.276 | 33/2/5 | 6 | 0 | 2 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 200 | 1 | 3 | 0.005 | 0.015 | 0.010 | [-0.010, 0.030] | 0.625 | 0 | 0 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 149. Exact repeats: 40 (26.8%). Exact-or-semantic (cos >= 0.9) repeats: 43 (28.9%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 57 | 6 | 6 |
| normalize | 92 | 34 | 37 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
