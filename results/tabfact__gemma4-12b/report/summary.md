# PrepMem report: tabfact__gemma4-12b (dataset tabfact, model gemma4:12b)

Dataset: `tabfact` (task verify). Model: `gemma4:12b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=25, q_per_table=8, min_q=8, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 200 | 0.805 | 2.590 | 1.000 | 0.510 | 0.025 | 1.055 | 0.000 | 2404.125 | 386.825 | 15.729 | 14.465 | 0.000 | 0/0/0 | 0 | 0 | 3 |
| prepmem | 200 | 0.805 | 2.605 | 1.000 | 0.385 | 0.025 | 1.055 | 0.140 | 2293.150 | 369.455 | 15.087 | 0.524 | 0.248 | 21/0/4 | 10 | 0 | 3 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 200 | 0 | 0 | 0.000 | 0.000 | 0.000 | [0.000, 0.000] | 1.000 | 0 | 0 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 101. Exact repeats: 29 (28.7%). Exact-or-semantic (cos >= 0.9) repeats: 29 (28.7%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 16 | 0 | 0 |
| normalize | 85 | 29 | 29 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
