# PrepMem report: tabfact__qwen3.5-9b (dataset tabfact, model qwen3.5:9b)

Dataset: `tabfact` (task verify). Model: `qwen3.5:9b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=25, q_per_table=8, min_q=8, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 200 | 0.655 | 2.895 | 1.005 | 0.745 | 0.045 | 1.100 | 0.000 | 2638.055 | 299.915 | 14.489 | 13.940 | 0.000 | 0/0/0 | 0 | 0 | 8 |
| prepmem | 200 | 0.650 | 2.830 | 1.005 | 0.530 | 0.045 | 1.100 | 0.150 | 2472.105 | 320.925 | 15.308 | 1.411 | 0.289 | 30/7/6 | 10 | 0 | 8 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 200 | 1 | 0 | 0.005 | 0.000 | -0.005 | [-0.015, 0.000] | 1.000 | 0 | 1 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 149. Exact repeats: 34 (22.8%). Exact-or-semantic (cos >= 0.9) repeats: 46 (30.9%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 2 | 0 | 0 |
| normalize | 147 | 34 | 46 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
