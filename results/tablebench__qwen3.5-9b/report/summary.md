# PrepMem report: tablebench__qwen3.5-9b (dataset tablebench, model qwen3.5:9b)

Dataset: `tablebench` (task qa). Model: `qwen3.5:9b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=1000, q_per_table=1000, min_q=1, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 492 | 0.516 | 2.604 | 1.000 | 0.502 | 0.039 | 1.063 | 0.000 | 2024.713 | 201.000 | 9.802 | 9.770 | 0.000 | 0/0/0 | 0 | 0 | 14 |
| prepmem | 492 | 0.518 | 2.604 | 1.000 | 0.484 | 0.039 | 1.061 | 0.020 | 2009.486 | 200.504 | 9.778 | 0.050 | 0.036 | 5/2/2 | 2 | 0 | 14 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 492 | 0 | 1 | 0.000 | 0.002 | 0.002 | [0.000, 0.008] | 1.000 | 0 | 0 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 247. Exact repeats: 4 (1.6%). Exact-or-semantic (cos >= 0.9) repeats: 6 (2.4%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 89 | 1 | 2 |
| normalize | 158 | 3 | 4 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
