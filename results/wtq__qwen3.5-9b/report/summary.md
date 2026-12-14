# PrepMem report: wtq__qwen3.5-9b (dataset wtq, model qwen3.5:9b)

Dataset: `wtq` (task qa). Model: `qwen3.5:9b` (backend ollama, think=False, num_predict=2048). Sample: n_tables=25, q_per_table=8, min_q=8, sample seed 0.

Order seeds present: [0] (main tables use seed 0).

## Per-condition metrics

| condition | n | acc | calls | planner | programmer | exec_fix | analyzer | judge | prompt tok | compl tok | LLM latency s | wall s* | reuse rate | reused (ex/sem/judge) | conflicts | naive hits | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 200 | 0.385 | 2.550 | 1.000 | 0.415 | 0.070 | 1.065 | 0.000 | 1912.900 | 193.140 | 10.181 | 9.859 | 0.000 | 0/0/0 | 0 | 0 | 4 |
| prepmem | 200 | 0.385 | 2.555 | 1.000 | 0.345 | 0.065 | 1.065 | 0.080 | 1850.435 | 192.820 | 10.158 | 0.710 | 0.169 | 4/8/2 | 1 | 0 | 4 |

Time: **LLM latency s** (mean summed LLM latency per question; cached calls count with their originally recorded latency) is the time metric. *wall s is not comparable across conditions (shared LLM cache makes later conditions faster); reported for reference only.

## Paired comparison vs `none`

Harm = correct in none but wrong in condition; help = reverse. CI: paired bootstrap (1000 resamples, seed 0). p: exact McNemar.

| condition | paired n | harm | help | harm rate | help rate | net delta | 95% CI | McNemar p | harmed w/ reuse | harmed w/ conflict | harmed w/ error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prepmem | 200 | 0 | 0 | 0.000 | 0.000 | 0.000 | [0.000, 0.000] | 1.000 | 0 | 0 | 0 |

## RQ1: reuse potential (from `none` logs)

Planned derive/normalize ops: 83. Exact repeats: 5 (6.0%). Exact-or-semantic (cos >= 0.9) repeats: 13 (15.7%).

| op type | planned | exact repeats | semantic repeats |
|---|---|---|---|
| derive | 23 | 3 | 3 |
| normalize | 60 | 2 | 10 |

## Figures

![accuracy_vs_calls.png](accuracy_vs_calls.png)
![reuse_by_op_type.png](reuse_by_op_type.png)
![harm_breakdown.png](harm_breakdown.png)
