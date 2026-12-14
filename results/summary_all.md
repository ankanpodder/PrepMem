# PrepMem: all runs

Cells: accuracy (mean logical LLM calls per question). Main order seed only. `none` = AutoPrep-style baseline without memory; `prepmem` = with memory.

| model | condition | wtq | tabfact | tablebench |
|---|---|---|---|---|
| qwen3.5:9b | none | 38.5% (2.55) n=200 | 65.5% (2.90) n=200 | 51.6% (2.60) n=492 |
| qwen3.5:9b | prepmem | 38.5% (2.56) n=200 | 65.0% (2.83) n=200 | 51.8% (2.60) n=492 |
| gemma4:12b | none | 55.5% (2.88) n=200 | 80.5% (2.59) n=200 | 64.4% (2.79) n=492 |
| gemma4:12b | prepmem | 56.5% (2.75) n=200 | 80.5% (2.60) n=200 | 64.6% (2.81) n=492 |

## Memory conditions vs `none`

Reuse rate = reused / planned derive+normalize steps. Calls saved = 1 - calls / calls(none). Harm = right in none, wrong here; help = reverse (paired, same questions).

| model | condition | dataset | reuse rate | calls saved | harm | help | net acc change | McNemar p |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b | prepmem | wtq | 16.9% | -0.2% | 0 | 0 | +0.0 pts | 1.000 |
| qwen3.5:9b | prepmem | tabfact | 28.9% | 2.2% | 1 | 0 | -0.5 pts | 1.000 |
| qwen3.5:9b | prepmem | tablebench | 3.6% | 0.0% | 0 | 1 | +0.2 pts | 1.000 |
| gemma4:12b | prepmem | wtq | 27.6% | 4.5% | 1 | 3 | +1.0 pts | 0.625 |
| gemma4:12b | prepmem | tabfact | 24.8% | -0.6% | 0 | 0 | +0.0 pts | 1.000 |
| gemma4:12b | prepmem | tablebench | 3.8% | -0.7% | 5 | 6 | +0.2 pts | 1.000 |

## Reference: numbers reported in the AutoPrep paper

Quoted from the paper (larger models, full test sets); not re-run here, so they are not directly comparable with the sampled runs above.

| model | wtq | tabfact | tablebench | source |
|---|---|---|---|---|
| DeepSeek-V2.5 | 66.09% | 87.85% | 50.10% | AutoPrep paper, Table 3 (NL2SQL + AutoPrep); AutoPrep paper, Table 5 |
| GPT-3.5 | 64.75% | 84.19% | - | AutoPrep paper, Table 3 (NL2SQL + AutoPrep) |
| Llama-3.1-70B | 63.72% | 85.72% | - | AutoPrep paper, Table 3 (NL2SQL + AutoPrep) |
| Qwen2.5-72B | 68.72% | 85.33% | - | AutoPrep paper, Table 3 (NL2SQL + AutoPrep) |
