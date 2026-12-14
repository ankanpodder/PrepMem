# Figures for the PrepMem paper

All figures come from `python3 make_figures.py`. The script reads only the raw per-question logs `in/r1/results/<dataset>__<model>/{none,prepmem}__order0.jsonl`; fig_qpt is the one exception and uses the fixed full-dataset histograms. It writes the vector PDFs listed below, plus `figure_numbers.json`, which holds every number plotted. Terms used throughout:
- "Prep-stage calls" = programmer + executor_fix LLM calls.
- "none" = the AutoPrep-style baseline without memory.
- Qwen = Qwen3.5-9B, Gemma = Gemma-4-12B.
- A dagger (†) marks a run where the none and PrepMem runs did not share the planner cache, so some plans differ. This is detected from the data: WikiTQ/Gemma has 30/200 differing plans and TableBench/Gemma has 101/492. Paired differences in those two runs therefore also include LLM run-to-run variation. Captions should define the dagger.

## fig_accuracy.pdf (single column, 3.5 in)
Grouped bars showing accuracy (%) for none (gray) and PrepMem (blue). The x-axis is grouped by dataset (WikiTQ, TabFact, TableBench), with one bar pair per model, and each bar has its value printed on top. The values (none → PrepMem) are:

| Dataset | Qwen | Gemma |
|---|---|---|
| WikiTQ | 38.5 → 38.5 | 55.5 → 56.5 |
| TabFact | 65.5 → 65.0 | 80.5 → 80.5 |
| TableBench | 51.6 → 51.8 | 64.4 → 64.6 |

All changes are within ±1.0 point, so memory leaves accuracy essentially unchanged. The sample sizes are n=200 for WikiTQ and TabFact and n=492 for TableBench.

## fig_calls_breakdown.pdf (double column, 7.16 in)
Stacked bars of mean LLM calls per question, split by role. There are 12 bars: none and PrepMem for each of the 6 runs. The stack order from the bottom is planner (dark gray, "fixed"), analyzer (light gray, "fixed"), prep (programmer+fix, blue) and memory judge (orange, PrepMem only). A dashed line at 2.0 calls/question marks the fixed planner+analyzer floor. The measured values are planner 1.00–1.005 and analyzer 1.03–1.10, which memory cannot reduce.

Totals (none → PrepMem):

| Run | Total calls/q |
|---|---|
| WikiTQ/Qwen | 2.55 → 2.56 |
| WikiTQ/Gemma† | 2.89 → 2.76 |
| TabFact/Qwen | 2.90 → 2.83 |
| TabFact/Gemma | 2.59 → 2.60 |
| TableBench/Qwen | 2.60 → 2.60 |
| TableBench/Gemma† | 2.79 → 2.81 |

Prep calls per question (none → PrepMem), with the judge overhead per question:

| Run | Prep calls/q | Judge calls/q |
|---|---|---|
| WikiTQ/Qwen | 0.485 → 0.41 | 0.08 |
| WikiTQ/Gemma | 0.85 → 0.625 | 0.10 |
| TabFact/Qwen | 0.79 → 0.575 | 0.15 |
| TabFact/Gemma | 0.535 → 0.41 | 0.14 |
| TableBench/Qwen | 0.541 → 0.522 | 0.02 |
| TableBench/Gemma | 0.762 → 0.762 | 0.018 |

The main message is that memory can only act on the top ~0.5–0.85 calls/q, which is roughly 20–30% of all calls.

## fig_prep_savings.pdf (single column)
For each run, this figure shows total prep-stage calls over the whole run: none (gray) next to PrepMem prep (blue), with the memory-judge calls stacked on top in orange. The bold label above each pair is the % change in prep-stage calls. The gray label in parentheses is the net % change once judge calls are counted. Totals are given as none → PrepMem + judge.

| Run | Calls | Prep change | Net with judge |
|---|---|---|---|
| WikiTQ/Qwen | 97 → 82+16 | −15% | +1% |
| WikiTQ/Gemma† | 170 → 125+20 | −26% | −15% |
| TabFact/Qwen | 158 → 115+30 | −27% | −8% |
| TabFact/Gemma | 107 → 82+28 | −23% | +3% |
| TableBench/Qwen | 266 → 257+10 | −3% | +0% (+0.4) |
| TableBench/Gemma† | 375 → 375+9 | 0% | +2% |

Exact prep changes are −15.5, −26.5, −27.2, −23.4, −3.4 and 0.0%. The main message is that prep-stage savings of 15–27% occur on the multi-question benchmarks, while the judge overhead consumes much of that saving. TableBench gets almost no saving.

## fig_position.pdf (single column, 2 stacked panels): pooled
Data are pooled over the four WikiTQ and TabFact runs (Qwen and Gemma): 4 runs × 25 tables, so 100 questions per position. The x-axis is the question's position within its table (1–8).

**Top panel:** total prep-stage calls per position for none (gray) and PrepMem prep (blue), with PrepMem memory-judge calls stacked in orange. The bold label above each pair is the % change in prep-stage calls, judge excluded. The pooled values are:

| Position | none prep | PrepMem prep | Judge | Prep change |
|---|---|---|---|---|
| 1 | 63 | 66 | 0 | +5%† |
| 2 | 55 | 41 | 6 | −25% |
| 3 | 75 | 66 | 11 | −12% |
| 4 | 74 | 61 | 9 | −18% |
| 5 | 69 | 44 | 11 | −36% |
| 6 | 66 | 44 | 17 | −33% |
| 7 | 69 | 42 | 17 | −39% |
| 8 | 61 | 40 | 23 | −34% |

The net change with the judge included is +4.8, −14.5, +2.7, −5.4, −20.3, −7.6, −14.5 and +3.3% for positions 1–8.

**Bottom panel:** the pooled PrepMem reuse rate, i.e., the % of derive/normalize steps served from memory (green bars). For positions 1–8, reused/steps is 0/62, 11/50, 9/63, 10/62, 25/63, 20/61, 25/60 and 22/57. That gives reuse rates of 0, 22, 14, 16, 40, 33, 42 and 39%.

The main message is that savings grow with position. Prep calls drop by 12–25% at positions 2–4 and by 33–39% at positions 5–8, as reuse rises from about 15–22% to about 33–42%. Judge calls also grow with position (6 → 23), because later questions have more candidate records to check. They offset part of the saving, and at position 8 they cancel it (net +3%).

† Memory cannot act at position 1 (0% reuse, 0 judge calls). The 63 vs 66 difference there comes entirely from WikiTQ/Gemma (18 vs 21 prep calls), whose none and PrepMem runs did not share the planner cache, so their plans differ. In the other three runs, position-1 values are identical. This is LLM run-to-run non-determinism, not an effect of memory, and the caption should say so.

## fig_position_by_run.pdf (single column, 2×2): per-run version, superseded
This is the earlier per-run version, kept for the appendix or for reference. The columns are WikiTQ and TabFact. The top row shows mean prep calls per question for none (gray) and PrepMem (blue). The bottom row shows the PrepMem reuse rate (green). Solid lines with circles are Qwen, dashed lines with squares are Gemma, and each point is 25 questions, so the curves are noisy. Values are in `figure_numbers.json` under `position_by_run`. Examples: TabFact/Qwen prep per question is 0.68 → 0.40 by position 8, with reuse rising 25 → 55%; WikiTQ/Qwen reuse peaks at 73% at position 5.

## fig_reuse_decisions.pdf (single column)
One horizontal 100% stacked bar per run, showing how PrepMem decided on each planned derive/normalize step. Each step gets exactly one decision. n at the right is the number of decisions. Segments are labelled with % when they are at least 7%. The categories are:
- reuse (exact key), dark green
- reuse (semantic, cosine ≥ τ_high = 0.90), mid green
- reuse (judge-confirmed, cosine in [0.75, 0.90) and the judge said "same"), light green
- conflict rebuild (a candidate matched but a safety rule fired, so it was rebuilt), purple
- build (no candidate record), dark gray
- build (judge rejected or best cosine < τ_low), light gray

Counts are listed as exact/semantic/judge/conflict/no-cand/rejected:

| Run | Counts | n | Total reuse |
|---|---|---|---|
| WikiTQ/Qwen | 4/8/2/1/44/24 | 83 | 16.9% |
| WikiTQ/Gemma† | 33/2/5/6/74/25 | 145 | 27.6% |
| TabFact/Qwen | 30/7/6/10/70/26 | 149 | 28.9% |
| TabFact/Gemma | 21/0/4/10/52/14 | 101 | 24.8% |
| TableBench/Qwen | 5/2/2/2/224/12 | 247 | 3.6% |
| TableBench/Gemma† | 11/2/1/1/340/16 | 371 | 3.8% |

The main message is that on TableBench, 91–92% of decisions find no candidate at all, because the table was never seen before. Conflict rebuilds, where safety checks override a match, account for up to 10% of decisions on TabFact.

## fig_qpt.pdf (single column)
A question-weighted CDF of questions per table over the full evaluation sets. The x-axis is k, the number of questions on a table. The y-axis is the % of questions that sit on tables with ≤ k questions. The data come from the given full-dataset histograms, not from our samples.
- **WikiTQ test:** 4,344 questions on 421 tables, 10.3 q/table.
- **TabFact small test:** 2,024 questions on 298 tables, 6.8 q/table.
- **TableBench FC+NR:** 492 questions on 379 tables, 1.3 q/table.

The TableBench curve reaches 59% at k=1, meaning 59.1% of its questions are the only question on their table (annotated in the figure), and it reaches 100% by k=4. WikiTQ and TabFact barely leave 0 at k=1 (0.1% and 0.6%). TabFact jumps at k=10, where 96 tables have 10 questions each.

Useful companion number: the share of questions that have an earlier question on the same table, which is the upper bound on reuse opportunity, is 1 − tables/questions. It is 90.3% for WikiTQ, 85.3% for TabFact and 23.0% for TableBench.

## fig_tokens.pdf (single column)
Grouped horizontal bars showing the relative change (%) of PrepMem versus none, computed from run totals, for each run. The four metrics are total LLM calls (dark gray), prep-stage calls (blue), prompt tokens (light blue) and completion tokens (amber). A vertical zero line is drawn, and negative values mean savings. The values are total / prep / prompt / completion:

| Run | Total | Prep | Prompt | Completion |
|---|---|---|---|---|
| WikiTQ/Qwen | +0.2 | −15.5 | −3.3 | −0.2 |
| WikiTQ/Gemma† | −4.5 | −26.5 | −9.7 | −5.1 |
| TabFact/Qwen | −2.2 | −27.2 | −6.3 | +7.0 |
| TabFact/Gemma | +0.6 | −23.4 | −4.6 | −4.5 |
| TableBench/Qwen | 0.0 | −3.4 | −0.8 | −0.2 |
| TableBench/Gemma† | +0.7 | 0.0 | +1.1 | +6.9 |

The main message is that large prep-stage reductions shrink to −4.5…+0.7% in total calls and −9.7…+1.1% in prompt tokens. This is because planner, analyzer and judge calls are not reduced. Completion tokens can rise by about 7%. This is plausibly judge output, but that has not been verified per role.

---

# Merged figures for the 7-page IEEE version (new)

The script builds these three figures in addition to the old ones. Run `python3 make_figures.py --only new` to build just these three; the default (`--only all`) builds all 11 PDFs. They are drawn at their final print size, with no tight-bbox cropping, so they should be included at `width=\textwidth` / `\columnwidth` without scaling. All text is at least 7 pt, including the † marks, which are inline characters at label size. For grayscale printing, judge segments are hatched (////) and conflict-rebuild segments are back-hatched. In the legends, "none" is renamed **"no memory"** and PrepMem is renamed **"with memory"**. Their numbers are stored in `figure_numbers.json` under `fig_reuse`, `fig_cost` and `fig_acc`. Each is computed from the raw JSONL by the same helpers as the old figures, and every one matches the old keys (`qpt`, `reuse_decisions`, `position`, `calls_breakdown`, `prep_savings`, `tokens`, `accuracy`). `plans_differing` holds the counts behind the † marks.

## fig_reuse.pdf (figure*, 7.16 × 2.3 in)
- **(a) Questions per table:** the question-weighted CDF from fig_qpt over the full evaluation sets. The x-axis runs from 0 to 21 (ticks at 1, 5, 10, 15, 20), so every curve reaches 100%: WikiTQ at k=17 and TabFact at k=20. The datasets use neutral styles so they do not clash with the reuse and judge colors: WikiTQ is solid black with circles, TabFact dashed dark gray with squares, and TableBench dotted gray with triangles. Its legend sits at the top left, outside the axes, and reads "WikiTQ (10.3 q/table)", "TabFact (6.8)" and "TableBench (1.3)". The annotation "59% alone" marks that 59.1% of TableBench questions are the only question on their table.
- **(b) Memory decision per step:** 100% stacked horizontal bars, one per run, for the Derive/Normalize decisions. The colors are as in fig_reuse_decisions. Segments are labelled only when they are at least 10%, and n is printed at the right. The 6-category legend is in the top row. Total reuse is 16.9 (WikiTQ/Qwen), 27.6 (WikiTQ/Gemma†), 28.9 (TabFact/Qwen), 24.8 (TabFact/Gemma), 3.6 (TableBench/Qwen) and 3.8% (TableBench/Gemma†). On TableBench, 90.7 and 91.6% of decisions are "no candidate".
- **(c) By question position:** pooled over the 4 WikiTQ and TabFact runs, which gives 100 questions per position.
  - The top sub-panel shows prep-stage calls for no memory (gray) and with memory (blue), with the judge stacked in orange. Labels give the prep change: +5%†, −25, −12, −18, −36, −33, −39 and −34%.
  - The bottom sub-panel shows the share of steps reused: 0, 22, 14, 16, 40, 33, 42 and 39%.
  - The legend (no memory, with memory, judge, reused) is at the top right.
  - Caption must say that the position-1 +5%† comes from WikiTQ/Gemma† run-to-run variation.

## fig_cost.pdf (figure*, 7.16 × 2.3 in)
- **(a) LLM calls per question by role:** stacked bars for planner, analyzer, prep stage (programmer + executor_fix) and memory judge. Each run has a no-memory and a with-memory bar, marked "no" and "with" inside the bar base. The dashed line marks the fixed cost of 2 calls (planner + analyzer), and totals are printed on top: 2.55→2.56, 2.89→2.76, 2.90→2.83, 2.59→2.60, 2.60→2.60 and 2.79→2.81. Under each pair are two labels: the bold prep-stage change, and in gray the net change including judge calls, computed as (prep_mem + judge − prep_none)/prep_none. Values per run:

| Run | prep | net |
|---|---|---|
| WikiTQ/Qwen | −15% | +1% |
| WikiTQ/Gemma† | −26% | −15% |
| TabFact/Qwen | −27% | −8% |
| TabFact/Gemma | −23% | +3% |
| TableBench/Qwen | −3% | 0% (+0.4) |
| TableBench/Gemma† | 0% | +2% |

  Labels are rounded from the unrounded ratios, so WikiTQ/Qwen −15.46% shows as −15, not −16.
- **(b) End-to-end change (%):** horizontal grouped bars for the change with memory versus without, from run totals. The metrics are total calls (dark gray), prompt tokens (light blue) and completion tokens (amber). The prep bar is dropped. A zero line is drawn. The values are printed as a 3-column table to the right of the bars, because 7-pt labels next to 18 thin bars would overlap. Values (calls / prompt / compl.):
  - WikiTQ/Qwen: +0.2 / −3.3 / −0.2
  - WikiTQ/Gemma†: −4.5 / −9.7 / −5.1
  - TabFact/Qwen: −2.2 / −6.3 / +7.0
  - TabFact/Gemma: +0.6 / −4.6 / −4.5
  - TableBench/Qwen: 0.0 / −0.8 / −0.2
  - TableBench/Gemma†: +0.7 / +1.1 / +6.9

## fig_acc.pdf (single column, 3.5 × 2.1 in)
Grouped bars of accuracy (%) per dataset, in the order Qwen no memory, Qwen with memory, Gemma no memory, Gemma with memory. Gray means no memory and blue means with memory. Gemma bars are hatched (////). Values are printed rotated in white inside the top of each bar, on a solid patch so that hatching does not cross the digits. This keeps them clear of the reference bands. The y-axis runs from 0 to 100.

| Dataset | Qwen (no → with) | Gemma (no → with) |
|---|---|---|
| WikiTQ | 38.5 → 38.5 | 55.5 → 56.5 |
| TabFact | 65.5 → 65.0 | 80.5 → 80.5 |
| TableBench | 51.6 → 51.8 | 64.4 → 64.6 |

A light-gray band behind each dataset group shows the range the AutoPrep paper reports for large models with NL2SQL + AutoPrep: WikiTQ 63.72–68.72 and TabFact 84.19–87.85. TableBench has a single value, 50.10, so it is drawn as a thin gray line behind the bars, visible at both ends of the group and in the gaps. The bands are also drawn behind the bars. The legend labels this once as "AutoPrep paper (large models)". These reference values are constants in `AUTOPREP_RANGE` in the script and are not computed from our data. Read against the bands, Gemma with memory is 3.7–7.3 points below the band on TabFact and 7.2–12.2 points below it on WikiTQ. On TableBench, both models are above the 50.10 line.
