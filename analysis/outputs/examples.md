# PrepMem: verbatim examples for the case study and method figure

Source: `results/<run>/{none,prepmem}__order0.jsonl` (order seed 0). All question
text, gold/predicted answers, intents, function/args, SQL and reason strings below are copied from the JSONL
files. Sample column values come from the WTQ CSVs (`data/WikiTableQuestions/...`) and the
TabFact CSVs (`data_bundle/tabfact/all_csv/...`). The "merged groups" were recomputed by
running the stored function and args through `prepmem.functions` and `prepmem.memory.merged_groups` on the raw table.
The JSONL keeps only `n_merged_groups`, and that count matches each recomputation. TableBench tables are not available
locally (only a 54-line test stub), so no TableBench table values are shown.

"calls" = `llm_calls` per question. Roles: planner (P), programmer (Pr), executor_fix (F), analyzer (A), memory_judge (J).

---

## 1. Clean REUSE (exact key match, both questions right)

### 1a (recommended): WTQ, gemma4:12b, table `csv/204-csv/233.csv` (one table that also gives items 2 and 4)

Columns: `"#","Directed By","Written By","Original Air Date"`. Sample `Original Air Date` values:
`"September 14, 1997"`, `"September 28, 1997"`, `"October 5, 1997"`, `"October 12, 1997"`, `"October 26, 1997"`, `"November 2, 1997"`, `"November 9, 1997"`.

| pos | id | question | gold | pred (prepmem) | correct |
|---|---|---|---|---|---|
| 0 | nu-1486 | how many episodes aired before 1998? | `['10']` | `['10']` | True |
| 6 | nu-2616 | how many episodes aired before the one on november 9, 1997? | `['6']` | `['6']` | True |

Plan op (both, identical): `op_type: normalize`, `source_columns: ["Original Air Date"]`, `intent: "convert date string to YYYY-MM-DD format"`.
Function (built at pos 0, reused at pos 6): `format_datetime {"column": "Original Air Date", "out_format": "%Y-%m-%d"}`.

Memory decision at pos 6: `action: reuse`, `match_kind: exact`, `record_question_id: nu-1486`, reason:
`"exact key match; no merged groups"`.

SQL at pos 6: `SELECT COUNT(*) FROM t WHERE original_air_date < '1997-11-09'`. The reused normalized dates make this a plain string comparison.

Calls: nu-2616 none = 3 {P1, Pr1, A1}, 2562 prompt tokens. prepmem = 2 {P1, A1}, 1350 prompt tokens, so one programmer call is saved.
Whole table (8 questions): none 25 calls {P8, Pr7, F1, A9}, 20,269 prompt tokens. prepmem 22 calls {P8, Pr3, A8, J3}, 14,657 prompt tokens.
Accuracy is 6/8 in both conditions.

### 1b (shortest, same in both models): WTQ, table `csv/203-csv/286.csv` (Sydney–Hobart yachts)

Sample `LOA (Metres)` values: `"24.13"`, `"24.07"`, `"14.24"`, `"15.15"`, `"25.20"`.
- pos 0, nu-2349: "what yacht had the longest loa?" gold `['Nokia']`, pred `['Nokia']`, correct.
- pos 7, nu-3527: "which yacht had the least loa?" gold `['AFR Midnight Rambler']`, pred `['AFR Midnight Rambler']`, correct.

On **qwen3.5:9b** the intent string is identical in both plans: `"convert string with mixed separators to numeric float for comparison"`, giving
`to_numerical {"column": "LOA (Metres)", "mode": "first_number"}`. The decision at pos 7 is `reuse`/`exact`, reason `"exact key match; no merged groups"`.
nu-3527 drops from 3 calls to 2.

On **gemma4:12b** the two intents differ on the surface and still match exactly after `normalize_intent`:
- builder `"convert string to float"`
- reuser `"convert string to numeric"`
- both normalize to `"convert string to number"`

The decision is `reuse`/`exact`, record nu-2349, reason `"exact key match; no merged groups"`. This shows the synonym folding in the method.
Whole table: none 20 calls (Pr4), prepmem 18 calls (Pr2), accuracy 6/8 in both.

### 1c (TabFact alternative with an intuitive "±" value): TabFact, qwen3.5:9b, table `2-18156552-1.html.csv`

Sample `redshift (km / s )` values: `1184 ± 6`, `1100 ± 24`, `1014 ± 9`, `1228 ± 6`.
- pos 0: `#2` "ngc 2082 redshift faster than ngc 1705 by 551 kilometers per second plus or minus 6 kilometers per second" (gold true, pred true) builds `custom_code {"column": "redshift (km / s )", "code": "x.split('±')[0].strip()"}`. Intent: `"extract numeric value from 'value ± error'"`.
- pos 1: `#1` "ngc 1705 has the smallest redshift at 633 kilometers per second plus or minus 6 kilometers per second" (true/true) reuses it, `exact`, `"exact key match; no merged groups"`. Calls 2 instead of 3.
- pos 5: `#7` (false/false) reuses it the same way.

---

## 2. SEMANTIC and JUDGE-confirmed reuse (different intent strings)

### 2a SEMANTIC (cosine at or above tau_high = 0.90): WTQ, gemma4:12b, table `csv/203-csv/329.csv`

Sample `Year` values: `"1977–1978"`, `"1982–1985"`, `"1985–1986"`, `"1986–1988"`, ..., `"2013–"`.
- pos 0, nu-1089: "which kit manufacturer came next after umbro?" gold `['Henson']`, pred `['Henson']`.
  - intent `"convert range to start year integer"`
  - builds `to_numerical {"column": "Year", "mode": "first_number"}`
- pos 1, nu-1804: "last year to not have a back sponsor?" gold `['2008']`, pred `['2008']`.
  - intent `"convert range to start year"`
  - decision `reuse`, `match_kind: semantic`, similarity 0.9674
  - reason `"cosine 0.967 >= tau_high; no merged groups"`

Calls for nu-1804: none 3 (P1, Pr1, A1), prepmem 2 (P1, A1).

### 2b JUDGE-confirmed (cosine between 0.75 and 0.90, judge said same): same table as 1a (WTQ, gemma4:12b, `csv/204-csv/233.csv`)

- pos 1, nu-1694: "who directed the first episode?" (gold `['Frank W. Smith']`, correct) built intent `"convert date string to date object"`, which became `format_datetime {"column": "Original Air Date", "out_format": "%Y-%m-%d"}`.
- pos 7, nu-4049: "neil mckay wrote the episode on november 16. who wrote the previous one?" gold `['Fran Carroll']`, pred `['Fran Carroll']`, correct.
  - new intent `"convert date string to standard date format"`
  - `record_intent: "convert date string to date object"` (record nu-1694)
  - `match_kind: judge`, similarity 0.8623
  - reason `"cosine 0.862 in judge band; judge said same; no merged groups"`
  - calls: none 3 {P1, Pr1, A1}, prepmem 3 {P1, J1, A1}. The judge call replaces the programmer call, so the call count does not change, but prompt tokens fall from 2593 to 1548.
  - SQL: `SELECT written_by FROM t WHERE original_air_date < '1997-11-16' ORDER BY original_air_date DESC LIMIT 1`

Prompt of the same-operation judge (`memory.py`, `judge_same_operation`, excerpt):
```
Column(s): {op.source_columns}
Operation type: {op.op_type}
Stored operation intent: {rec.intent!r} (implemented as {rec.function} with args {...})
New operation intent: {op.intent!r}
New question: {question!r}
Would the stored operation produce exactly the column the new operation needs? Return {"same_operation": true} or {"same_operation": false}.
```

---

## 3. CONFLICT_REBUILD

### 3a (recommended, most intuitive: a lost sign): TabFact, gemma4:12b, table `2-17807292-5.html.csv` (golf leaderboard)

Columns `place#player#country#score#to par`. `to par` values: `- 2`, `- 1`, `- 1`, `+ 1`, `+ 1`, `+ 1`, `+ 2`, `+ 2`, `+ 3`, ...

- pos 0, `2-17807292-5.html.csv#9` ("camilo villegas from columbia and david toms from the united states tied for eighth place with + 4 to par", gold false, correct) built:
  - op `normalize ['to par']`, intent `"extract number"`
  - `to_numerical {"column": "to par", "mode": "first_number"}`, `n_merged_groups` 2
  - Recomputed merged groups: **`['+ 1', '- 1'] -> '1'`** and **`['+ 2', '- 2'] -> '2'`**. The sign is lost.
- pos 3, `2-17807292-5.html.csv#2`: "j b holmes from the united states and henrik stenson from sweden tied for second place with - 1 to par"
  - gold `['true']`, pred `['true']`, correct
  - decision `conflict_rebuild`, `match_kind: exact`, record `#9`
  - reason: `"exact key match but conflict: rule_a: raw value '- 1' (-> '1') appears in question"`
- pos 7, `2-17807292-5.html.csv#7`: "jb holmes from the united states and henrik stenson from sweden tied for third place with + 1 to par"
  - gold `['false']`, pred `['true']`, **wrong** (also wrong in `none`)
  - decision `conflict_rebuild`/`exact`, record `#2`
  - reason: `"exact key match but conflict: rule_a: raw value '+ 1' (-> '1') appears in question"`

Caveat for the paper: in both rebuilds the programmer received the feedback "Do not merge raw values that the question needs to distinguish; reason: ...". It still chose the same lossy `to_numerical first_number` again (n_merged_groups 2).
The SQL then uses `to_par = 1`, which matches j b holmes's "- 1", so pos 7 stays wrong. The conflict detector worked, but the rebuild did not repair the step.
Each rebuild cost 1 programmer call (3 calls, the same as `none`).

### 3b (qualifier in parentheses): TabFact, qwen3.5:9b, table `2-167235-8.html.csv` (Albanian prime ministers)

`name` values: `fatos nano (1st time)`, `ylli bufi`, ..., `fatos nano (2nd time)`, `pandeli majko (1st time)`, `pandeli majko (2nd time)`, `fatos nano (3rd time)`.

- pos 3, `#6` (gold false, correct) built:
  - intent `"standardize name casing and handle variations like 'ylli bufi' vs 'Ylli Bufi'"`
  - `custom_code {"column": "name", "code": "\" \".join(x.split()[:2]).title()"}`, n_merged_groups 2
  - Recomputed merged groups: **`['fatos nano (1st time)', 'fatos nano (2nd time)', 'fatos nano (3rd time)'] -> 'Fatos Nano'`** and **`['pandeli majko (1st time)', 'pandeli majko (2nd time)'] -> 'Pandeli Majko'`**.
- pos 4, `#1`: "ilir meta , bashkim fino , ylli bufi and pandeli majko (1st time) were all members of the socialist party of albania political party"
  - gold `['true']`, pred `['false']`, wrong (also wrong in `none`, where the step and SQL are effectively the same)
  - new intent `"standardize name casing and handle variations for matching"`
  - decision `conflict_rebuild`, `match_kind: judge`, sim 0.824
  - reason: `"cosine 0.824 in judge band; judge said same; conflict: rule_a: question token(s) ['1st', 'time'] appear in raw value 'fatos nano (1st time)' but not in its output 'Fatos Nano'"`
  - rebuilt step: `custom_code {"column": "name", "code": "x.strip() if x else ''"}` (0 merged groups)
  - The answer is still wrong, because the analyzer's SQL `... LOWER(name) IN ('ilir meta', 'bashkim fino', 'ylli bufi', 'pandeli majko')` drops "(1st time)".

### 3c (units/text, rule (a) is conservative): WTQ, gemma4:12b, table `csv/203-csv/785.csv` (Tamera Mowry filmography)

- pos 2, nu-2262 "which tv show has the most episodes?" (correct) built:
  - intent `"extract number from string"`
  - `to_numerical {"column": "Notes", "mode": "first_number"}`
  - Recomputed merged groups: `['', 'Co-host', 'Episode: "Drugs Are Bad"', 'Executive producer', 'Host'] -> ''` and `['3 episodes', "Season 3 Episode 24 'To Tell the Truth'", 'Voice\n3 episodes'] -> '3'`
- Three later questions rebuild:
  - nu-1797 (wrong): `"exact key match but conflict: rule_a: question token(s) ['episode'] appear in raw value 'Episode: \"Drugs Are Bad\"' but not in its output ''"`
  - nu-3293 (wrong): `"... rule_a: question token(s) ['episodes'] appear in raw value '3 episodes' but not in its output '3'"`
  - nu-3776 "what show was she in that she had the most episodes?" gold `['Sister, Sister']`, correct: same reason as nu-3293
  - Each rebuild re-created the identical function. The word "episodes" is a unit, not a distinction, so these are false-positive conflicts and cost 3 extra programmer calls.

### 3d (the only memory-caused HARM; judge false positive): TabFact, qwen3.5:9b, `2-17231086-6.html.csv#2` (see 5)

Values: `71 + 64 + 73 + 70 = 278`, `70 + 71 + 68 + 72 = 281`, `67 + 70 + 69 + 75 = 281`, ...
- The stored step (from `#7`) was `custom_code {"column": "score", "code": "int(re.search(r'=\\s*(\\d+)', x).group(1))"}`. It merged rows that have equal totals, for example `['67 + 70 + 69 + 75 = 281', '70 + 71 + 68 + 72 = 281'] -> '281'`, which is harmless.
- The judge flagged it anyway. Reason (verbatim): `"exact key match but conflict: rule_b: judge says distinction needed: The question asks for the 'average score', which requires calculating (Sum of all scores) / (Count of players). The cached step merges multiple raw values with the same total into a single output entry, effectively losing the count of how many players achieved each specific score. Without distinguishing these raw values to retrieve their counts, it is impossible to accurately calculate the weighted average or verify if the stated average of 281 is correct."`
- The rebuild produced `to_numerical {"column": "score", "mode": "first_number"}`, which returns the first-round score (71, 70, 67, ...). The statement "the average score for players from japan is 281" (gold true) became `false`. `none` was right.
- Cost: 5 calls {P1, J2, Pr1, A1} against 3 in `none`.

---

## 4. JUDGE-REJECTED (cosine in [0.75, 0.90), judge said different, built anyway)

Recommended case, same table as 1a and 2b (WTQ, gemma4:12b, `csv/204-csv/233.csv`):
- pos 1, nu-1694: "who directed the first episode?" (gold `['Frank W. Smith']`, correct in both conditions).
- New intent `"convert date string to date object"`. The only record at that point is nu-1486's `"convert date string to YYYY-MM-DD format"` (implemented as `format_datetime {"column": "Original Air Date", "out_format": "%Y-%m-%d"}`).
- Decision: `action: build`, similarity 0.7822, reason `"cosine 0.782 in judge band; judge said different"`.
- The programmer then built **exactly the same** `format_datetime {"column": "Original Air Date", "out_format": "%Y-%m-%d"}`. The judge call was pure overhead: calls are 4 {P1, J1, Pr1, A1} against 3 in `none`.
- The new record was then reused by nu-4273 and nu-4049 (see 2b).

Second case, TabFact, gemma4:12b, `2-17807292-5.html.csv#8` (pos 4): intent `"extract integer from string"` against the stored `"extract number"` on `to par`.
Reason `"cosine 0.819 in judge band; judge said different"`; the build again gave `to_numerical {"column": "to par", "mode": "first_number"}` (5 calls against 4 in `none`).

Aggregate: there are 49 judge-rejected builds across the 6 prepmem runs (tabfact gemma 12, tabfact qwen 11, tablebench gemma 5, tablebench qwen 6, wtq gemma 6, wtq qwen 9).
In 25 of the 49, the rebuilt function+args were identical to a step already built earlier for the same (table, op_type, source columns). In those cases the judge was too strict, and the overhead was one judge call plus one programmer call.

---

## 5. All discordant pairs (none vs prepmem), 6 runs: 17 in total

Columns: `plan_same` = identical plan JSON; `mem` = non-build memory decisions in the prepmem row.

**tabfact / gemma4:12b**: none. **wtq / qwen3.5:9b**: none.

**tabfact / qwen3.5:9b** (1 HARM):
- HARM `2-17231086-6.html.csv#2`: memory is involved and the plan is identical. A false-positive conflict (judge rule_b) forced a rebuild, and the rebuild picked the lossy `to_numerical first_number` (first-round score) instead of the stored `=\s*(\d+)` total. Result: "false" instead of the gold "true". This is the only harm that memory clearly caused (see 3d).

**tablebench / qwen3.5:9b** (1 HELP):
- HELP `cfc333f2e1854df6737ffb8535ee51e5` ("Which country had the highest percentage of orphans as a percentage of all children in 2001?", gold `['malawi (2001)']`): memory is involved and the plan is identical.
  - `conflict_rebuild` (semantic, cos 0.961): the stored step mapped `'botswana (2001)'` to the year.
  - The rebuild with feedback produced `x.split('(')[0].strip()`, and the SQL returned `['malawi']`, which the evaluator counted as correct.
  - `none` built a different code that produced `[]`.

**wtq / gemma4:12b** (3 HELP, 1 HARM; all four plans differ because the planner cache was not shared):
- HELP nu-4304 ("does st.thomas aquinas elementary have more or less grades than sheridan road elementary school?"): no memory. Different plans give a different derived `GradeCount` and SQL. This is non-determinism.
- HARM nu-208 ("what is the number of counties in saegertown, pennsylvania?"): no memory. The plan differs only in keep_columns. The analyzer wrote `name_of_place = 'Saegertown, Pennsylvania'` (empty result) where `none` wrote `'Saegertown'`. Non-determinism.
- HELP nu-3793 ("who was the kit manufacturer the most number of years?"): memory gave `conflict_rebuild` (judge), so there was no reuse. The plan differs: `none`'s derive step failed (empty function, ok False), while the prepmem rebuild produced working `custom_code`, and its SQL added `GROUP BY ... SUM(yearscount)`. The main cause is plan/programmer non-determinism; memory only forced a fresh build.
- HELP nu-627 ("are there more male or female senators?"): no memory. Different gender-heuristic `custom_code` and SQL literals. Non-determinism.

**tablebench / gemma4:12b** (6 HELP, 5 HARM): **none** involves a memory reuse or conflict. 10 of 11 have different plans (planner cache not shared).
- HARM `04cf2b8af2cc55d95cbf6e7103be20ae` (pos 0): the prepmem plan added a `to_numerical` normalize, and the SQL became `total * 1.2` where `none` had `total + federal*0.2`.
- HELP `3e5bae52d54ea5a02750c0f0bb794736` (pos 0): steps are the same. The analyzer listed more Asian countries in `IN (...)`.
- HELP `682533d22442892ff958f52e5523cead` (pos 0): the prepmem plan added `"remove percentage sign and convert to float"` on `success rate`, so the SQL orders by success_rate (`none` ordered by year).
- HARM `f8d592d15f1611f0aa015d7ee3d75a23` (pos 1): different plan. The prepmem SQL returns a share value (`0.3279...`) instead of the country.
- HARM `6237bbbb18e2f1614656f1730f37f02a` (pos 0): the prepmem plan kept only `Total`, and the SQL computed a number instead of the aircraft type.
- HARM `cf78a80569325500f2aa429285c98f5e` (pos 1): the plans differ only in keep_columns order. The analyzer used `COUNT(DISTINCT series)` (10) against `COUNT(*)` (12, gold).
- HELP `eae1a64ad02ae9914eb8a1342a67b276` (pos 0): **plan and steps are identical** and only the analyzer SQL differs (`obama > 60.0` against `obama > 0.6 * total`). This is pure analyzer non-determinism from a cache miss across sessions.
- HELP `5f02d6b560d63b1cf6b30cd39d7a208c` (pos 0): `none`'s plan extracted the first digit from `score`, giving `'2'`. The prepmem plan kept the raw `'3 - 0'`.
- HARM `73195d923251e56c5bfb25f8d9f98cfd` (pos 0): `none` derived a cleaned country (`^\s*([^\(]+)`). The prepmem plan had no derive, so `country = 'greece'` gave the wrong peak.
- HELP `5fff0c0fb4be0e28ec40c3b1dcbcd84b` (pos 0): the prepmem plan derived the sum of the two count columns, and `none` counted rows.
- HELP `c8a0829ce6f11dd2af255ba6d1e54552` (pos 0): different extract regex on `country`, with the same SQL.

Bottom line: 2 of 17 discordant pairs involve a memory decision that changed the program on an identical plan (1 harm in tabfact/qwen, 1 help in tablebench/qwen). In both, the change came from a conflict_rebuild, not from a reuse.
1 more (wtq nu-3793) has a conflict_rebuild but also a different plan. The other 14 come from run-to-run planner/analyzer non-determinism (gemma wtq/tablebench, where the cache was not shared).
**No discordant pair is caused by a reused step.**

---

## 6. Typical failure modes of the small models (`none` runs)

### TabFact label distribution (`none`, n=200; gold has 101 true and 99 false)

| model | pred true | pred false | pred empty | gold true -> pred false | gold false -> pred true | empty |
|---|---|---|---|---|---|---|
| qwen3.5:9b | 73 | 119 | 8 | 43 | 18 | 8 (all SQL errors: 5 "no such column", 2 "unrecognized", 1 syntax) |
| gemma4:12b | 85 | 112 | 3 | 25 | 11 | 3 (all "no such column") |

Both models lean towards "false". Most errors are true statements judged false: 43 of 69 for qwen and 25 of 39 for gemma.
The likely cause is that the generated check `SELECT CASE WHEN ... THEN 1 ELSE 0 END` returns 0 whenever any literal or format does not match exactly. Example: qwen `1-18950570-2.html.csv#3`, "from 1965 - 1970 , there were 998000 deaths per year and 3330000 live births per year" (gold true, pred false).

### WTQ: categorization of 30 random wrong answers per model

Method: take the wrong `none` answers (qwen 123/200, gemma 89/200), shuffle them with `random.Random(0)`, take the first 30, and read the question, steps, SQL and prediction by hand. Each gets one primary label.

| category | qwen3.5:9b | gemma4:12b |
|---|---|---|
| A. wrong SQL logic / misread question (counts rows instead of a duration, "top five" taken as alphabetical, adds the Total row, off-by-one) | 16 | 13 |
| B. wrong column or literal grounding (value-case/spelling mismatch, multi-value cell compared with `=`, wrong column) | 6 | 7 |
| C. missing, failed or lossy prep step (raw text compared or CAST numerically, step ok=False, lossy extract) | 8 | 5 |
| D. SQL execution error | 0 | 2 |
| E. answer formatting / over-listing (right content, wrong shape) | 0 | 3 |

Empty predictions among all wrong WTQ answers: qwen 35/123, gemma 21/89. SQL errors: 4 and 3.

Illustrative items (verbatim):
- A: qwen nu-1208 "how long did psu technology group serve as back of shirt sponsor?" gold `['2 years']`, pred `['1']`. SQL: `SELECT COUNT(*) FROM t WHERE LOWER(back_of_shirt_sponsor) LIKE '%psu technology group%'`.
- A: gemma and qwen nu-967 "what are the names of the top five yachts, arranged in alphabetical order?" SQL: `SELECT yacht FROM t ORDER BY yacht ASC LIMIT 5`.
- B: gemma nu-4253 "which gary newman disc was shaped like jet fighter? warriors or berserker?" SQL `... band = 'Gary Newman' ...` gives `[]`.
- B: gemma nu-405 "how many times is the cataraqui town centre listed as a destination?" SQL `destinations = 'Cataraqui Town Centre'` gives `['0']` (gold 6; the cells are multi-line).
- C: qwen nu-1258 "how many games did hati lose between january 2013 and december 2013?" SQL `date >= 'January 1, 2013' AND date <= 'December 31, 2013'` on raw dates gives `['0']` (gold 8).
- C: qwen nu-812 lossy prep `to_numerical {"column": "Result", "mode": "fraction"}` on `'0-3'`-style scores gives `['less']` (gold more).
- C: gemma nu-2827 `to_numerical {"column": "Date", "mode": "first_number"}` (keeps the day only) gives `[]`.
- D: gemma nu-365 `analyzer: OperationalError: near "Roses": syntax error` (bad quoting of `Guns N' Roses`).
- E: gemma nu-1603 "where does route 6 first stop?" pred `['Cataraqui Town Centre\nSt. Lawrence College']` (gold `['Cataraqui Town Centre']`).
- E: gemma nu-3299 pred `['NOR']` against gold `['Norway (NOR)']`.

### TabFact / TableBench examples
- TabFact qwen `2-13041602-7.html.csv#6` "in 2005 the milwaukee brewers played the astros after the padres" (gold true, pred false). The year was extracted, but the SQL ignores order: always-false bias from an over-strict check.
- TableBench: 13 (qwen) and 11 (gemma) wrong answers have a gold value with `%`. Typical patterns:
  - **Right value, unrounded, no %**: gemma `5eb7d24afce65f474b46fe270f680c2e` "What is the average percentage increase in total mintage from one year to the next for the coins with an issue price of $34.95?" gold `['-12.45%.']`, pred `['-12.4523714788']`.
  - **Fraction instead of percent, per row instead of averaged**: gemma `778d5867ab2d923842d759b0fafccd12` gold `['36.22%.']`, pred `['0.1363636364', '-0.2173913043', ...]`.
  - **Multi-part answer, only one part returned**: gemma `158a8706e601b768ff8c590bc09bb9ed` gold `['1965, 0.80%']`, pred `['0.8']`.
  - **Wrong ratio**: qwen `1fec869ba7e574c14ff02cefcb4b3f83` gold `['18.87%']`, pred `['1.6666666667']`.

---

## 7. Prompt and reply excerpts

Planner system prompt (`prepmem/agents/prompts.py`, `PLANNER_SYSTEM`, excerpt):
```
You are a data-preparation planner for table question answering. Before a question is answered with SQL over a table, the table may need preparation. Plan it with Chain-of-Clauses:
1. Write an SQL-like analysis sketch that would answer the question over the table. In the sketch you may use f(...) for a value that must first be derived from existing columns.
2. Turn the clauses of the sketch into logical operations:
   - "derive": create a NEW column from existing column(s) (e.g. extract the country code from "Alejandro Valverde (ESP)"). output_column = a new short name.
   - "normalize": convert ONE column's format/type in place (e.g. "1-1/8" -> 1.125, mixed date formats -> one format, "\"2*\"" -> 2). output_column = its source column.
   - "filter": keep only the columns the final SQL needs. Exactly one filter, always LAST. ...
Rules:
- Only plan derive/normalize when the column's values actually need it to answer THIS question ...
Reply with ONLY a JSON object:
{"sketch": "...", "operations": [{"op_type": "...", "source_columns": ["..."], "intent": "...", "output_column": "..." or null, "keep_columns": ["..."]}]}
```

Real planner reply: qwen3.5:9b, WTQ nu-2349 "what yacht had the longest loa?". This is the raw text from `llm_cache.sqlite`; whitespace is compacted, the content is unchanged.
```json
{"sketch": "SELECT Yacht FROM t ORDER BY CAST(REPLACE(REPLACE(LOA (Metres), '.', ''), ':', '') AS FLOAT) DESC LIMIT 1",
 "operations": [
  {"op_type": "normalize", "source_columns": ["LOA (Metres)"],
   "intent": "convert string with mixed separators to numeric float for comparison", "output_column": null, "keep_columns": []},
  {"op_type": "filter", "source_columns": [], "intent": "keep columns needed by the query", "output_column": null, "keep_columns": ["Yacht"]}]}
```

Programmer reply for that op (raw cache text, 1061 prompt / 29 completion tokens):
```json
{"function": "to_numerical", "args": {"column": "LOA (Metres)", "mode": "first_number"}}
```

Memory judge (rule b) reply, raw cache text (qwen, WTQ nu-1942, which reused nu-1442's year extraction):
```json
{"needs_distinction": false, "reason": "The question asks for the 'only year' the Michigan Wolverines won the NCAA men's ice hockey tournament. The cached step extracts years from dates to filter for 1964. Since the answer is a single year (1964), distinguishing between specific dates within that year (e.g., Feb 1 vs Feb 2) is not necessary to determine the winning year. Merging them into '1964' preserves the information needed to answer the question."}
```
This answer was wrong: pred `['1963', ...]`, gold `['1964']`. It is a cautionary example. The analyzer SQL was `SELECT CAST(date AS INTEGER) FROM t WHERE date = 1963`.

---

## 8. What gets reused (all 6 prepmem runs)

Reused steps in total: 145 (normalize 134, derive 11).
By run: tabfact qwen 43, wtq gemma 40, tabfact gemma 25, tablebench gemma 14, wtq qwen 14, tablebench qwen 9.

Functions reused: `to_numerical` 83, `format_datetime` 23, `custom_code` 19, `extract` 17, `clean_string` 2, `calculate` 1.

Top normalized intents (`normalize_intent`) among reused steps:
1. remove commas and convert to number (24)
2. extract number from string (18)
3. extract total score from parentheses (9)
4. format date as %y %m %d (7)
5. convert string to number (6)
6. extract number from string with commas (6)
7. extract country code in parentheses (5)
8. extract total score from format x y z (4)
9. remove spaces from number (3)
10. extract number from string like 13000 (3); also tied: convert to standard date format (3)

Top source columns among reused steps:
- `home team score` 10, `away team score` 8 (AFL scores like `x.y (z)`)
- `date` 7, `Date` 7
- `1940/41` 6, `1941/42` 5 (WTQ comma numbers)
- `Name` 5
- `redshift (km / s )` 4, `deaths per year` 4, `goals` 4, `crowd` 4, `us viewers (million)` 4

Reused steps are mostly number and date normalizations; reused derives are rare (11).
