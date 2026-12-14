# PrepMem data bundle

Pre-downloaded data so experiments can run without fetching every file again.
Copy it into a data root with

    python scripts/download_data.py --bundle data_bundle --data-root data

(or zip this folder, upload the zip to Colab/Kaggle and pass `--bundle <zip>`).
Datasets missing from the bundle are then downloaded.

## Contents

| path | source | notes |
|---|---|---|
| `tabfact/r1_training_all.json` | `collected_data/r1_training_all.json` | byte-identical to upstream |
| `tabfact/r2_training_all.json` | `collected_data/r2_training_all.json` | byte-identical to upstream |
| `tabfact/small_test_id.json` | `data/small_test_id.json` | 298 table files |
| `tabfact/all_csv/*.csv` | `data/all_csv/<file>` | only the 298 tables of the small test |

All from https://github.com/wenhuchen/Table-Fact-Checking (branch `master`), fetched
2026-12-07 through `https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/master/`.
Merged r1+r2 statements on the small-test tables: 2,024 (1,004 true / 1,020 false); every
table appears in exactly one of r1/r2, every statement's CSV is present. The CSVs are
`#`-delimited with a header row, contain no quote characters, and every row has the
header's width; a few tables have an empty first header cell (renamed `col` on load).

Not bundled (downloaded by `scripts/download_data.py`):

* **WikiTableQuestions** v1.0.2 compact (~155 MB unpacked) from the GitHub release
  `ppasupat/WikiTableQuestions` (`WikiTableQuestions-1.0.2-compact.zip`).
* **TableBench** `TableBench.jsonl` from the Hugging Face dataset
  `Multilingual-Multimodal-NLP/TableBench`. If the download fails, put the file by hand
  into `<data_root>/tablebench/TableBench.jsonl`.

## Licences

* **TabFact**: the upstream repository's `LICENSE` file is the **MIT License**
  (Copyright (c) 2019 wenhu chen); its README states no separate licence for the data.
  (The Hugging Face `tab_fact` dataset card lists CC BY 4.0; not checked here.) Tables
  come from Wikipedia (CC BY-SA). Cite Chen et al., "TabFact: A Large-scale Dataset for
  Table-based Fact Verification", ICLR 2020.
* **WikiTableQuestions**: CC BY-SA 4.0 (upstream `LICENSE`). Pasupat & Liang, ACL 2015.
* **TableBench**: data Apache-2.0, code MIT (upstream README badges). Wu et al.,
  "TableBench: A Comprehensive and Complex Benchmark for Table Question Answering",
  AAAI 2025. `tests/fixtures/tablebench_sample.jsonl` is a 54-line sample from the
  official repository's `eval_examples` (same licence).
