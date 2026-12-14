"""Integration: dataset-aware run_experiment, mock responder (verify), run_matrix, compare_runs."""
import json
import os
import shutil
import sys

import pytest

from prepmem.compare import compare_runs, find_run_dirs, read_paper_reference
from prepmem.config import Config
from prepmem.datasets import TabFactDataset
from prepmem.experiment import (Components, get_dataset_for, jsonl_path, mock_responder,
                                resolve_sample_sizes, run_experiment)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIXTURE = os.path.join(HERE, "fixtures", "tablebench_sample.jsonl")
BUNDLE = os.path.join(REPO, "data_bundle")
WTQ = os.environ.get("WTQ_ROOT", "/home/claude/feas/data/wtq/WikiTableQuestions")
has_bundle = pytest.mark.skipif(not TabFactDataset(BUNDLE).available(),
                                reason="TabFact bundle not available")
has_wtq = pytest.mark.skipif(not os.path.isdir(os.path.join(WTQ, "csv")),
                             reason="WTQ data not available")

sys.path.insert(0, os.path.join(REPO, "scripts"))
import run_matrix  # noqa: E402


def _read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    os.makedirs(root / "tablebench")
    shutil.copy(FIXTURE, root / "tablebench" / "TableBench.jsonl")
    if TabFactDataset(BUNDLE).available():
        shutil.copytree(os.path.join(BUNDLE, "tabfact"), root / "tabfact")
    if os.path.isdir(os.path.join(WTQ, "csv")):
        os.symlink(WTQ, root / "WikiTableQuestions")
    return str(root)


def test_mock_responder_verify_and_qa():
    verify = [{"role": "system", "content": "The input is a STATEMENT about table"},
              {"role": "user", "content": "Statement: x"}]
    assert json.loads(mock_responder(verify, "analyzer")) == {"sql": "SELECT 1"}
    qa = [{"role": "user", "content": "(sql_name | original name | type)\n  col_a | A | TEXT\n"
                                      "Question: q"}]
    assert json.loads(mock_responder(qa, "analyzer"))["sql"] == 'SELECT "col_a" FROM t LIMIT 1'


def test_components_task():
    from prepmem.llm import CallTracker, MockLLM
    c = Components(MockLLM(mock_responder), CallTracker(), task="verify")
    assert c.planner.task == "verify" and c.analyzer.task == "verify"
    assert Components(MockLLM(mock_responder), CallTracker()).analyzer.task == "qa"


def test_resolve_sample_sizes_and_wtq_override(tmp_path):
    cfg = Config(dataset="tablebench", data_root=str(tmp_path), q_per_table=3)
    ds = get_dataset_for(cfg)
    assert resolve_sample_sizes(cfg, ds) == {"n_tables": 1000, "q_per_table": 3, "min_q": 1}
    w = get_dataset_for(Config(dataset="wtq", data_root="/d", wtq_root="/explicit"))
    assert w.root == "/explicit"
    assert get_dataset_for(Config(dataset="wtq", data_root="/d")).root == os.path.join(
        "/d", "WikiTableQuestions")


def test_run_experiment_tablebench_mock(tmp_path, data_root):
    cfg = Config(backend="mock", embed_backend="hashing", dataset="tablebench",
                 data_root=data_root, results_dir=str(tmp_path / "res"),
                 conditions=["none", "prepmem"])
    run_experiment(cfg)
    assert cfg.run_name == "tablebench__qwen3.5-9b"
    rc = json.load(open(os.path.join(cfg.run_dir, "run_config.json")))
    for k, v in {"dataset": "tablebench", "model": "qwen3.5:9b", "think": False,
                 "num_predict": 2048, "n_tables": 1000, "q_per_table": 1000, "min_q": 1,
                 "task": "qa"}.items():
        assert rc[k] == v
    rows = _read(jsonl_path(cfg.run_dir, "prepmem", 0))
    assert len(rows) == 30 == rc["n_sample_questions"]


@has_bundle
def test_run_experiment_tabfact_mock_verify(tmp_path, data_root):
    cfg = Config(backend="mock", embed_backend="hashing", dataset="tabfact",
                 data_root=data_root, results_dir=str(tmp_path / "res"), n_tables=3,
                 q_per_table=2, conditions=["none", "prepmem"], model="gemma4:12b")
    run_experiment(cfg)
    assert cfg.run_name == "tabfact__gemma4-12b" and cfg.min_q == 8
    rows = _read(jsonl_path(cfg.run_dir, "none", 0))
    assert len(rows) == 6
    assert all(r["predicted"] == ["true"] for r in rows)  # mock verify SQL = SELECT 1
    assert all(r["correct"] == (r["gold"] == ["true"]) for r in rows)


def test_plan_runs_order_and_ablation():
    runs = run_matrix.plan_runs(["qwen3.5:9b", "gemma4:12b"], ["wtq", "tabfact"],
                                ["none", "prepmem"], ablation=True)
    assert [(m, d) for m, d, _ in runs] == [("qwen3.5:9b", "wtq"), ("qwen3.5:9b", "tabfact"),
                                           ("gemma4:12b", "wtq"), ("gemma4:12b", "tabfact")]
    assert runs[0][2] == ["none", "naive", "exact", "prepmem", "prepmem_noconflict"]
    assert all(c == ["none", "prepmem"] for _, _, c in runs[1:])


def test_run_matrix_mock_resume_and_compare(tmp_path, data_root, capsys):
    res = str(tmp_path / "res")
    args = ["--backend", "mock", "--embed-backend", "hashing", "--data-root", data_root,
            "--results-dir", res, "--n-tables", "2", "--q-per-table", "2",
            "--datasets", "tablebench", "--log-level", "WARNING"]
    assert run_matrix.main(args) == 0
    dirs = find_run_dirs(res)
    assert [os.path.basename(d) for d in dirs] == ["tablebench__gemma4-12b",
                                                  "tablebench__qwen3.5-9b"]
    sizes = {d: os.path.getsize(jsonl_path(d, "none", 0)) for d in dirs}
    assert os.path.exists(os.path.join(res, "summary_all.md"))
    assert os.path.exists(os.path.join(dirs[0], "report", "summary.md"))
    capsys.readouterr()
    run_matrix.main(args)  # resume: nothing new
    out = capsys.readouterr().out
    assert out.count("done: 0 new result lines") == 2
    assert sizes == {d: os.path.getsize(jsonl_path(d, "none", 0)) for d in dirs}
    report = open(os.path.join(dirs[1], "report", "summary.md")).read()
    assert "dataset tablebench, model qwen3.5:9b" in report


def test_compare_runs_with_paper_reference(tmp_path, data_root):
    res = str(tmp_path / "res")
    for model in ("qwen3.5:9b", "gemma4:12b"):
        run_experiment(Config(backend="mock", embed_backend="hashing", dataset="tablebench",
                              data_root=data_root, results_dir=res, model=model,
                              conditions=["none", "prepmem"]))
    ref = tmp_path / "ref.csv"
    ref.write_text("# fill from the paper\nmodel,dataset,accuracy,source\n"
                   "GPT-4 (paper),tablebench,55.5,Table 3\nX,wtq,,empty row ignored\n")
    assert len(read_paper_reference(str(ref))) == 1
    out = compare_runs(find_run_dirs(res), str(tmp_path / "s.md"), str(tmp_path / "s.csv"),
                       str(ref))
    md = open(out["md"]).read()
    lines = [l for l in md.splitlines() if l.startswith("| qwen3.5:9b (mock) |")]
    assert lines[0].startswith("| qwen3.5:9b (mock) | none |")
    assert "| GPT-4 (paper) | 55.5% | Table 3 |" in md
    assert len(out["records"]) == 4
    csv_text = open(out["csv"]).read()
    assert "paper_reported" in csv_text and csv_text.startswith("model,dataset,condition")
    # the repo's filled paper_reference.csv parses (comment line skipped): 8 Table-3 rows + 1 Table-5 row
    repo_refs = read_paper_reference(os.path.join(REPO, "paper_reference.csv"))
    assert len(repo_refs) == 9
    assert {r["dataset"] for r in repo_refs} == {"wtq", "tabfact", "tablebench"}
    assert all(float(r["accuracy"]) > 0 for r in repo_refs)


@has_wtq
def test_run_experiment_wtq_default_root(tmp_path, data_root):
    cfg = Config(backend="mock", embed_backend="hashing", dataset="wtq", data_root=data_root,
                 results_dir=str(tmp_path / "res"), n_tables=2, q_per_table=2,
                 conditions=["none"])
    run_experiment(cfg)
    assert cfg.run_name == "wtq__qwen3.5-9b" and cfg.min_q == 8
    assert len(_read(jsonl_path(cfg.run_dir, "none", 0))) == 4


def test_run_matrix_fails_fast_on_missing_dataset(tmp_path, data_root, capsys):
    """A missing dataset (e.g. TableBench download failed) is reported before any run starts."""
    os.remove(os.path.join(data_root, "tablebench", "TableBench.jsonl"))
    res = str(tmp_path / "res")
    args = ["--backend", "mock", "--embed-backend", "hashing", "--data-root", data_root,
            "--results-dir", res, "--n-tables", "1", "--q-per-table", "1",
            "--datasets", "tabfact,tablebench", "--log-level", "WARNING", "--skip-analysis"]
    assert run_matrix.main(args) == 2
    out = capsys.readouterr().out
    assert "tablebench" in out and "not available" in out
    assert not find_run_dirs(res) if os.path.isdir(res) else True
