"""OllamaClient think/num_predict support (fake HTTP layer) + SPEC2 config fields."""
import json

import pytest

import prepmem.llm as llm_mod
from prepmem.config import Config, default_run_name, make_llm, model_slug
from prepmem.llm import CachedLLM, CallTracker, LLMError, OllamaClient, strip_think

MSGS = [{"role": "user", "content": "hi"}]


class FakeResp:
    def __init__(self, status=200, data=None, text=None):
        self.status_code = status
        self._data = data if data is not None else {}
        self.text = text if text is not None else json.dumps(self._data)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code} Error: {self.text}")


def ok(content="answer", thinking=None, p=11, c=7):
    msg = {"role": "assistant", "content": content}
    if thinking is not None:
        msg["thinking"] = thinking
    return FakeResp(200, {"message": msg, "prompt_eval_count": p, "eval_count": c})


@pytest.fixture
def fake_http(monkeypatch):
    """Scripted requests.post: returns queued responses, records payloads."""
    state = {"queue": [], "payloads": [], "urls": []}

    def post(url, json=None, timeout=None, **kw):
        state["urls"].append(url)
        state["payloads"].append(json)
        item = state["queue"].pop(0) if len(state["queue"]) > 1 else state["queue"][0]
        if isinstance(item, Exception):
            raise item
        return item(json) if callable(item) else item

    monkeypatch.setattr(llm_mod.requests, "post", post)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    return state


def test_payload_contents(fake_http):
    fake_http["queue"] = [ok()]
    c = OllamaClient(base_url="http://h:1/", model="qwen3.5:9b", temperature=0.0, seed=3,
                     num_ctx=4096)
    assert c.complete(MSGS).text == "answer"
    p = fake_http["payloads"][0]
    assert fake_http["urls"][0] == "http://h:1/api/chat"
    assert p["model"] == "qwen3.5:9b" and p["stream"] is False and p["messages"] == MSGS
    assert p["think"] is False  # default: reasoning disabled
    assert p["options"] == {"temperature": 0.0, "seed": 3, "num_ctx": 4096, "num_predict": 2048}


def test_payload_think_true_and_omitted(fake_http):
    fake_http["queue"] = [ok()]
    OllamaClient(model="gemma4:12b", think=True, num_predict=512).complete(MSGS)
    p = fake_http["payloads"][-1]
    assert p["think"] is True and p["options"]["num_predict"] == 512
    OllamaClient(model="m", think=None, num_predict=None).complete(MSGS)
    p = fake_http["payloads"][-1]
    assert "think" not in p and "num_predict" not in p["options"]
    assert p["options"] == {"temperature": 0.0, "seed": 0, "num_ctx": 8192}


def test_think_unsupported_fallback_retries_and_remembers(fake_http):
    def server(payload):
        if "think" in payload:
            return FakeResp(400, text='{"error":"\\"m\\" does not support thinking"}')
        return ok("plain")
    fake_http["queue"] = [server]
    c = OllamaClient(model="m")
    tr = CallTracker()
    assert c.chat(MSGS, role="planner", tracker=tr) == "plain"
    assert ["think" in p for p in fake_http["payloads"]] == [True, False]
    assert c._think_supported is False
    assert len(tr.records) == 1  # one logical call
    c.complete(MSGS)  # remembered: no more think field, no extra 400 round-trip
    assert ["think" in p for p in fake_http["payloads"]] == [True, False, False]
    assert c.model_id == "ollama:m|think=False|np=2048"  # cache key stays stable


def test_other_400_is_llm_error_after_retries(fake_http):
    fake_http["queue"] = [FakeResp(400, text='{"error":"invalid model name"}')]
    c = OllamaClient(model="m", max_attempts=3)
    with pytest.raises(LLMError):
        c.complete(MSGS)
    assert len(fake_http["payloads"]) == 3
    assert all("think" in p for p in fake_http["payloads"])  # no think fallback
    assert c._think_supported is True


def test_think_400_then_persistent_failure_is_llm_error(fake_http):
    fake_http["queue"] = [FakeResp(400, text="think not supported"),
                          FakeResp(500, text="boom")]
    c = OllamaClient(model="m", max_attempts=2)
    with pytest.raises(LLMError):
        c.complete(MSGS)
    assert len(fake_http["payloads"]) == 3  # 1 fallback + 2 attempts


def test_connection_error_then_success(fake_http):
    import requests
    fake_http["queue"] = [requests.ConnectionError("down"), ok("x")]
    assert OllamaClient(model="m").complete(MSGS).text == "x"


def test_strips_think_blocks_and_ignores_thinking_field(fake_http):
    fake_http["queue"] = [ok('<think>\nlet me reason {"no": 1}\n</think>\n{"sql": "SELECT 1"}',
                             thinking="long reasoning")]
    r = OllamaClient(model="m", think=True).complete(MSGS)
    assert r.text == '{"sql": "SELECT 1"}'


@pytest.mark.parametrize("raw,expected", [
    ("plain answer", "plain answer"),
    ("  keep  spacing ", "  keep  spacing "),  # untouched when no think tags
    ("<think>a</think>b", "b"),
    ("<THINK>a</THINK> b <think>c</think>", "b"),
    ("reasoning without opening tag</think>\n{\"a\": 1}", "{\"a\": 1}"),
    ("<think>cut off while reasoning", ""),
    ("", ""),
])
def test_strip_think(raw, expected):
    assert strip_think(raw) == expected


def test_token_counts_and_missing_fields(fake_http):
    fake_http["queue"] = [ok("t", p=123, c=45)]
    r = OllamaClient(model="m").complete(MSGS)
    assert (r.prompt_tokens, r.completion_tokens, r.cached) == (123, 45, False)
    fake_http["queue"] = [FakeResp(200, {"message": {"content": None}})]
    r = OllamaClient(model="m").complete(MSGS)
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("", 0, 0)


def test_model_id_backward_compat_and_cache_keys(tmp_path):
    assert OllamaClient(model="qwen2.5:7b", think=None, num_predict=None).model_id == \
        "ollama:qwen2.5:7b"
    assert OllamaClient(model="qwen3.5:9b").model_id == "ollama:qwen3.5:9b|think=False|np=2048"
    assert OllamaClient(model="q", think=True, num_predict=None).model_id == \
        "ollama:q|think=True|np=None"
    keys = set()
    for kw in [dict(think=None, num_predict=None), dict(), dict(think=True),
               dict(num_predict=1024)]:
        cached = CachedLLM(OllamaClient(model="q", **kw), str(tmp_path / "c.sqlite"))
        keys.add(cached.key(MSGS))
    assert len(keys) == 4
    # legacy key formula unchanged for the legacy id
    legacy = CachedLLM(OllamaClient(model="q", think=None, num_predict=None),
                       str(tmp_path / "c.sqlite"))
    import hashlib
    blob = json.dumps({"m": "ollama:q", "msgs": MSGS, "t": 0.0, "s": 0}, sort_keys=True,
                      ensure_ascii=False)
    assert legacy.key(MSGS) == hashlib.sha256(blob.encode()).hexdigest()


def test_cached_ollama_counts_tokens_once(fake_http, tmp_path):
    fake_http["queue"] = [ok("v", p=10, c=5)]
    c = CachedLLM(OllamaClient(model="m"), str(tmp_path / "c.sqlite"))
    tr = CallTracker()
    tr.begin_question()
    assert c.chat(MSGS, role="analyzer", tracker=tr) == "v"
    assert c.chat(MSGS, role="analyzer", tracker=tr) == "v"
    snap = tr.snapshot()
    assert len(fake_http["payloads"]) == 1
    assert snap["llm_calls"] == 2 and snap["cache_hits"] == 1
    assert (snap["prompt_tokens"], snap["completion_tokens"]) == (20, 10)


# ------------------------------------------------------------------------- config

def test_config_spec2_defaults():
    c = Config.from_env_and_args([], env={})
    assert c.model == "qwen3.5:9b"
    assert (c.dataset, c.data_root, c.think, c.num_predict) == ("wtq", "data", False, 2048)
    assert (c.n_tables, c.q_per_table, c.min_q) == (None, None, None)
    assert c.wtq_root_override is None
    assert c.effective_wtq_root.replace("\\", "/") == "data/WikiTableQuestions"
    assert Config().model == "qwen3.5:9b" and Config().wtq_root_override is None


def test_config_spec2_flags_and_env():
    c = Config.from_env_and_args(["--dataset", "tabfact", "--data-root", "/d", "--think", "true",
                                  "--num-predict", "512", "--n-tables", "3", "--q-per-table", "2",
                                  "--min-q", "2"], env={})
    assert (c.dataset, c.data_root, c.think, c.num_predict) == ("tabfact", "/d", True, 512)
    assert (c.n_tables, c.q_per_table, c.min_q) == (3, 2, 2)
    assert c.effective_wtq_root.replace("\\", "/") == "/d/WikiTableQuestions"
    env = {"PREPMEM_DATASET": "tablebench", "PREPMEM_THINK": "1", "PREPMEM_NUM_PREDICT": "99",
           "PREPMEM_DATA_ROOT": "/e", "PREPMEM_N_TABLES": "7"}
    c = Config.from_env_and_args([], env=env)
    assert (c.dataset, c.think, c.num_predict, c.data_root, c.n_tables) == \
        ("tablebench", True, 99, "/e", 7)
    assert Config.from_env_and_args(["--think", "0"], env={"PREPMEM_THINK": "true"}).think is False
    assert Config.from_env_and_args(["--think", "False"], env={}).think is False
    with pytest.raises(SystemExit):
        Config.from_env_and_args(["--think", "maybe"], env={})
    with pytest.raises(SystemExit):
        Config.from_env_and_args(["--dataset", "nope"], env={})
    with pytest.raises(ValueError):
        Config(dataset="nope")


def test_config_wtq_root_explicit():
    c = Config.from_env_and_args(["--wtq-root", "/w", "--data-root", "/d"], env={})
    assert c.wtq_root_override == "/w" and c.effective_wtq_root == "/w"
    c = Config.from_env_and_args(["--wtq-root=/w2"], env={})
    assert c.wtq_root_override == "/w2"
    c = Config.from_env_and_args([], env={"WTQ_ROOT": "/env"})
    assert c.wtq_root_override == "/env"
    c = Config.from_env_and_args([], env={"PREPMEM_WTQ_ROOT": "/env2"})
    assert c.wtq_root_override == "/env2"
    assert Config(wtq_root="/x").wtq_root_override == "/x"
    assert "_wtq_root_explicit" in c.to_dict()


def test_default_run_name():
    assert model_slug("qwen3.5:9b") == "qwen3.5-9b"
    assert model_slug("org/m:tag") == "org-m-tag"
    assert default_run_name(Config()) == "wtq__qwen3.5-9b"
    assert default_run_name(Config(dataset="tabfact", model="gemma4:12b")) == \
        "tabfact__gemma4-12b"
    assert default_run_name(Config(run_name="mine")) == "mine"


def test_make_llm_passes_think_and_num_predict(tmp_path):
    c = Config(think=True, num_predict=777, model="gemma4:12b", num_ctx=4096,
               cache_path=str(tmp_path / "c.sqlite"))
    llm = make_llm(c)
    inner = llm.inner
    assert isinstance(inner, OllamaClient)
    assert (inner.think, inner.num_predict, inner.num_ctx) == (True, 777, 4096)
    assert llm.model_id == "ollama:gemma4:12b|think=True|np=777"


def test_timeout_default_generous_configurable_and_sent(fake_http, tmp_path):
    """A 12B model on a T4 (model load + up to num_predict tokens) can exceed 300 s."""
    import requests
    assert Config().timeout >= 600
    assert Config.from_env_and_args(["--timeout", "900"], env={}).timeout == 900
    assert Config.from_env_and_args([], env={"PREPMEM_TIMEOUT": "1200"}).timeout == 1200
    llm = make_llm(Config(timeout=777, cache_path=str(tmp_path / "c.sqlite")))
    assert llm.inner.timeout == 777
    seen = []
    orig = llm_mod.requests.post

    def post(url, json=None, timeout=None, **kw):
        seen.append(timeout)
        return orig(url, json=json, timeout=timeout, **kw)

    fake_http["queue"] = [requests.Timeout("read timed out"), ok("fine")]
    llm_mod.requests.post = post
    try:
        assert OllamaClient(timeout=777).complete(MSGS).text == "fine"
    finally:
        llm_mod.requests.post = orig
    assert seen == [777, 777]  # a timeout is retried
    fake_http["queue"] = [requests.Timeout("read timed out")]
    with pytest.raises(LLMError):  # persistent timeouts = infra error (aborts the run)
        OllamaClient().complete(MSGS)
