import pytest

from prepmem.config import Config, make_embedder, make_llm
from prepmem.embed import HashingEmbedder, OllamaEmbedder
from prepmem.llm import CachedLLM, MockLLM
from prepmem.types import CONDITIONS


def test_defaults():
    c = Config.from_env_and_args([], env={})
    assert c.backend == "ollama" and c.temperature == 0.0 and c.seed == 0
    # SPEC2: None = use the dataset's default_sample()
    assert (c.n_tables, c.q_per_table, c.min_q) == (None, None, None)
    assert c.order_seeds == [0]
    assert c.conditions == list(CONDITIONS)
    assert (c.tau_high, c.tau_low, c.max_retries, c.num_ctx) == (0.90, 0.75, 1, 8192)
    assert c.cache_path.endswith("llm_cache.sqlite")


def test_env_and_args_precedence():
    env = {"PREPMEM_MODEL": "llama3", "PREPMEM_N_TABLES": "10", "PREPMEM_ORDER_SEEDS": "0,1,2",
           "WTQ_ROOT": "/w", "PREPMEM_TAU_HIGH": "0.95"}
    c = Config.from_env_and_args(["--n-tables", "5", "--conditions", "none,prepmem",
                                  "--backend", "mock"], env=env)
    assert c.model == "llama3"
    assert c.n_tables == 5
    assert c.order_seeds == [0, 1, 2]
    assert c.wtq_root == "/w"
    assert c.tau_high == 0.95
    assert c.conditions == ["none", "prepmem"]
    assert c.backend == "mock"


def test_validation():
    with pytest.raises(ValueError):
        Config(backend="nope")
    with pytest.raises(ValueError):
        Config(conditions=["bogus"])


def test_factories(tmp_path):
    c = Config(backend="mock", embed_backend="hashing", cache_path=str(tmp_path / "c" / "x.sqlite"))
    llm = make_llm(c, responder=lambda m, r: "hi")
    assert isinstance(llm, CachedLLM) and isinstance(llm.inner, MockLLM)
    assert llm.chat([{"role": "user", "content": "q"}], role="planner") == "hi"
    assert isinstance(make_embedder(c), HashingEmbedder)
    c2 = Config(embed_backend="ollama", base_url="http://x:1")
    e = make_embedder(c2)
    assert isinstance(e, OllamaEmbedder) and e.base_url == "http://x:1"
    assert c.to_dict()["api_key"] == ""
