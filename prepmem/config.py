"""Run configuration: a dataclass loaded from PREPMEM_* env vars and CLI args, plus factories."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Optional

from prepmem.types import CONDITIONS

log = logging.getLogger(__name__)

BACKENDS = ("ollama", "openai", "mock")
EMBED_BACKENDS = ("ollama", "hashing")
# Kept in sync with prepmem.datasets.DATASETS (not imported here to avoid import cycles).
DATASET_NAMES = ("wtq", "tabfact", "tablebench")
DEFAULT_WTQ_ROOT = os.path.join("data", "WikiTableQuestions")


def _int_list(s) -> list[int]:
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    return [int(x) for x in str(s).replace(" ", "").split(",") if x != ""]


def _bool(s) -> bool:
    """Parse a boolean flag value: true/false, 1/0, yes/no, on/off (case-insensitive)."""
    if isinstance(s, bool):
        return s
    v = str(s).strip().lower()
    if v in ("1", "true", "t", "yes", "y", "on"):
        return True
    if v in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean (true/false/1/0), got {s!r}")


def _opt_int(s) -> Optional[int]:
    """int, or None for "", "none", "null", "default"."""
    if s is None or isinstance(s, int):
        return s
    v = str(s).strip().lower()
    if v in ("", "none", "null", "default"):
        return None
    return int(v)


def _str_list(s) -> list[str]:
    if isinstance(s, (list, tuple)):
        return [str(x) for x in s]
    return [x for x in str(s).replace(" ", "").split(",") if x]


@dataclass
class Config:
    wtq_root: str = DEFAULT_WTQ_ROOT
    results_dir: str = "results"
    run_name: str = "default"
    backend: str = "ollama"  # "ollama" | "openai" | "mock"
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    api_key: str = ""
    embed_backend: str = "ollama"  # "ollama" | "hashing"
    embed_model: str = "nomic-embed-text"
    temperature: float = 0.0
    seed: int = 0
    # None = use the dataset's default_sample() (resolved in experiment.py)
    n_tables: Optional[int] = None
    q_per_table: Optional[int] = None
    min_q: Optional[int] = None
    sample_seed: int = 0
    order_seeds: list[int] = field(default_factory=lambda: [0])
    conditions: list[str] = field(default_factory=lambda: list(CONDITIONS))
    tau_high: float = 0.90
    tau_low: float = 0.75
    max_retries: int = 1
    num_ctx: int = 8192
    min_interval_s: float = 0.0
    cache_path: str = ""  # default: <results_dir>/llm_cache.sqlite
    dataset: str = "wtq"  # one of DATASET_NAMES
    data_root: str = "data"
    think: bool = False  # Ollama "think" flag (False = no reasoning: fast, clean JSON)
    num_predict: int = 2048  # Ollama max generated tokens
    timeout: int = 600  # seconds per LLM HTTP request (a 12B model on a T4 can be slow)
    # True when wtq_root was set explicitly (CLI/env/constructor); then it overrides
    # <data_root>/WikiTableQuestions for the wtq dataset. Auto-set in __post_init__.
    _wtq_root_explicit: Optional[bool] = None

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.embed_backend not in EMBED_BACKENDS:
            raise ValueError(f"embed_backend must be one of {EMBED_BACKENDS}, "
                             f"got {self.embed_backend!r}")
        self.order_seeds = _int_list(self.order_seeds)
        self.conditions = _str_list(self.conditions)
        bad = [c for c in self.conditions if c not in CONDITIONS]
        if bad:
            raise ValueError(f"unknown conditions {bad}; valid: {CONDITIONS}")
        if not self.cache_path:
            self.cache_path = os.path.join(self.results_dir, "llm_cache.sqlite")
        if self.dataset not in DATASET_NAMES:
            raise ValueError(f"dataset must be one of {DATASET_NAMES}, got {self.dataset!r}")
        self.think = _bool(self.think)
        self.num_predict = int(self.num_predict)
        self.timeout = int(self.timeout)
        self.n_tables = _opt_int(self.n_tables)
        self.q_per_table = _opt_int(self.q_per_table)
        self.min_q = _opt_int(self.min_q)
        if self._wtq_root_explicit is None:
            self._wtq_root_explicit = self.wtq_root != DEFAULT_WTQ_ROOT

    @property
    def wtq_root_override(self) -> Optional[str]:
        """wtq_root if set explicitly (pass as WTQDataset root_override), else None."""
        return self.wtq_root if self._wtq_root_explicit else None

    @property
    def effective_wtq_root(self) -> str:
        """Where WTQ lives: explicit wtq_root, else <data_root>/WikiTableQuestions."""
        return self.wtq_root_override or os.path.join(self.data_root, "WikiTableQuestions")

    @property
    def run_dir(self) -> str:
        return os.path.join(self.results_dir, self.run_name)

    def to_dict(self, redact: bool = True) -> dict:
        d = asdict(self)
        if redact and d.get("api_key"):
            d["api_key"] = "***"
        return d

    @classmethod
    def from_env_and_args(cls, argv: Optional[list[str]] = None,
                          env: Optional[dict] = None, parents=None) -> "Config":
        """Build from CLI args (``argv``; None -> sys.argv[1:]) with PREPMEM_<FIELD> env
        defaults (e.g. PREPMEM_MODEL); WTQ_ROOT is also honoured for wtq_root.
        ``parents``: script-specific argparse parsers (add_help=False) whose flags are
        listed in --help; their values are ignored here (scripts parse them)."""
        env = os.environ if env is None else env
        base = {}
        for f in fields(cls):
            base[f.name] = f.default_factory() if f.default_factory is not MISSING else f.default

        def envget(name, cast):
            key = "PREPMEM_" + name.upper()
            if key in env and env[key] != "":
                return cast(env[key])
            if name == "wtq_root" and env.get("WTQ_ROOT"):
                return env["WTQ_ROOT"]
            return base[name]

        p = argparse.ArgumentParser(description="PrepMem configuration",
                                    parents=list(parents or []))
        p.add_argument("--wtq-root", default=envget("wtq_root", str))
        p.add_argument("--results-dir", default=envget("results_dir", str))
        p.add_argument("--run-name", default=envget("run_name", str))
        p.add_argument("--backend", choices=BACKENDS, default=envget("backend", str))
        p.add_argument("--base-url", default=envget("base_url", str))
        p.add_argument("--model", default=envget("model", str))
        p.add_argument("--api-key", default=envget("api_key", str))
        p.add_argument("--embed-backend", choices=EMBED_BACKENDS,
                       default=envget("embed_backend", str))
        p.add_argument("--embed-model", default=envget("embed_model", str))
        p.add_argument("--temperature", type=float, default=envget("temperature", float))
        p.add_argument("--seed", type=int, default=envget("seed", int))
        p.add_argument("--n-tables", type=_opt_int, default=envget("n_tables", _opt_int),
                       help="default: the dataset's default sample")
        p.add_argument("--q-per-table", type=_opt_int, default=envget("q_per_table", _opt_int),
                       help="default: the dataset's default sample")
        p.add_argument("--min-q", type=_opt_int, default=envget("min_q", _opt_int),
                       help="default: the dataset's default sample")
        p.add_argument("--sample-seed", type=int, default=envget("sample_seed", int))
        p.add_argument("--order-seeds", type=_int_list, default=envget("order_seeds", _int_list),
                       help="comma-separated, e.g. 0,1,2")
        p.add_argument("--conditions", type=_str_list, default=envget("conditions", _str_list),
                       help="comma-separated subset of " + ",".join(CONDITIONS))
        p.add_argument("--tau-high", type=float, default=envget("tau_high", float))
        p.add_argument("--tau-low", type=float, default=envget("tau_low", float))
        p.add_argument("--max-retries", type=int, default=envget("max_retries", int))
        p.add_argument("--num-ctx", type=int, default=envget("num_ctx", int))
        p.add_argument("--min-interval-s", type=float, default=envget("min_interval_s", float))
        p.add_argument("--cache-path", default=envget("cache_path", str))
        p.add_argument("--dataset", choices=DATASET_NAMES, default=envget("dataset", str))
        p.add_argument("--data-root", default=envget("data_root", str))
        p.add_argument("--think", type=_bool, default=envget("think", _bool),
                       help="Ollama thinking mode: true/false (default false)")
        p.add_argument("--num-predict", type=int, default=envget("num_predict", int),
                       help="Ollama max generated tokens per call")
        p.add_argument("--timeout", type=int, default=envget("timeout", int),
                       help="seconds per LLM HTTP request (default 600)")
        ns, unknown = p.parse_known_args(argv)
        if unknown:
            log.warning("ignoring unknown arguments: %s", unknown)
        names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in vars(ns).items() if k in names}
        # wtq_root is explicit if given on the CLI or via PREPMEM_WTQ_ROOT / WTQ_ROOT
        wtq_env = env.get("PREPMEM_WTQ_ROOT") or env.get("WTQ_ROOT")
        wtq_cli = any(a == "--wtq-root" or a.startswith("--wtq-root=") for a in (
            argv if argv is not None else sys.argv[1:]))
        kwargs["_wtq_root_explicit"] = bool(wtq_cli or wtq_env)
        return cls(**kwargs)


def make_llm(cfg: Config, responder=None):
    """Build the configured LLM client wrapped in CachedLLM (cache at cfg.cache_path).

    For backend "mock", ``responder(messages, role) -> str`` is used (default: "{}").
    """
    from prepmem.llm import CachedLLM, MockLLM, OllamaClient, OpenAICompatClient

    if cfg.backend == "ollama":
        inner = OllamaClient(base_url=cfg.base_url, model=cfg.model, temperature=cfg.temperature,
                             seed=cfg.seed, num_ctx=cfg.num_ctx, think=cfg.think,
                             num_predict=cfg.num_predict, timeout=cfg.timeout)
    elif cfg.backend == "openai":
        inner = OpenAICompatClient(base_url=cfg.base_url, model=cfg.model, api_key=cfg.api_key,
                                   temperature=cfg.temperature, seed=cfg.seed,
                                   min_interval_s=cfg.min_interval_s, timeout=cfg.timeout)
    elif cfg.backend == "mock":
        inner = MockLLM(responder or (lambda messages, role: "{}"))
    else:
        raise ValueError(f"unknown backend {cfg.backend!r}")
    d = os.path.dirname(cfg.cache_path)
    if d:
        os.makedirs(d, exist_ok=True)
    return CachedLLM(inner, cfg.cache_path)


def model_slug(model: str) -> str:
    """Model name safe for directory names: ":" and "/" -> "-"."""
    return str(model).replace(":", "-").replace("/", "-")


def default_run_name(cfg: Config) -> str:
    """cfg.run_name, or f"{dataset}__{model_slug}" when it was left as "default"."""
    if cfg.run_name and cfg.run_name != "default":
        return cfg.run_name
    return f"{cfg.dataset}__{model_slug(cfg.model)}"


def make_embedder(cfg: Config):
    """Build the configured embedder (Ollama or offline hashing)."""
    from prepmem.embed import HashingEmbedder, OllamaEmbedder

    if cfg.embed_backend == "ollama":
        return OllamaEmbedder(base_url=cfg.base_url, model=cfg.embed_model)
    return HashingEmbedder()
