import pytest

import prepmem.embed as E
from prepmem.embed import HashingEmbedder, OllamaEmbedder, cosine


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0


def test_hashing_deterministic_normalized():
    e1, e2 = HashingEmbedder(dim=128), HashingEmbedder(dim=128)
    a = e1.embed(["format date as %Y-%m-%d"])[0]
    assert a == e2.embed(["format date as %Y-%m-%d"])[0]
    assert len(a) == 128
    assert sum(x * x for x in a) == pytest.approx(1.0)


def test_hashing_similarity_ordering():
    e = HashingEmbedder()
    a, b, c = e.embed(["convert date to yyyy-mm-dd format", "convert dates to yyyy-mm-dd",
                       "extract the number of goals"])
    assert cosine(a, b) > cosine(a, c)
    assert cosine(a, a) == pytest.approx(1.0)


def test_cache_and_order():
    calls = []

    class Counting(HashingEmbedder):
        def _embed_batch(self, texts):
            calls.append(list(texts))
            return super()._embed_batch(texts)

    e = Counting(dim=16)
    out = e.embed(["a", "b", "a"])
    assert out[0] == out[2]
    assert calls == [["a", "b"]]
    e.embed(["b", "c"])
    assert calls[-1] == ["c"]


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def test_ollama_embedder_mocked(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen["url"] = url
        seen["json"] = json
        return _Resp({"embeddings": [[float(len(t)), 1.0] for t in json["input"]]})

    monkeypatch.setattr(E.requests, "post", fake_post)
    e = OllamaEmbedder("http://host:11434/", model="nomic-embed-text")
    v = e.embed(["ab", "abc"])
    assert seen["url"] == "http://host:11434/api/embed"
    assert seen["json"] == {"model": "nomic-embed-text", "input": ["ab", "abc"]}
    assert v == [[2.0, 1.0], [3.0, 1.0]]
