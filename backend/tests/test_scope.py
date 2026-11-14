import asyncio

import pytest

from backend.llm.router import LLMRouter
from backend.pipeline.scope import propose_dimensions, slug
from backend.tests.fakes import FakeProvider


def test_slug():
    assert slug("Question Answering!") == "question-answering"
    assert slug("???") == "value"
    assert len(slug("x" * 60)) == 24


def test_fake_proposal_is_normalised(fake_llm):
    from backend.llm.router import get_router

    dims = asyncio.run(propose_dimensions(get_router(), "federated learning privacy", "find gaps", (2020, 2025)))
    assert 3 <= len(dims) <= 5
    assert len({d["id"] for d in dims}) == len(dims)
    for d in dims:
        assert 3 <= len(d["values"]) <= 7
        assert len({v["id"] for v in d["values"]}) == len(d["values"])
        assert all(len(v["id"]) <= 24 for v in d["values"])


def _router(out):
    return LLMRouter([FakeProvider({"scope": lambda s, p, sc: out})], use_cache=False)


def test_clamps_dedupes_and_trims():
    raw = {
        "dimensions": [
            {"name": "  Method ", "values": [f"Value {i}" for i in range(10)] + ["value 1"]},
            {"name": "Method", "values": [" A  b ", "A b", "Same", "Same!"]},
            {"name": "Broken", "values": ["only"]},
            {"name": "Task", "values": ["x", "y"]},
        ]
        + [{"name": f"Extra {i}", "values": ["p", "q", "r"]} for i in range(6)]
    }
    dims = asyncio.run(propose_dimensions(_router(raw), "t", "", (2020, 2025)))
    assert len(dims) == 5
    assert dims[0]["name"] == "Method" and len(dims[0]["values"]) == 7
    assert dims[1]["id"] == "method-2"
    assert [v["label"] for v in dims[1]["values"]] == ["A b", "Same", "Same!"]
    assert [v["id"] for v in dims[1]["values"]] == ["a-b", "same", "same-2"]


def test_too_few_dims_raises():
    with pytest.raises(ValueError, match="enough dimensions"):
        asyncio.run(propose_dimensions(_router({"dimensions": [{"name": "A", "values": ["x", "y"]}]}), "t", "", (2020, 2025)))


def test_kinds_are_kept_and_bare_strings_still_accepted():
    raw = {
        "dimensions": [
            {"name": "Setting", "values": [
                {"label": "Laboratory cycling", "kind": "choice"},
                {"label": "Field data"},
                "Not evaluated",
                {"label": "Several settings", "kind": "catchall"},
            ]},
            {"name": "Task", "values": ["x", "y"]},
        ]
    }
    dims = asyncio.run(propose_dimensions(_router(raw), "t", "g", (2020, 2025)))
    vals = {v["label"]: v.get("kind") for v in dims[0]["values"]}
    assert vals == {"Laboratory cycling": "choice", "Field data": None, "Not evaluated": None,
                    "Several settings": "catchall"}
    assert all("kind" not in v for v in dims[1]["values"])
    from backend.pipeline.scope import normalise

    assert "kind" not in normalise([{"name": "A", "values": [{"label": "p", "kind": "bogus"}, "q"]}])[0]["values"][0]
