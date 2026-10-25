"""Crossref client and Semantic Scholar batch abstracts: JATS cleaning, cache, backoff. HTTP is mocked with respx."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import respx

from backend.sources import crossref as cr
from backend.sources.crossref import Crossref, CrossrefError, jats_to_text
from backend.sources.semantic_scholar import SemanticScholar

JATS = (
    "<jats:p><jats:title>Abstract</jats:title>Lithium-ion cells age. The state of health of "
    "H<jats:sub>2</jats:sub>O-free cells is <jats:italic>estimated</jats:italic> from voltage &amp; current.</jats:p>"
    "\n  <jats:p>A second paragraph.</jats:p>"
)
CLEAN = "Lithium-ion cells age. The state of health of H2O-free cells is estimated from voltage & current. A second paragraph."


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    async def instant(_):
        return None

    monkeypatch.setattr(cr.asyncio, "sleep", instant)


def test_jats_to_text():
    assert jats_to_text(JATS) == CLEAN
    assert jats_to_text("<jats:p>Abstract: Plain heading text.</jats:p>") == "Plain heading text."
    assert jats_to_text("<jats:p>Abstraction layers matter.</jats:p>") == "Abstraction layers matter."
    assert jats_to_text("Abstract\n\n  Some   text") == "Some text"
    assert jats_to_text(None) == "" and jats_to_text("") == ""


def test_abstract_fetch_cache_and_mailto():
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.crossref.org/works/10.1000/x%20y").mock(
            return_value=httpx.Response(200, json={"message": {"abstract": JATS}})
        )
        client = Crossref(mailto="me@example.org")
        assert asyncio.run(client.abstract("https://doi.org/10.1000/x y")) == CLEAN
        assert asyncio.run(client.abstract("10.1000/x y")) == CLEAN  # second call from the cache
        assert route.call_count == 1
        assert route.calls[0].request.url.params["mailto"] == "me@example.org"


def test_abstract_missing_and_unknown_doi():
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.crossref.org/works/10.1/none").mock(return_value=httpx.Response(200, json={"message": {}}))
        mock.get("https://api.crossref.org/works/10.1/gone").mock(return_value=httpx.Response(404))
        client = Crossref(mailto="")
        assert asyncio.run(client.abstract("10.1/none")) == ""
        assert asyncio.run(client.abstract("10.1/gone")) == ""


def test_backoff_on_429_then_success_and_give_up():
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.crossref.org/works/10.1/a").mock(
            side_effect=[httpx.Response(429), httpx.Response(503), httpx.Response(200, json={"message": {"abstract": "<p>Ok</p>"}})]
        )
        assert asyncio.run(Crossref(mailto="").abstract("10.1/a")) == "Ok"
        assert route.call_count == 3
        mock.get("https://api.crossref.org/works/10.1/b").mock(return_value=httpx.Response(500))
        with pytest.raises(CrossrefError):
            asyncio.run(Crossref(mailto="").abstract("10.1/b"))


def test_semantic_scholar_batch_abstracts():
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.semanticscholar.org/graph/v1/paper/batch").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {"paperId": "p1", "abstract": "  First   abstract. ", "externalIds": {"DOI": "10.1/a"}},
                    None,
                    {"paperId": "p3", "abstract": None},
                ],
            )
        )
        s2 = SemanticScholar(api_key="k")
        out = asyncio.run(s2.abstracts(["10.1/A", "https://doi.org/10.1/b", "10.1/c"]))
        assert out == {"10.1/a": "First abstract."}
        req = route.calls[0].request
        assert req.headers["x-api-key"] == "k" and req.url.params["fields"] == "abstract,externalIds"
        assert b"DOI:10.1/A" in req.content and b"DOI:10.1/b" in req.content
        asyncio.run(s2.abstracts(["10.1/A", "https://doi.org/10.1/b", "10.1/c"]))
        assert route.call_count == 1  # cached


def test_semantic_scholar_batch_without_key_or_on_failure():
    assert asyncio.run(SemanticScholar(api_key="").abstracts(["10.1/a"])) == {}
    with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.semanticscholar.org/graph/v1/paper/batch").mock(return_value=httpx.Response(400))
        assert asyncio.run(SemanticScholar(api_key="k").abstracts(["10.1/a"])) == {}
