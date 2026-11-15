"""OpenAlex client: normalisation, key refusal, cache, filters. HTTP is mocked with respx."""

from __future__ import annotations

import asyncio

import httpx
import respx

from backend.sources.openalex import OpenAlex, authors_display, invert_abstract, normalize

WORK = {
    "id": "https://openalex.org/W123",
    "doi": "https://doi.org/10.1000/xyz",
    "title": "Hallucinated references",
    "display_name": "ignored",
    "publication_year": 2024,
    "publication_date": "2024-03-01",
    "abstract_inverted_index": {"Models": [0], "invent": [1], "citations.": [2, 5], "often": [3], "and": [4]},
    "authorships": [
        {"author": {"display_name": "Ada Lovelace"}},
        {"author": {"display_name": "Alan Turing"}},
        {"author": None},
    ],
    "primary_location": {"source": {"display_name": "NeurIPS"}},
    "cited_by_count": 17,
    "open_access": {"is_oa": True},
    "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
    "type": "article",
}

RESULTS = {"results": [WORK], "meta": {"cost_usd": 0}}


def test_invert_abstract_restores_word_order():
    inv = {"Hello": [0], "world": [1, 3], "again": [2]}
    assert invert_abstract(inv) == "Hello world again world"
    assert invert_abstract(None) == ""
    assert invert_abstract({}) == ""


def test_authors_display_forms():
    assert authors_display([]) == "Unknown"
    assert authors_display(["Ada Lovelace"]) == "Lovelace"
    assert authors_display(["Ada Lovelace", "Alan Turing"]) == "Lovelace and Turing"
    assert authors_display(["A B", "C D", "E F"]) == "B et al."


def test_normalize_produces_pipeline_fields():
    paper = normalize(WORK)

    assert paper["id"] == "W123"
    assert paper["doi"] == "10.1000/xyz"
    assert paper["title"] == "Hallucinated references"
    assert paper["abstract"] == "Models invent citations. often and citations."
    assert paper["year"] == 2024
    assert paper["venue"] == "NeurIPS"
    assert paper["authorList"] == ["Ada Lovelace", "Alan Turing"]
    assert paper["authors"] == "Lovelace and Turing"
    assert paper["citations"] == 17
    assert paper["openAccess"] is True
    assert paper["referencedWorks"] == ["W1", "W2"]
    assert paper["type"] == "article"
    assert paper["citationsByYear"] == {}  # WORK carries no counts_by_year
    assert normalize({**WORK, "counts_by_year": [{"year": 2024, "cited_by_count": 5}]})["citationsByYear"] == {"2024": 5}


def test_key_refused_retries_without_key():
    client = OpenAlex(api_key="bad-key", use_cache=False)
    url = "https://api.openalex.org/works"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(url).mock(
            side_effect=[httpx.Response(401, json={"error": "invalid key"}), httpx.Response(200, json=RESULTS)]
        )
        papers = asyncio.run(client.search("hallucination"))

    assert [p["id"] for p in papers] == ["W123"]
    assert route.call_count == 2
    assert route.calls[0].request.url.params["api_key"] == "bad-key"
    assert "api_key" not in route.calls[1].request.url.params
    assert client.key_refused is True
    assert client.status()["keyRefused"] is True
    assert client.status()["apiKey"] is False


def test_cache_serves_repeat_requests():
    client = OpenAlex(api_key="", use_cache=True)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json=RESULTS))
        first = asyncio.run(client.search("hallucination", years=(2020, 2024)))
        second = asyncio.run(client.search("hallucination", years=(2020, 2024)))
        third = asyncio.run(client.search("hallucination", years=(2019, 2024)))

    assert first == second
    assert route.call_count == 2  # identical request cached, different years not
    assert third[0]["id"] == "W123"


def test_year_and_until_filters_reach_the_query():
    client = OpenAlex(api_key="", use_cache=False)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json=RESULTS))
        asyncio.run(client.search("q", years=(2019, 2021), until="2021-06-30"))
        keyword_params = route.calls.last.request.url.params
        asyncio.run(client.search("q", mode="semantic", years=(2019, 2021)))
        semantic_params = route.calls.last.request.url.params

    assert keyword_params["filter"] == "publication_year:2019-2021,to_publication_date:2021-06-30"
    assert keyword_params["search"] == "q"
    assert "search.semantic" not in keyword_params
    assert semantic_params["search.semantic"] == "q"
    assert semantic_params["filter"] == "publication_year:2019-2021"
    assert "search" not in semantic_params


def test_semantic_search_applies_a_cutoff_without_a_date_filter():
    """OpenAlex answers HTTP 400 to a date filter on semantic search (seen live, 2026-11-15)."""
    late = {**WORK, "id": "https://openalex.org/W2", "publication_date": "2024-09-01"}
    undated = {**WORK, "id": "https://openalex.org/W3", "publication_date": None}
    earlier_undated = {**WORK, "id": "https://openalex.org/W4", "publication_date": None, "publication_year": 2023}
    body = {"results": [WORK, late, undated, earlier_undated], "meta": {"cost_usd": 0}}
    client = OpenAlex(api_key="", use_cache=False)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json=body))
        banded = asyncio.run(client.search("q", mode="semantic", years=(2022, 2025), until="2024-06-30"))
        banded_params = route.calls.last.request.url.params
        asyncio.run(client.search("q", mode="semantic", until="2024-06-30"))
        open_params = route.calls.last.request.url.params

    assert banded_params["filter"] == "publication_year:2022-2024"  # year cap, no date filter
    assert open_params["filter"] == "publication_year:1900-2024"
    # Kept: dated on or before the cutoff, or undated from an earlier year.
    assert [p["id"] for p in banded] == ["W123", "W4"]
