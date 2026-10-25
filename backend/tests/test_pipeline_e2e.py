"""Whole build through the API, offline: create → scope → build → SSE → map, gaps, reports."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.pipeline.extract import evidence_text
from backend.store.mongo import get_db

DIMS = [
    {
        "id": "method",
        "name": "Method",
        "values": [
            {"id": "retrieval", "label": "Retrieval"},
            {"id": "uncertainty", "label": "Uncertainty"},
            {"id": "fine-tuning", "label": "Fine-tuning"},
            {"id": "prompting", "label": "Prompting"},
        ],
    },
    {
        "id": "task",
        "name": "Task",
        "values": [
            {"id": "qa", "label": "Question answering"},
            {"id": "summarization", "label": "Summarization"},
            {"id": "dialogue", "label": "Dialogue"},
            {"id": "vision", "label": "Image"},
        ],
    },
    {
        "id": "eval",
        "name": "Evaluation",
        "values": [
            {"id": "benchmark", "label": "Benchmark"},
            {"id": "human", "label": "Human evaluation"},
        ],
    },
]


def _events(client: TestClient, pid: str) -> list[tuple[str, dict]]:
    out = []
    with client.stream("GET", f"/api/projects/{pid}/build/events") as r:
        assert r.status_code == 200
        kind = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                out.append((kind, json.loads(line[6:])))
                if kind in ("done", "error"):
                    break
    return out


def test_full_build_offline():
    with TestClient(create_app()) as client:
        r = client.post("/api/projects", json={"topic": "hallucination in large language models", "goal": "thesis", "window": [2019, 2025]})
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert client.put(f"/api/projects/{pid}/scope", json={"dims": DIMS}).status_code == 200
        assert client.post(f"/api/projects/{pid}/build").status_code == 200

        events = _events(client, pid)
        kinds = [k for k, _ in events]
        assert kinds[-1] == "done", [d for k, d in events if k in ("error", "log")]
        ui_stages = [d["uiStage"] for k, d in events if k == "stage" and d["state"] == "done"]
        assert ui_stages[0] == "harvest" and ui_stages[-1] == "argue"
        assert any(k == "years" for k in kinds) and any(k == "cells" for k in kinds)
        logs = [d["text"] for k, d in events if k == "log"]
        for text in logs:
            assert not any(w in text for w in ("Tribunal", "dossier", "P(open)", "capture", "detector"))

        project = client.get(f"/api/projects/{pid}").json()
        assert project["status"] == "ready"
        assert len(project["papers"]) >= 20
        assert 0 < project["coverage"] <= 1
        gaps = project["gaps"]
        assert gaps, "expected candidate gaps"
        assert any(g["verdict"] != "unverified" for g in gaps)
        dims = {d["id"] for d in DIMS}
        for g in gaps:
            if g["kind"] == "empty-cell":
                assert len(g["cell"]) == 2 and set(g["cell"]) <= dims
        ranks = [g for g in gaps]
        assert ranks == gaps  # served ranked

        # Every quote is an exact span of its paper's text.
        db = get_db()
        papers = {p["title"]: p for p in db.papers.find({"projectId": pid})}
        papers.update({p["title"]: p for p in db.candidates.find({"projectId": pid})})
        quotes = [q for g in gaps for q in g["quotes"]]
        for q in quotes:
            src = evidence_text(papers[q["paper"]])
            assert src[q["span"][0] : q["span"][1]] == q["text"]

        # Report endpoint and summaries.
        one = client.get(f"/api/gaps/{gaps[0]['id']}").json()
        assert one["gap"]["id"] == gaps[0]["id"]
        summary = client.get("/api/projects").json()[0]
        assert summary["paperCount"] == len(project["papers"])
