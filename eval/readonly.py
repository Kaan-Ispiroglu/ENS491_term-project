"""Read a stored project without any way to write the real store (used by eval.sensitivity and eval.diagnostics).

Guarantees, in order of strength:
  1. The store file is only ever opened for reading, by `load_project` below. Nothing here calls
     `backend.store.mongo.get_db()` (which would load the snapshot into the app's database).
  2. `isolated()` points STORE_SNAPSHOT at a temp path and clears MONGODB_URI before anything else can
     save, so even a stray `save_snapshot` call lands in the temp directory, never on the real file.
  3. `fingerprint` (sha256 of the file) is taken before and after a run and compared.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

from bson import json_util


def source_path() -> Path:
    """The store file the app would use (STORE_SNAPSHOT, else data/store.json), before any isolation."""
    from backend.config import get_settings

    return get_settings().snapshot_path


def fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def isolated() -> Iterator[Path]:
    """No write can reach the real store: snapshots go to a temp file and MongoDB is switched off."""
    from backend.config import get_settings
    from backend.store import mongo

    saved_env = {k: os.environ.get(k) for k in ("STORE_SNAPSHOT", "MONGODB_URI")}
    saved_db = mongo._db
    with tempfile.TemporaryDirectory(prefix="rl-eval-") as tmp:
        target = Path(tmp) / "scratch-store.json"
        os.environ["STORE_SNAPSHOT"] = str(target)
        os.environ["MONGODB_URI"] = ""
        get_settings.cache_clear()
        assert get_settings().snapshot_path == target and not get_settings().mongodb_uri
        try:
            yield target
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            get_settings.cache_clear()
            mongo._db = saved_db


def load_project(project_id: str, path: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The project document and its papers from the snapshot file; read-only, other projects are dropped unparsed."""
    path = path or source_path()
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    projects = [d for d in raw.get("projects", []) if d.get("_id") == project_id]
    if not projects:
        known = ", ".join(sorted(d.get("_id", "?") for d in raw.get("projects", [])))
        raise SystemExit(f"no project {project_id!r} in {path} (have: {known})")
    papers = [d for d in raw.get("papers", []) if d.get("projectId") == project_id]
    del raw
    project = json_util.loads(json.dumps(projects[0]))
    return project, json_util.loads(json.dumps(papers))
