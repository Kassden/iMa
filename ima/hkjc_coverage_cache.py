"""Transactional, metadata-triggered coverage summaries (source files are read-only).

Callbacks used with workers > 1 must be importable and picklable. Dependency
paths must be discoverable from the stored source JSON before load_document
runs; relative dependency paths are interpreted relative to the corpus root.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
from pathlib import Path
import sqlite3
import time
from typing import Callable, Iterable


class CoverageCacheError(RuntimeError):
    """Invalid cache or an unstable source snapshot; no generation committed."""


def _identity(path: Path) -> list[int]:
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _directory_identity(path: Path) -> list[int]:
    if not path.is_dir():
        raise CoverageCacheError(f"Missing corpus directory: {path}")
    return _identity(path)[:2]


def _dependencies(root: Path, doc: dict, callback: Callable) -> list[Path]:
    paths = [Path(p) for p in callback(root, doc)]
    return sorted({p.absolute() if p.is_absolute() else (root / p).absolute()
                   for p in paths}, key=str)


def _metadata(paths: Iterable[Path]) -> list:
    return [[str(p), _identity(p)] for p in paths]


def _cached_metadata(identity, dependencies):
    identity, dependencies = json.loads(identity), json.loads(dependencies)

    def valid_stat(value):
        return (isinstance(value, list) and len(value) == 5
                and all(type(n) is int for n in value))

    if (not valid_stat(identity) or not isinstance(dependencies, list)
            or any(not isinstance(entry, list) or len(entry) != 2
                   or not isinstance(entry[0], str) or not valid_stat(entry[1])
                   for entry in dependencies)):
        raise CoverageCacheError("Invalid cached source metadata")
    return identity, dependencies


def _parse_source(root, path, expected, load_document, compact_document, dependency_paths):
    """Spawn-safe worker: return only a compact summary and dependency stats."""
    if _identity(path) != expected:
        raise CoverageCacheError(f"Source changed before parsing: {path}")
    with path.open(encoding="utf-8") as source:
        original = json.load(source)
    if not isinstance(original, dict):
        raise CoverageCacheError(f"Source document must be an object: {path}")
    dependencies = _dependencies(root, original, dependency_paths)
    before = _metadata(dependencies)
    if _identity(path) != expected:
        raise CoverageCacheError(f"Source changed while reading: {path}")
    document = load_document(root, path)
    if not isinstance(document, dict):
        raise CoverageCacheError(f"Loader must return an object: {path}")
    if _dependencies(root, document, dependency_paths) != dependencies:
        raise CoverageCacheError(f"Dependencies changed during parsing: {path}")
    summary = compact_document(document)
    if not isinstance(summary, dict):
        raise CoverageCacheError(f"Compactor must return an object: {path}")
    encoded = json.dumps(summary, allow_nan=False, separators=(",", ":"))
    if _identity(path) != expected or _metadata(dependencies) != before:
        raise CoverageCacheError(f"Source or dependency changed during parsing: {path}")
    return encoded, before


def _results(jobs, workers, callbacks):
    if workers == 1:
        for root, path, expected in jobs:
            yield root, path, expected, _parse_source(root, path, expected, *callbacks)
        return
    # At most two small batches are in flight; never eagerly map a full corpus.
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        iterator = iter(jobs)
        pending = {}
        try:
            exhausted = False
            while pending or not exhausted:
                while not exhausted and len(pending) < 2 * workers:
                    job = next(iterator, None)
                    if job is None:
                        exhausted = True
                        break
                    pending[pool.submit(_parse_source, *job, *callbacks)] = job
                if pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        root, path, expected = pending.pop(future)
                        yield root, path, expected, future.result()
        finally:
            for future in pending:
                future.cancel()


def _inventory(roots):
    identities, sources = [], []
    for root in roots:
        identities.append([str(root), _directory_identity(root),
                           _directory_identity(root / "documents")])
        for path in sorted((root / "documents").glob("*.json")):
            if not path.is_file():
                raise CoverageCacheError(f"Source is not a regular file: {path}")
            sources.append((root, path, _identity(path)))
    return identities, sources


def _initialize(connection):
    tables = {r[0] for r in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables:
        if connection.execute("PRAGMA user_version").fetchone()[0] != 0:
            raise CoverageCacheError("Unsupported coverage cache version")
        connection.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("""CREATE TABLE summaries (
            root TEXT NOT NULL, filename TEXT NOT NULL, identity TEXT NOT NULL,
            dependencies TEXT NOT NULL, summary TEXT NOT NULL,
            PRIMARY KEY (root, filename))""")
        connection.execute("PRAGMA user_version=1")
    elif tables != {"state", "summaries"} or connection.execute(
            "PRAGMA user_version").fetchone()[0] != 1:
        raise CoverageCacheError("Invalid or unsupported coverage cache schema")
    for table, expected in (("state", ["key", "value"]),
                            ("summaries", ["root", "filename", "identity", "dependencies", "summary"])):
        if [row[1] for row in connection.execute(f"PRAGMA table_info({table})")] != expected:
            raise CoverageCacheError(f"Invalid coverage cache table: {table}")
    # Validate even when there is no source change, including structurally damaged DBs.
    check = connection.execute("PRAGMA quick_check(1)").fetchone()[0]
    if check != "ok":
        raise CoverageCacheError(f"Corrupt coverage cache: {check}")


def refresh(corpora: list[Path], cache_path: Path, signature: str, *,
            load_document: Callable, compact_document: Callable,
            dependency_paths: Callable, render_report: Callable,
            publish_report: Callable, force: bool = False, workers: int = 1) -> dict:
    """Refresh a complete report, committing cache only after publication succeeds.

    The publisher may return a rollback callable, invoked if validation/commit
    fails after successful publication. It must publish atomically and either
    return normally or leave the previous report unchanged on its own failure.
    A warm run still calls the publisher to repair missing/corrupt output. Metadata
    checks detect concurrent source changes, but collectors should use atomic
    replacement; there is no filesystem-wide snapshot or two-resource commit with
    the external publisher. A crash after publication is repaired by the next run.
    SQLite serializes writers with a bounded 5-second busy timeout and FULL sync.
    """
    started = time.monotonic()
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    roots = [Path(p).absolute() for p in corpora]
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate corpus roots")
    # Missing directories must fail before creating a cache or publishing anything.
    for root in roots:
        _directory_identity(root)
        _directory_identity(root / "documents")
    connection = None
    rollback_publication = None
    committed = False
    try:
        connection = sqlite3.connect(str(cache_path), timeout=5, isolation_level=None)
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("BEGIN IMMEDIATE")
        _initialize(connection)
        root_ids, sources = _inventory(roots)
        state = dict(connection.execute("SELECT key, value FROM state"))
        if state and set(state) != {"signature", "roots", "report"}:
            raise CoverageCacheError("Incomplete coverage cache state")
        cached_report = json.loads(state["report"]) if state else None
        if state and (not isinstance(cached_report, dict)
                      or not isinstance(json.loads(state["roots"]), list)):
            raise CoverageCacheError("Invalid coverage cache state")
        full = force or state.get("signature") != signature
        changed = full or state.get("roots") != json.dumps(root_ids)
        old_keys = set(connection.execute("SELECT root, filename FROM summaries"))
        if not state and old_keys:
            raise CoverageCacheError("Coverage cache has summaries without complete report state")
        current_keys = {(str(root), path.name) for root, path, _ in sources}
        deleted = old_keys - current_keys
        for key in deleted:
            connection.execute("DELETE FROM summaries WHERE root=? AND filename=?", key)
        changed = changed or bool(deleted)
        hits = 0
        jobs = []
        for root, path, identity in sources:
            row = connection.execute(
                "SELECT identity, dependencies FROM summaries WHERE root=? AND filename=?",
                (str(root), path.name)).fetchone()
            if row:
                previous_identity, dependencies = _cached_metadata(*row)
                if (not full and previous_identity == identity
                        and all(_same_metadata(p, metadata) for p, metadata in dependencies)):
                    hits += 1
                    continue
            jobs.append((root, path, identity))
        parsed = 0
        for root, path, identity, (summary, dependencies) in _results(
                jobs, workers, (load_document, compact_document, dependency_paths)):
            connection.execute("INSERT OR REPLACE INTO summaries VALUES (?, ?, ?, ?, ?)",
                               (str(root), path.name, json.dumps(identity),
                                json.dumps(dependencies), summary))
            parsed += 1
        changed = bool(changed or parsed)
        if changed:
            def summaries():
                for root in roots:
                    for (encoded,) in connection.execute(
                            "SELECT summary FROM summaries WHERE root=? ORDER BY filename", (str(root),)):
                        yield json.loads(encoded)
            report = render_report(summaries())
        else:
            report = cached_report
        if not isinstance(report, dict):
            raise CoverageCacheError("Coverage report must be an object")
        encoded_report = json.dumps(report, allow_nan=False)

        def validate_snapshot():
            if _inventory(roots) != (root_ids, sources):
                raise CoverageCacheError("Corpus changed during refresh")
            for (encoded,) in connection.execute("SELECT dependencies FROM summaries"):
                if not all(_same_metadata(p, metadata) for p, metadata in json.loads(encoded)):
                    raise CoverageCacheError("Dependency changed during refresh")

        validate_snapshot()
        rollback_publication = publish_report(report)
        validate_snapshot()
        if changed:
            connection.executemany("INSERT OR REPLACE INTO state VALUES (?, ?)",
                                   [("signature", signature), ("roots", json.dumps(root_ids)),
                                    ("report", encoded_report)])
        connection.execute("COMMIT")
        committed = True
        return {"report": report, "stats": {
            "documents_total": len(sources), "documents_parsed": parsed,
            "cache_hits": hits, "documents_deleted": len(deleted), "changed": changed,
            "duration_seconds": time.monotonic() - started}}
    except sqlite3.Error as exc:
        raise CoverageCacheError(f"Coverage cache SQLite failure at {cache_path}: {exc}") from exc
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise CoverageCacheError(f"Invalid coverage cache or callback data: {exc}") from exc
    finally:
        if not committed and callable(rollback_publication):
            try:
                rollback_publication()
            finally:
                if connection is not None:
                    connection.rollback()
                    connection.close()
                    connection = None
        if connection is not None:
            if connection.in_transaction:
                connection.rollback()
            connection.close()


def _same_metadata(path, metadata):
    try:
        return _identity(Path(path)) == metadata
    except FileNotFoundError:
        return False
