"""Real filesystem/SQLite checks, including spawn workers and failure recovery."""
import gzip
import json
import os
from pathlib import Path
import sqlite3

import pytest

from ima.hkjc_coverage_cache import CoverageCacheError, refresh


def dependencies(root, doc):
    return [root / "raw" / doc["raw"]] if "raw" in doc else []


def load(root, path):
    doc = json.loads(path.read_text())
    if "raw" in doc:
        with gzip.open(root / "raw" / doc["raw"], "rt") as source:
            doc["value"] = source.read()
    doc["worker_pid"] = os.getpid()
    doc["giant_history"] = ["oversized"] * 1000
    return doc


def compact(doc):
    return {k: v for k, v in doc.items() if k not in {"giant_history", "raw"}}


def render(docs):
    rows = list(docs)
    latest = {}
    for doc in rows:
        key = doc.get("url", str(doc["value"]))
        if key not in latest or doc.get("fetched_at", "") > latest[key].get("fetched_at", ""):
            latest[key] = doc
    return {"rows": rows, "latest": latest, "updated_at": "original timestamp"}


def write(root, filename, value, **extra):
    path = root / "documents" / filename
    path.write_text(json.dumps({"value": value, **extra}))
    return path


def make_root(path):
    (path / "documents").mkdir(parents=True)
    (path / "raw").mkdir()
    return path


@pytest.fixture
def fixture(tmp_path):
    root = make_root(tmp_path / "corpus")
    cache = tmp_path / "cache.sqlite3"
    output = tmp_path / "report.json"

    def publish(report):
        data = json.dumps(report)
        if not output.exists() or output.read_text() != data:
            output.write_text(data)

    def run(**kwargs):
        args = dict(load_document=load, compact_document=compact,
                    dependency_paths=dependencies, render_report=render,
                    publish_report=publish)
        args.update(kwargs)
        return refresh(args.pop("corpora", [root]), cache, args.pop("signature", "v1"), **args)

    return root, cache, output, run


def forbidden(*args):
    raise AssertionError("Unchanged source must not be loaded or rendered")


def stored(cache):
    with sqlite3.connect(cache) as db:
        return (db.execute("SELECT * FROM state ORDER BY key").fetchall(),
                db.execute("SELECT * FROM summaries ORDER BY root, filename").fetchall())


def test_cold_compact_warm_zero_source_reads_and_publisher_recovery(fixture, monkeypatch):
    root, cache, output, run = fixture
    source = write(root, "a.json", "one")
    first = run()
    assert first["stats"]["documents_parsed"] == 1
    assert "giant_history" not in str(stored(cache))
    before = output.stat().st_mtime_ns
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path == source or root / "raw" in path.parents:
            raise AssertionError("Warm run read a source file")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    second = run(load_document=forbidden, compact_document=forbidden,
                 dependency_paths=forbidden, render_report=forbidden)
    assert second["report"] == first["report"]
    assert second["stats"] | {"duration_seconds": 0} == {
        "documents_total": 1, "documents_parsed": 0, "cache_hits": 1,
        "documents_deleted": 0, "changed": False, "duration_seconds": 0}
    assert output.stat().st_mtime_ns == before
    output.unlink()
    assert run(load_document=forbidden, render_report=forbidden)["report"] == first["report"]
    assert json.loads(output.read_text()) == first["report"]
    output.write_text("corrupt output")
    run(load_document=forbidden, render_report=forbidden)
    assert json.loads(output.read_text()) == first["report"]


def test_exact_changes_deletions_and_empty_report(fixture):
    root, _, _, run = fixture
    a = write(root, "a.json", "a")
    b = write(root, "b.json", "b")
    run()
    # Same length and restored mtime still changes ctime/inode on atomic replacement.
    before = a.stat()
    replacement = write(root, "temporary.json", "z")
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(a)
    changed = run()
    assert changed["stats"]["documents_parsed"] == 1
    assert changed["stats"]["cache_hits"] == 1
    assert [d["value"] for d in changed["report"]["rows"]] == ["z", "b"]
    b.unlink()
    result = run()
    assert result["stats"]["documents_deleted"] == 1
    assert result["stats"]["documents_parsed"] == 0
    a.unlink()
    empty = run()
    assert empty["stats"]["documents_total"] == 0
    assert empty["report"]["rows"] == []
    assert not run(render_report=forbidden)["stats"]["changed"]


def test_empty_cold_corpus_is_valid(fixture):
    *_, run = fixture
    result = run()
    assert result["stats"]["changed"]
    assert result["report"]["rows"] == []


def test_corpus_order_filename_order_and_latest_ties(fixture, tmp_path):
    root, _, _, run = fixture
    second = make_root(tmp_path / "a-root")
    write(root, "z.json", "late-name", url="same", fetched_at="2026-12-14")
    write(root, "a.json", "first", url="same", fetched_at="2026-12-14")
    write(second, "b.json", "other-root", url="same", fetched_at="2026-12-14")
    result = run(corpora=[root, second], workers=2)
    assert [r["value"] for r in result["report"]["rows"]] == ["first", "late-name", "other-root"]
    assert result["report"]["latest"]["same"]["value"] == "first"
    # Caller root order is part of the report semantics, even with all cache hits.
    reordered = run(corpora=[second, root])
    assert reordered["stats"]["documents_parsed"] == 0
    assert reordered["report"]["latest"]["same"]["value"] == "other-root"
    removed = run(corpora=[root])
    assert removed["stats"]["documents_deleted"] == 1


def test_raw_replacement_corruption_removal_and_retry(fixture):
    root, cache, output, run = fixture
    write(root, "a.json", "json-value", raw="body.gz")
    raw = root / "raw" / "body.gz"
    raw.write_bytes(gzip.compress(b"original"))
    run()
    raw.write_bytes(gzip.compress(b"replaced"))
    assert run()["report"]["rows"][0]["value"] == "replaced"
    good = stored(cache)
    published = output.read_bytes()
    raw.write_bytes(b"broken compressed data")
    with pytest.raises(gzip.BadGzipFile):
        run()
    assert stored(cache) == good
    assert output.read_bytes() == published
    raw.unlink()
    with pytest.raises(FileNotFoundError):
        run()
    assert stored(cache) == good
    raw.write_bytes(gzip.compress(b"recovered"))
    assert run()["report"]["rows"][0]["value"] == "recovered"


def test_publication_failure_rolls_back_generation_and_retries(fixture):
    root, cache, output, run = fixture
    write(root, "a.json", "old")
    baseline = run()
    good = stored(cache)
    write(root, "a.json", "new")
    write(root, "b.json", "additional")

    def fail(report):
        raise RuntimeError("publisher failed")

    with pytest.raises(RuntimeError, match="publisher failed"):
        run(signature="v2", publish_report=fail)
    assert stored(cache) == good
    assert json.loads(output.read_text()) == baseline["report"]
    result = run(signature="v2")
    assert result["stats"]["documents_parsed"] == 2
    assert result["report"]["rows"][0]["value"] == "new"


def test_post_publication_mutation_restores_previous_report(fixture):
    root, cache, output, run = fixture
    write(root, "a.json", "old")
    run()
    good, previous = stored(cache), output.read_bytes()
    write(root, "a.json", "new")

    def reversible_publish(report):
        output.write_text(json.dumps(report))
        write(root, "a.json", "changed during publication")
        return lambda: output.write_bytes(previous)

    with pytest.raises(CoverageCacheError, match="Corpus changed"):
        run(publish_report=reversible_publish)
    assert output.read_bytes() == previous
    assert stored(cache) == good
    assert run()["report"]["rows"][0]["value"] == "changed during publication"


def test_failed_first_publication_can_retry(fixture):
    root, _, _, run = fixture
    write(root, "a.json", 1)

    def fail(report):
        raise RuntimeError("failed first publish")

    with pytest.raises(RuntimeError):
        run(publish_report=fail)
    assert run()["stats"]["documents_parsed"] == 1


def test_signature_and_force_reparse_every_document(fixture):
    root, _, _, run = fixture
    for i in range(3):
        write(root, f"{i}.json", i)
    run()
    assert run(signature="v2")["stats"]["documents_parsed"] == 3
    assert run(signature="v2")["stats"]["documents_parsed"] == 0
    assert run(signature="v2", force=True)["stats"]["documents_parsed"] == 3


@pytest.mark.parametrize("mutation", ["document", "raw", "new-source", "delete-source"])
def test_mutation_during_parse_fails_closed(fixture, mutation):
    root, cache, output, run = fixture
    source = write(root, "a.json", "old", raw="body.gz")
    raw = root / "raw" / "body.gz"
    raw.write_bytes(gzip.compress(b"initial"))
    run()
    good, published = stored(cache), output.read_bytes()

    def mutating_loader(root, path):
        doc = load(root, path)
        if mutation == "document":
            write(root, path.name, "mutated", raw="body.gz")
        elif mutation == "raw":
            raw.write_bytes(gzip.compress(b"mutated"))
        elif mutation == "new-source":
            write(root, "new.json", 2)
        else:
            source.unlink()
        return doc

    with pytest.raises((CoverageCacheError, FileNotFoundError)):
        run(force=True, load_document=mutating_loader)
    assert stored(cache) == good
    assert output.read_bytes() == published


def test_renderer_mutating_unchanged_dependency_fails_closed(fixture):
    root, cache, _, run = fixture
    write(root, "a.json", "a", raw="body.gz")
    raw = root / "raw" / "body.gz"
    raw.write_bytes(gzip.compress(b"initial"))
    run()
    good = stored(cache)
    write(root, "b.json", "b")

    def mutating_renderer(docs):
        result = render(docs)
        raw.write_bytes(gzip.compress(b"mutation"))
        return result

    with pytest.raises(CoverageCacheError, match="Dependency changed"):
        run(render_report=mutating_renderer)
    assert stored(cache) == good


def test_parallel_spawn_returns_compact_results_and_warm_hits(fixture):
    root, cache, _, run = fixture
    for i in range(7):
        write(root, f"{i}.json", i)
    result = run(workers=2)
    assert result["stats"]["documents_parsed"] == 7
    assert all(row["worker_pid"] != os.getpid() for row in result["report"]["rows"])
    assert "giant_history" not in str(stored(cache))
    assert run(workers=2, load_document=forbidden, render_report=forbidden)["stats"]["cache_hits"] == 7


@pytest.mark.parametrize("missing", ["root", "documents"])
def test_missing_directories_are_not_empty_corpora(fixture, missing):
    root, cache, _, run = fixture
    write(root, "a.json", 1)
    run()
    good = stored(cache)
    directory = root if missing == "root" else root / "documents"
    directory.rename(directory.with_name(directory.name + "-moved"))
    with pytest.raises(CoverageCacheError, match="Missing corpus directory"):
        run()
    assert stored(cache) == good


def test_replaced_documents_directory_invalidates_report(fixture):
    root, _, _, run = fixture
    run()
    (root / "documents").rename(root / "old-documents")
    (root / "documents").mkdir()
    assert run()["stats"]["changed"]


def test_corrupt_cache_raises_explicit_error_without_replacement(fixture):
    root, cache, _, run = fixture
    write(root, "a.json", 1)
    cache.write_bytes(b"this is not SQLite")
    before = cache.read_bytes()
    with pytest.raises(CoverageCacheError, match="SQLite failure"):
        run()
    assert cache.read_bytes() == before


def test_unknown_database_is_rejected(fixture):
    _, cache, _, run = fixture
    with sqlite3.connect(cache) as db:
        db.execute("CREATE TABLE unrelated (value TEXT)")
    with pytest.raises(CoverageCacheError, match="schema"):
        run()


def test_invalid_source_json_preserves_generation(fixture):
    root, cache, _, run = fixture
    path = write(root, "a.json", 1)
    run()
    good = stored(cache)
    path.write_text("{broken")
    with pytest.raises(CoverageCacheError):
        run()
    assert stored(cache) == good


def test_parallel_failure_keeps_previous_generation(fixture):
    root, cache, output, run = fixture
    write(root, "a.json", "a")
    write(root, "b.json", "b", raw="body.gz")
    raw = root / "raw" / "body.gz"
    raw.write_bytes(gzip.compress(b"original"))
    run(workers=2)
    good, published = stored(cache), output.read_bytes()
    write(root, "a.json", "changed")
    raw.write_bytes(b"corrupt")
    with pytest.raises(gzip.BadGzipFile):
        run(workers=2)
    assert stored(cache) == good
    assert output.read_bytes() == published
    raw.write_bytes(gzip.compress(b"repaired"))
    assert run(workers=2)["stats"]["documents_parsed"] == 2


def test_deletion_and_signature_roll_back_on_failed_publish(fixture):
    root, cache, _, run = fixture
    source = write(root, "a.json", 1)
    run()
    good = stored(cache)
    source.unlink()

    def fail(report):
        assert report["rows"] == []
        raise RuntimeError("unpublished deletion")

    with pytest.raises(RuntimeError, match="unpublished deletion"):
        run(signature="v2", publish_report=fail)
    assert stored(cache) == good
    assert run()["stats"]["documents_deleted"] == 1


@pytest.mark.parametrize("state_value", ["[]", "{broken"])
def test_invalid_stored_report_fails_even_on_force(fixture, state_value):
    root, cache, _, run = fixture
    write(root, "a.json", 1)
    run()
    with sqlite3.connect(cache) as db:
        db.execute("UPDATE state SET value=? WHERE key='report'", (state_value,))
    with pytest.raises(CoverageCacheError):
        run(force=True)


def test_missing_initial_root_does_not_create_cache(fixture, tmp_path):
    _, cache, _, run = fixture
    with pytest.raises(CoverageCacheError, match="Missing corpus directory"):
        run(corpora=[tmp_path / "absent"])
    assert not cache.exists()


def test_single_writer_lock_has_bounded_timeout(fixture):
    _, cache, _, run = fixture
    run()
    with sqlite3.connect(cache) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(CoverageCacheError, match="locked"):
            run()
