"""Exercise the real coverage consumer, including raw HTML and spawned workers."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.audit_official_coverage import compact_document


def invoke(root, output, *extra, success=True):
    result = subprocess.run([sys.executable, "-m", "scripts.audit_official_coverage",
        "--corpus", str(root), "--output", str(output), *map(str, extra)],
        text=True, capture_output=True, timeout=40)
    assert (result.returncode == 0) == success, result.stderr
    return json.loads(result.stdout) if success else result


def capture(root):
    (root / "documents").mkdir(parents=True)
    (root / "raw").mkdir()
    body = b"<html><body>Unavailable official record</body></html>"
    digest = hashlib.sha256(body).hexdigest()
    raw = root / "raw" / f"{digest}.html.gz"
    raw.write_bytes(gzip.compress(body))
    source = root / "documents" / "capture.json"
    source.write_text(json.dumps({"source_url":
        "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx?HorseId=HK_2020_D001",
        "body_hash": digest, "family": "horse", "status": "fetched_unparsed",
        "fetched_at": "2026-12-14T00:00:00Z"}))
    return source, raw


def test_full_incremental_spawn_warm_recovery_and_raw_corruption(tmp_path):
    root = tmp_path / "corpus"
    source, raw = capture(root)
    out, full, cache = tmp_path / "report.json", tmp_path / "full.json", tmp_path / "state/cache.sqlite"
    invoke(root, full, "--reparse-cached")
    result = invoke(root, out, "--reparse-cached", "--cache", cache, "--workers", "2")
    assert result["audit"]["documents_parsed"] == 1
    a, b = json.loads(out.read_text()), json.loads(full.read_text())
    a.pop("updated_at"); b.pop("updated_at")
    assert a == b
    previous, stamp = out.read_bytes(), out.stat().st_mtime_ns
    result = invoke(root, out, "--reparse-cached", "--cache", cache)
    assert result["audit"]["documents_parsed"] == 0
    assert result["audit"]["cache_hits"] == 1
    assert not result["audit"]["report_changed"]
    assert out.stat().st_mtime_ns == stamp
    out.unlink()
    invoke(root, out, "--reparse-cached", "--cache", cache)
    assert out.read_bytes() == previous
    raw.write_bytes(gzip.compress(b"corrupt content"))
    invoke(root, out, "--reparse-cached", "--cache", cache, success=False)
    assert out.read_bytes() == previous
    source.unlink()
    result = invoke(root, out, "--reparse-cached", "--cache", cache)
    assert result["audit"]["documents_deleted"] == 1
    assert json.loads(out.read_text())["coverage"] == []


@pytest.mark.parametrize("option", ["--output", "--cache", "--stats-output"])
def test_never_write_inside_source(tmp_path, option):
    root = tmp_path / "corpus"
    capture(root)
    output = root / "report.json" if option == "--output" else tmp_path / "report.json"
    args = [] if option == "--output" else [option, root / "derived"]
    result = invoke(root, output, *args, success=False)
    assert "outside the source corpus" in result.stderr
    assert not output.exists()


def test_compaction_drops_payload_and_keeps_event_evidence():
    document = {"source_url": "official", "family": "horse", "status": "fetched_parsed",
        "horse_history": ["large"] * 10000,
        "race": {"race_date": "2026-12-14", "race_no": 1, "venue": "ST", "runners": ["large"] * 10000},
        "events": [{"event_date": "2026-12-01", "horse_id": "H1", "published_at": "2026-12-02",
                    "extra_payload": "large" * 10000}]}
    compact = compact_document(document)
    assert "horse_history" not in compact and "runners" not in compact["race"]
    assert "events" not in compact
    assert compact["event_rows"] == 1
    assert compact["event_counts"][0]["counts"]["publication_evidenced_events"] == 1
    assert len(json.dumps(compact)) < 1000
