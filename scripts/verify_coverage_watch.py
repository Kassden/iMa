"""Real systemd path canary on an isolated corpus; never write production captures."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    release = Path(__file__).resolve().parents[1]
    base = release.parent
    fixture = Path(tempfile.mkdtemp(prefix="coverage-watch-canary-", dir=base))
    corpus = fixture / "corpus"
    for name in ("documents", "raw"):
        (corpus / name).mkdir(parents=True, exist_ok=True)
    unit = fixture.name
    units = Path.home() / ".config/systemd/user"
    python = base / "venv-r16/bin/python"
    service = f"""[Service]
Type=oneshot
WorkingDirectory={release}
Environment=OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ExecStartPre=/usr/bin/sleep 2
ExecStart={python} -m scripts.audit_official_coverage --corpus {corpus} --output {fixture}/report.json --cache {fixture}/cache.sqlite --stats-output {fixture}/stats.json --reparse-cached --workers 2
MemoryMax=2G
MemorySwapMax=0
CPUQuota=200%
TimeoutStartSec=3min
"""
    watch = f"""[Path]
PathChanged={corpus}/documents
PathChanged={corpus}/raw
Unit={unit}.service
"""
    ctl = lambda *args: subprocess.run(["systemctl", "--user", *args], check=True, capture_output=True, text=True).stdout
    def properties():
        return dict(line.split("=", 1) for line in ctl("show", f"{unit}.service",
            "-p", "InvocationID", "-p", "ActiveState", "-p", "Result", "-p", "MemoryPeak",
            "-p", "MemorySwapPeak", "-p", "CPUUsageNSec").splitlines())
    def await_count(count, previous=None):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            props = properties()
            stats = fixture / "stats.json"
            if stats.exists() and props["ActiveState"] == "inactive" and props["Result"] == "success":
                value = json.loads(stats.read_text())
                if value["documents_total"] == count and props["InvocationID"] != previous:
                    return props | {"stats": value}
            time.sleep(0.5)
        raise RuntimeError(f"Watcher failed to reach {count} captures: {properties()}")
    result = {}
    try:
        (units / f"{unit}.service").write_text(service)
        (units / f"{unit}.path").write_text(watch)
        ctl("daemon-reload")
        ctl("start", f"{unit}.service")
        initial = await_count(0)
        ctl("start", f"{unit}.path")
        body = b"<html><body>Official fixture unavailable</body></html>"
        digest = hashlib.sha256(body).hexdigest()
        raw = corpus / "raw" / f"{digest}.html.gz"
        raw.write_bytes(gzip.compress(body))
        source = corpus / "documents/capture.json"
        pending = fixture / "capture.pending"
        pending.write_text(json.dumps({"source_url": "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx?HorseId=HK_2020_D001",
            "body_hash": digest, "family": "horse", "status": "fetched_unparsed", "fetched_at": "2026-12-14T00:00:00Z"}))
        pending.replace(source)
        added = await_count(1, initial["InvocationID"])
        assert added["stats"]["documents_parsed"] == 1
        before = properties()
        stamp = (fixture / "report.json").stat().st_mtime_ns
        time.sleep(6)
        after = properties()
        assert before == after, (before, after)
        assert (fixture / "report.json").stat().st_mtime_ns == stamp
        source.unlink()
        removed = await_count(0, added["InvocationID"])
        assert removed["stats"]["documents_deleted"] == 1
        assert json.loads((fixture / "report.json").read_text())["coverage"] == []
        result = {"passed": True, "fixture": str(fixture), "initial": initial,
                  "source_addition": added, "quiet_state": after, "source_deletion": removed}
    finally:
        failures = []
        for suffix in ("path", "service"):
            name = f"{unit}.{suffix}"
            stop = subprocess.run(["systemctl", "--user", "stop", name], capture_output=True, text=True)
            state = subprocess.run(["systemctl", "--user", "show", name, "-p", "ActiveState", "--value"], capture_output=True, text=True)
            if stop.returncode or state.returncode or state.stdout.strip() not in {"inactive", "failed"}:
                failures.append({"unit": name, "stop": stop.returncode, "state": state.stdout, "error": stop.stderr})
            else:
                (units / name).unlink(missing_ok=True)
        ctl("daemon-reload")
        if failures:
            raise RuntimeError(f"Canary cleanup failed: {failures}")
    (fixture / "proof.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
