"""Install an unpacked, coverage-only release as imaopt; never modify the corpus.

Run on cortex-server from the unpacked candidate release, with --apply. Keeps the
previous parser and report, backs up units, and starts one qualification run.
Enable the path and daily guard only after that run has completed successfully.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/home/imaopt/acquisition/hkjc-20261002"))
    parser.add_argument("--preserve-legacy-parser", action="store_true",
                        help="Overlay coverage-release-r3 scrapper/ instead of candidate scrapper/")
    parser.add_argument("--apply", action="store_true", required=True)
    args = parser.parse_args()
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    base, release = args.base.resolve(), Path(__file__).resolve().parents[1]
    legacy = base / "coverage-release-r3"
    if not release.is_relative_to(base) or release == legacy:
        parser.error("Candidate must be a separate release beneath the acquisition base")
    units = Path.home() / ".config/systemd/user"
    names = [f"ima-hkjc-coverage.{suffix}" for suffix in ("service", "path", "timer")]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = base / f"coverage-backups/{stamp}"
    backup.mkdir(parents=True)
    for name in names:
        if (units / name).exists():
            shutil.copy2(units / name, backup / name)
    shutil.copy2(base / "coverage.json", backup / "coverage.json")
    link = base / "coverage-current"
    prior = str(link.resolve()) if link.exists() else str(legacy)
    if args.preserve_legacy_parser:
        for source in (legacy / "scrapper").rglob("*.py"):
            target = release / "scrapper" / source.relative_to(legacy / "scrapper")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if args.preserve_legacy_parser:
        assert digest(release / "scrapper/official_corpus.py") == digest(legacy / "scrapper/official_corpus.py")
    metadata = {"previous_release": prior, "candidate": str(release),
        "parser_sha256": digest(release / "scrapper/official_corpus.py"),
        "preserved_legacy_parser": bool(args.preserve_legacy_parser),
        "previous_report_sha256": digest(backup / "coverage.json"),
        "release_files": {str(p.relative_to(release)): digest(p)
            for directory in ("ima", "scrapper", "scripts", "deploy/systemd")
            for p in (release / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts}}
    (backup / "installation.json").write_text(json.dumps(metadata, indent=2))
    # Preflight actual imports before changing the running unit definition.
    python = base / "venv-r16/bin/python"
    subprocess.run([str(python), "-m", "scripts.audit_official_coverage", "--help"], cwd=release, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["systemd-analyze", "--user", "verify", *map(str,
        (release / "deploy/systemd" / name for name in names))], check=True)
    for name in ("ima-hkjc-coverage.timer", "ima-hkjc-coverage.path"):
        if (units / name).exists():
            subprocess.run(["systemctl", "--user", "stop", name], check=True)
    subprocess.run(["systemctl", "--user", "stop", "ima-hkjc-coverage.service"], check=True)
    for name in names:
        shutil.copy2(release / "deploy/systemd" / name, units / name)
    pending = base / "coverage-current.next"
    pending.symlink_to(release)
    pending.replace(link)
    (base / "coverage-state").mkdir(exist_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "reset-failed", "ima-hkjc-coverage.service"], check=True)
    subprocess.run(["systemctl", "--user", "start", "--no-block", "ima-hkjc-coverage.service"], check=True)
    print(json.dumps({"backup": str(backup), "release": str(release), "qualification_started": True}))


if __name__ == "__main__":
    main()
