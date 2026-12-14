"""Read-only coverage audit of captured official documents and immutable snapshots."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import functools
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from scrapy.http import HtmlResponse

from ima.research_storage import storage_writer
from scrapper.research_storage_io import admitted_native_growth, atomic_native_bytes

from scrapper.official_corpus import DAILY_JSON, PARSER_VERSION, canonical_url, event_date, family, now, parse_document


FAMILIES = ("results", "horse", "trackwork", "barrier_trials", "veterinary",
            "veterinary_clearance", "movements", "sectionals", "incidents")


def observed_race_numbers(response, race):
    numbers = {race["race_no"]}
    for href in response.css("a::attr(href)").getall():
        url = canonical_url(href, response.url)
        if not url or family(url) != "results":
            continue
        query = {k.lower(): v for k, v in parse_qsl(urlsplit(url).query)}
        number = query.get("raceno", "")
        if (number.isdigit() and int(number) > 0 and event_date(query.get("racedate", "")) == race["race_date"]
                and query.get("racecourse", "").upper() == race["venue"]):
            numbers.add(int(number))
    return sorted(numbers)


def load_document(root, path, *, reparse=False):
    document = json.loads(Path(path).read_text())
    if reparse:
        url = canonical_url(document["source_url"])
        if not url:
            raise ValueError(f"Nonofficial corpus source: {path}")
        raw = Path(root) / "raw" / f"{document['body_hash']}.html.gz"
        with gzip.open(raw, "rb") as stream:
            body = stream.read()
        if hashlib.sha256(body).hexdigest() != document["body_hash"]:
            raise ValueError(f"Corrupt raw blob: {raw}")
        response = HtmlResponse(url, body=body, encoding="utf8")
        document.update(parse_document(response))
        if document.get("status") == "fetched_parsed" and document.get("race"):
            document["observed_race_numbers"] = observed_race_numbers(response, document["race"])
    return document


def load_documents(roots, reparse=False):
    for root in roots:
        for path in sorted((root / "documents").glob("*.json")):
            yield load_document(root, path, reparse=reparse)


def document_dependencies(root, document):
    """Raw blob metadata invalidates cached summaries even without a new document."""
    digest = document.get("body_hash")
    if digest:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid corpus body hash")
        return [Path(root) / "raw" / f"{digest}.html.gz"]
    return []


def season(date):
    year = int(date[:4])
    start = year if int(date[5:7]) >= 9 else year - 1
    return f"{start}-{start + 1}"


def compact_document(document):
    """Retain report evidence, never complete horse histories, runners or HTML."""
    result = {k: document[k] for k in ("source_url", "family", "status", "fetched_at",
        "observed_race_numbers", "date_candidates", "next_page", "parse_error", "error") if k in document}
    race = document.get("race", {})
    if race:
        result["race"] = {k: race[k] for k in ("race_date", "venue", "race_no") if k in race}
    groups = defaultdict(Counter)
    events = document.get("events", [])
    try:
        result["event_rows"] = len(events)
        for event in events:
            key = (event.get("event_family", document["family"]), season(event["event_date"]), event.get("venue", "unknown"))
            counts = groups[key]
            counts["parsed_events"] += 1
            counts["identity_resolved_events" if event.get("horse_id") else "identity_unresolved_events"] += 1
            counts["publication_evidenced_events" if event.get("published_at") else "publication_unknown_events"] += 1
        result["event_counts"] = [{"family": f, "season": s, "venue": v, "counts": dict(c)}
                                  for (f, s, v), c in sorted(groups.items())]
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # Old captures are superseded before event aggregation. Defer semantic
        # errors until latest selection so discarded history cannot break it.
        result["event_error"] = f"{type(exc).__name__}: {exc}"
    return result


def audit(documents, snapshot=None):
    return audit_compact((compact_document(d) for d in documents), snapshot)


def audit_compact(documents, snapshot=None):
    # Keep one latest capture per URL; old parser revisions are not extra coverage.
    latest = {}
    for document in documents:
        key = document["source_url"]
        if key not in latest or document.get("fetched_at", "") > latest[key].get("fetched_at", ""):
            latest[key] = document
    groups = defaultdict(Counter)
    streams = defaultdict(dict)
    census, gaps, meetings = {}, [], {}
    for document in latest.values():
        if "event_error" in document:
            raise ValueError(document["event_error"])
        family = document["family"]
        url = document["source_url"]
        query = {k.lower(): v for k, v in parse_qsl(urlsplit(url).query)}
        race = document.get("race", {})
        date = race.get("race_date")
        venue = race.get("venue", "unknown")
        if document["status"] == "fetched_parsed" and race:
            meeting = meetings.setdefault((date, venue), {"observed": set(), "parsed": set(), "sources": set()})
            meeting["parsed"].add(race["race_no"])
            meeting["observed"].update(document.get("observed_race_numbers", [race["race_no"]]))
            meeting["sources"].add(url)
        # A requested event date is not sufficient evidence for accepted coverage.
        group = groups[(family, season(date) if date else "unknown", venue, "all")]
        group["fetched_pages"] += 1
        group[document["status"]] += 1
        for entry in document.get("date_candidates", []):
            census[entry["date"]] = entry
        match = DAILY_JSON.fullmatch(urlsplit(url).path)
        if match:
            page = int(query["pagenum"])
            streams[match[1]][page] = document
        for event in document["event_counts"]:
            groups[(event["family"], event["season"], event["venue"], "all")].update(event["counts"])
        if document["status"] in {"fetched_unparsed", "scope_denied", "request_error", "denied", "http_error"}:
            gaps.append({"family": family, "source_url": url, "reason": document["status"],
                         "details": document.get("parse_error", document.get("error"))})
    pagination = []
    for date, pages in sorted(streams.items()):
        cursor, visited = 1, set()
        complete = False
        while cursor in pages and cursor not in visited:
            visited.add(cursor)
            row = pages[cursor]
            if row["status"] not in {"fetched_parsed", "parsed_empty_table"} or "next_page" not in row:
                break
            cursor = row["next_page"]
            if cursor == 0:
                complete = True
                break
        item = {"date": date, "pages_captured": len(pages), "chain_pages": len(visited),
                "complete": complete, "next_missing_or_invalid_page": None if complete else cursor,
                "rows": sum(p["event_rows"] for p in pages.values()),
                "completeness_scope": "captured pagination chain only; source can publish later updates"}
        pagination.append(item)
        if not complete:
            gaps.append({"family": "trackwork", "date": date,
                         "reason": "incomplete_official_json_pagination", "page": cursor})
    if snapshot:
        manifest = json.loads((snapshot / "manifest.json").read_text())
        for name, digest in manifest["files"].items():
            with (snapshot / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Snapshot hash mismatch: {name}")
        summary = {k: manifest[k] for k in ("races", "rows", "horses", "date_min", "date_max",
                   "feature_rows", "feature_races", "events_used_in_historical_features")}
        summary["feature_attrition_rows"] = summary["rows"] - summary["feature_rows"]
        summary["benter_gaps"] = manifest["benter_gaps"]
    else:
        summary = None
    for family in FAMILIES:
        if not any(key[0] == family for key in groups):
            gaps.append({"family": family, "reason": "no_captured_family_documents_or_events"})
    matrix = [{"family": f, "season": s, "venue": v, "cohort": c,
               "expected_count": None, "denominator_status": "official_universe_not_established",
               **dict(counts)} for (f, s, v, c), counts in sorted(groups.items())]
    meeting_coverage = []
    for (date, venue), meeting in sorted(meetings.items()):
        missing = sorted(meeting["observed"] - meeting["parsed"])
        meeting_coverage.append({"date": date, "venue": venue,
            "source_observed_race_numbers": sorted(meeting["observed"]),
            "parsed_race_numbers": sorted(meeting["parsed"]), "missing_observed_race_numbers": missing,
            "source_urls": sorted(meeting["sources"]),
            "scope": "observed official meeting navigation only; not exhaustive historical fixture census"})
        if missing:
            gaps.append({"family": "results", "date": date, "venue": venue,
                         "reason": "missing_source_observed_meeting_races", "race_numbers": missing})
    return {"updated_at": now(), "parser_version": PARSER_VERSION,
            "policy": "read-only; no guessed venue/identity/publication; no optimizer mutation",
            "snapshot": summary, "coverage": matrix, "daily_streams": pagination,
            "meeting_coverage": meeting_coverage,
            "date_candidates": list(sorted(census.values(), key=lambda r: r["date"])),
            "date_census_status": "not exhaustive; null venue is unresolved, not no meeting",
            "gaps": gaps}


@storage_writer(stage='coverage_report',output=lambda a:Path(a['output']).parent,
    estimate=lambda a:64*1024+len(a['payload']))
def publish_report_bytes(output,payload):
    output=Path(output)
    current=output.parent
    missing=0
    while not current.exists():
        missing+=1
        current=current.parent
    with admitted_native_growth(output.parent,bytes_required=0,inodes_required=missing):
        output.parent.mkdir(parents=True,exist_ok=True)
    atomic_native_bytes(output,payload)


def publish_report(output, report):
    publish_report_bytes(output, json.dumps(report, indent=2).encode())


def parser_signature(reparse, snapshot=None):
    from importlib.metadata import version
    from scrapper import official_corpus
    digest = hashlib.sha256()
    # Include all report rules, constants and helper functions, not only parser code.
    digest.update(Path(__file__).read_bytes())
    parser_root = Path(official_corpus.__file__).parent
    for source in sorted(parser_root.rglob("*.py")):
        digest.update(str(source.relative_to(parser_root)).encode())
        digest.update(source.read_bytes())
    digest.update(json.dumps({name: version(name) for name in ("scrapy", "parsel", "lxml")}, sort_keys=True).encode())
    digest.update(str(bool(reparse)).encode())
    if snapshot:
        # Snapshot verification is a separate optional full read; never cache it silently.
        raise ValueError("--snapshot requires the noncached full audit")
    return digest.hexdigest()


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, action="append", required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reparse-cached", action="store_true", help="Hash-check and reparse raw without modifying captured documents")
    parser.add_argument("--cache", type=Path, help="Derived incremental summary SQLite cache, outside the corpus")
    parser.add_argument("--force", action="store_true", help="Explicitly replay all source documents")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5), help="Bounded source parsing processes")
    parser.add_argument("--stats-output", type=Path, help="Atomic operational statistics, outside watched source directories")
    args = parser.parse_args()
    if args.cache and args.snapshot:
        parser.error("--snapshot and --cache cannot be combined; run a separate explicit full snapshot audit")
    source_roots = [root.resolve() for root in args.corpus]
    for output in (args.cache, args.output, args.stats_output):
        if output and any(output.resolve().is_relative_to(root) for root in source_roots):
            parser.error("Report, cache and stats must be outside the source corpus")
    published = {"changed": False}
    def publisher(report):
        expected = json.dumps(report, indent=2).encode()
        previous = args.output.read_bytes() if args.output.exists() else None
        if previous == expected:
            return
        publish_report(args.output, report)
        published["changed"] = True
        def rollback():
            if previous is None:
                args.output.unlink(missing_ok=True)
            else:
                publish_report_bytes(args.output, previous)
            published["changed"] = False
        return rollback
    if args.cache:
        current = args.cache.parent
        missing = 0
        while not current.exists():
            missing += 1
            current = current.parent
        with admitted_native_growth(args.cache.parent, bytes_required=0, inodes_required=missing):
            args.cache.parent.mkdir(parents=True, exist_ok=True)
        from ima.hkjc_coverage_cache import refresh
        outcome = refresh(source_roots, args.cache, parser_signature(args.reparse_cached),
            load_document=functools.partial(load_document, reparse=args.reparse_cached),
            compact_document=compact_document, dependency_paths=document_dependencies,
            render_report=audit_compact, publish_report=publisher, force=args.force, workers=args.workers)
        report, stats = outcome["report"], outcome["stats"]
    else:
        report = audit(load_documents(source_roots, args.reparse_cached), args.snapshot)
        publisher(report)
        stats = {"mode": "full"}
    stats.update(report_changed=published["changed"], duration_seconds=time.monotonic() - started)
    stats["peak_self_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if args.stats_output:
        publish_report(args.stats_output, stats)
    print(json.dumps({"output": str(args.output), "groups": len(report["coverage"]),
                      "gaps": len(report["gaps"]), "daily_streams_count": len(report["daily_streams"]),
                      "audit": stats}, indent=2))


if __name__ == "__main__":
    main()
