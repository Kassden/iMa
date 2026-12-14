# HKJC coverage audit

Coverage is a report of captured HKJC evidence, not a scraper or model trainer.
It must not modify `corpus/`, infer missing identities or silently change parser
semantics. The incremental cache is derived and can be rebuilt.

The service watches atomic file publications in `corpus/documents` and `corpus/raw`.
A daily timer and a boot check reconcile missed events. An unchanged invocation
checks file metadata, parses zero captures and preserves the report timestamp.
Raw dependencies, source replacement/deletion, parser helper code and parser
dependency versions invalidate cached summaries. `--force` explicitly rereads and
hash-checks all raw captures. Four spawned workers bound the initial replay;
subsequent refreshes only parse changed captures. RAM is capped at 2 GiB, with no
swap for this service. A 45-minute deadline bounds initial/recovery work.

## Release procedure

Use the existing `venv-r16`; no new packages are required. Copy a source-pinned
candidate containing `ima/`, `scrapper/`, `scripts/` and `deploy/systemd/` into a new
`coverage-release-*` directory beneath `/home/imaopt/acquisition/hkjc-20261002`.
Run `venv-r16/bin/python CANDIDATE/scripts/install_coverage_release.py --apply` as
`imaopt`. The installer overlays the existing `coverage-release-r3` parser package,
preserving its semantics, records hashes and backs up the last report and units.
It preflights actual imports/systemd units and starts a single qualification run.

Wait for `systemctl --user show ima-hkjc-coverage.service -p Result -p ExecMainStatus`
to show success. Read `coverage-state/last-run.json`, check report counts against
the preserved report, and repeat `systemctl --user start ima-hkjc-coverage.service`.
The second run must report `documents_parsed=0` and `report_changed=false`, with an
unchanged report hash and modification time. Then activate normal scheduling:

```sh
systemctl --user enable --now ima-hkjc-coverage.path ima-hkjc-coverage.timer
```

Inspect `systemctl --user status ima-hkjc-coverage.path`,
`systemctl --user list-timers ima-hkjc-coverage.timer` and the journal. An inactive
successful oneshot service between source changes is expected. Inspect cgroup
memory, swap and CPU counters while testing; stats' `peak_self_rss_bytes` measures
the parent only, so use systemd's cgroup accounting for the complete worker set.
Do not test source events by inserting synthetic records into the real corpus;
use separate fixture directories and temporary, uniquely named user units.

## Failure and recovery

Malformed sources, corrupt raw hashes, missing roots, incompatible cache schemas
or concurrent source mutation fail the refresh. The previous report is preserved
until complete atomic publication. SQLite rolls back an uncommitted generation.
Report publication and SQLite commit are separate: a process crash between them
is repaired by retrying from the unchanged cache generation. A source mutation
noticed after publication restores the previous report before retry; no
cross-filesystem snapshot guarantee is claimed. Restore a corrupt cache by renaming it for diagnosis and
running one explicit replay; never remove raw sources to fix derived state.

## Rollback

Stop **only** `ima-hkjc-coverage.path`, `.timer`, `.service`. Read the installation
record in `coverage-backups/TIMESTAMP/installation.json`; point `coverage-current`
back to `previous_release` and restore the backed-up units and report if needed.
Run `systemctl --user daemon-reload`. Keep the old five-minute timer disabled: it
was the incident trigger. An explicit old audit can still be run on demand. Do
not restart the collector, optimizer, Cortex or Solar services for this change.
