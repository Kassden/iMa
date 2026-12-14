# HKJC coverage audit repair

## GOAL
Replace the repeating full-corpus HKJC coverage audit with a bounded incremental, source-triggered service that preserves the report and raw corpus, ships reviewed code, and runs successfully on cortex-server.
Original request: "$megaskill solve this" refers to ima-hkjc-coverage.service continuously reprocessing unchanged HKJC captures, using its RAM limit and swap.
Requirements: R1 baseline/preservation -> 1.1; R2 incremental equivalent reporting -> 2.1; R3 verified source-driven deployment -> 3.1.

## Acceptance Criteria
- Preserve source captures, parser semantics, report schema, meeting/pagination gaps, latest-capture rules and unrelated services.
- Full and incremental results agree on representative captured fixtures. A warm unchanged run reads/parses zero source documents, preserves the published report bytes/mtime and finishes promptly.
- Changes, deletions, raw-blob replacement, parser upgrades and failed publication are handled without publishing misleading/partial coverage.
- Coverage runs on source changes plus a daily cheap reconciliation guard, not every five minutes. Source/output paths do not create a watcher loop.
- Actual server cold run completes, second run is a no-op, watcher activation is exercised against an isolated real systemd fixture, observed memory is bounded and swap is disabled for this service.
- Independent review passes current sources; commit and push the repair branch, deploy and read back actual units and report. Merge only after passing checks if existing repository authorization/CI permits.

## Runtime Contract
Schema 2 task hkjc-coverage-incremental-20261214; session 01a115c7-2110-7450-b084-2472868d1d14. Continuation owner: manual executor. Native closure required and exposed. No native persistent Goal requested. Acceptance reports and source hashes live under .mega/coverage-repair. Independent review includes full-goal-completeness and correctness/preservation. Bind native task observations without claiming full prompt/Stop coverage.

## Decision Record Policy
Record SQLite compact-cache and systemd.path/daily-guard choices, alternatives, adversarial checks and rollback. Actual reviewer owns independent assessment. Collect and close owned children through real native close receipts.

## Research
Existing mechanisms: audit_official_coverage, atomic report publication, collector atomic document replacement. Standard-library SQLite and concurrent.futures avoid new services/dependencies.
Official guidance: https://www.freedesktop.org/software/systemd/man/252/systemd.path.html and https://www.sqlite.org/atomiccommit.html.

## Root-Cause Baseline
Evidence: five-minute OnUnitActiveSec timer; last completed audit used 26m52 CPU over 1h22m wall time, hit 1G RAM and 2.3G peak swap. Latest in-flight invocation again hit 1G and 1.6G swap. CLI reparses all cached HTML, and audit retains full latest documents including unrelated horse histories.
Proven causes: unconditional raw reparsing, retaining oversized page objects, repeat scheduling independent of source changes. Likely additional cause: swap thrashing amplifies CPU quota delay. Missing evidence: no profiler attribution for every parser family; do not invent one.
Mutation boundary: capture hashes/units/logs first, then stop only this audit and timer to reduce active harm; last completed report remains. No collector/raw/optimizer/Cortex/Solar changes.
Remediation mapping: compact aggregation fixes resident growth, transactional cache limits parsing to changed inputs, source watches remove unconditional repeat work, explicit swap cap prevents recurrence of service swap thrashing.
Not done if only disabling the service, raising RAM, or passing fixtures without a working deployed replacement.

## SOTA, Standards, And Best Practices
Use native systemd path activation and daily reconciliation; SQLite transactions and a single cache writer; bounded process workers for first parse; atomic report writes. Prefer these mature mechanisms over a custom daemon, broker or new framework. Reject simply raising MemoryMax or changing the timer to another frequent full reparse. Preserve previous report and cache generation on parse/publication failures.

## Dependency and Tooling Preflight
Tools: Python stdlib, existing Scrapy/lxml acquisition environment, pytest, systemd user units, Tailscale SSH and git/GitHub CLI. No install is needed on server. Local existing project venv supplies test dependencies; install or repair a task-local environment if required. Browser/runtime binaries: none; this is a service/CLI change. Real blockers: unavailable SSH authentication or dependencies incompatible with captured parser, to be diagnosed directly rather than assumed.

## Deterministic Real-User Test
Entry point: python -m scripts.audit_official_coverage --corpus ROOT --output coverage.json --cache STATE --reparse-cached.
User workflow: publish an official cached capture; observe coverage refresh; repeat without changes and observe zero parsing and unchanged output; remove/replace a source and observe refreshed counts; force refresh for explicit full integrity replay.
Stable inputs: existing HKJC test HTML/JSON fixtures and isolated server corpus. User-observable assertions: correct coverage/gaps, operational stats, successful unit, bounded RAM/no swap, inactive quiet service after completion.
Commands: targeted pytest; real server CLI cold/warm runs; systemctl/journal readback; isolated .path activation test.

## Fulfillment and Readback Proof
Final user-visible result: report continues updating from source changes without continually reparsing an unchanged archive. Required mutation: reviewed code and only ima-hkjc-coverage service/path/timer definitions plus derived cache/status files.
Readback: full corpus coverage report, cache statistics, unit files, process/memory counters, timer schedule and fixture watcher transitions. Source corpus identities and previous report remain protected during cutover.
Not done conditions: stale report, stopped-only replacement, zero-source silent success, publication/cache inconsistency, overlapping source writes, missing actual watcher proof or absent independent review.

## Armageddon Mode
Large runtime surface with preserved acquisition semantics. Edge cases: latest URL supersession and ties, deleted docs, raw replacement/corruption, parser invalidation, missing roots, cache failure, interrupted publication, simultaneous writers, missing output and source updates while an audit is active. Must-fix: wrong counts, lost history, no-op reparsing, unbounded memory or watcher self-trigger. Record real failure/recovery checks.

## Generality Guardrail
Reuse audit aggregation and report publisher. Add one focused incremental cache used by this CLI rather than a generic job platform. Recurrence is high because source acquisition is repeated; this is not a one-off timer workaround. Immutable per-source summaries and standard OS scheduling are the general mechanism.

## Ordered State and Dashboard
State/evidence: .mega/state.jsonl and .mega/evidence.jsonl; task reports .mega/coverage-repair. No unrelated dashboard work; canonical Markdown is the execution plan. Record baseline, edits, tests, review, commit/push, deployment and readback. A generated plan dashboard, if produced by tooling, is only a read view.

## Regression Guardrails
- Planned edit surface: scripts/audit_official_coverage.py; ima/hkjc_coverage_cache.py; coverage-focused tests; deploy/systemd coverage units; focused deployment/readback helpers and this plan. Live release only for coverage; preserve its deployed official_corpus parser bytes.
- Protected behaviors: raw corpus read-only; report fields/coverage policies; deterministic model campaigns and dataset identities untouched; no other application/service changes.
- Likely consumers: coverage.json readers, acquisition operator, systemd path/timer, future coverage invocations.
- Damage radius: Large, persisted report and live scheduling, several consumers, reversible code/unit cutover; derived cache may be rebuilt while prior report stays intact.
- Branch strategy: Dedicated branch fix/hkjc-coverage-incremental-20261214 in isolated worktree /Users/milkingthesun/Projects/iMa-hkjc-coverage; original main worktree and its untracked files remain untouched.
- Proof plan: actual baseline, deterministic equivalence/failure tests, independent current-source review, server corpus first/warm audit, unchanged-source metadata, real .path fixture and quiet-state unit readback.

## Phase 1: Baseline
### Subphase 1.1: Root cause and preservation
- Commit: Capture plan and scoped baseline.
- Tests: Verify unit settings, source/report identities and compact aggregation requirements.
- Success Criteria: Evidence explains repeated work and swapping; only coverage audit/timer paused; source and previous report preserved.
- Planned Touch Files: docs/HKJC_COVERAGE_REPAIR_PLAN.md; .mega/coverage-repair/baseline.json.
- Checklist:
  - [ ] Record actual failure baseline and protected source state.
  - [ ] Pin the repair contract and architecture decision.

## Phase 2: Incremental implementation
### Subphase 2.1: Equivalent bounded incremental audit
- Commit: Implement compact report aggregation and transactional per-source cache with meaningful tests.
- Tests: Full/incremental equivalence, no-op, changes/deletions, parser invalidation, dependency corruption, publication rollback and bounded concurrency.
- Success Criteria: Correct report; unchanged inputs trigger zero source parses and no report rewrite; failures preserve last complete report/cache.
- Planned Touch Files: scripts/audit_official_coverage.py; ima/hkjc_coverage_cache.py; tests/test_hkjc_coverage_cache.py; tests/test_official_coverage.py.
- Checklist:
  - [ ] Implement and test incremental reporting and safe publication.
  - [ ] Obtain independent correctness and scope review.

## Phase 3: Verified rollout
### Subphase 3.1: Source-driven live service
- Commit: Ship coverage-specific units and deployment/runbook with live proof.
- Tests: systemd validation, isolated real event-trigger fixture, whole corpus first run, unchanged second run, report/cache readback, no swap, quiet watcher and daily timer.
- Success Criteria: Reviewed code pushed, replacement installed and successfully completed on server; legacy five-minute schedule removed; source changes trigger work without self-triggering.
- Planned Touch Files: deploy/systemd/ima-hkjc-coverage.service; deploy/systemd/ima-hkjc-coverage.path; deploy/systemd/ima-hkjc-coverage.timer; focused deployment helper and runbook.
- Checklist:
  - [ ] Deploy and prove real cold/warm/event-driven behavior.
  - [ ] Close owned children; qualify actual outcomes and final gate.
