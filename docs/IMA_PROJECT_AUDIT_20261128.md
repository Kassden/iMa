# IMA Project Audit

Date: 2026-11-28, Hong Kong time. Audit only; no remediation, deployment, restart, purge, training or paid inference was authorized or performed.

## Verdict

**The pipeline is materially underperforming its intended autonomous-research contract. There are concrete engineering mechanisms suppressing useful work. The evidence does not establish deliberate interference or an intent to protect a competing model.**

The strongest operational failure is a coupled control stall: a rigid, still-enabled 80/20 lane sequence prevents dispatching authorized experiments, while an unresolved rejected API request prevents the planner from supplying the missing lane. This explains idle time, not whether the scientific method is learning. For the user's clarified concern, the primary issues are reproducible result comparisons, incremental experiments against the strongest pipeline, and complete feature-merit feedback. Restarting the controller would not solve those issues.

Scientific correctness also needs work before expanding search: historical-window semantics are wrong in the current strict dataset, some older feature/inference paths violate availability or feature meanings, and reusable feature feedback loses its build linkage. More trials alone will not repair those problems.

## Scientific Results And The Self-Learning Contract

The user clarified that the audit must prioritize result regression and the unfulfilled self-learning system, not merely present service state. This section supersedes any impression that unblocking processes is the principal remedy.

### Did Predictive Quality Actually Regress?

Comparing the historical 2.149415 and current 2.172946 headline losses does not isolate regression: their evaluated races differ. Instead, this audit read both saved prediction files, verified their recorded hashes, and joined complete race fields and labels.

| Saved forecast | Original scored period | Original scored races |
| --- | --- | ---: |
| Older selected V7 model | September 13, 2023 to May 18, 2025 | 1,502 |
| Newer selected clean R15 model | May 22, 2024 to April 12, 2026 | 1,515 |

There are **830 common races, across 87 meeting dates**, from May 22, 2024 to May 18, 2025. All 830 have identical runner rosters and winner labels. Recorded market probabilities are exactly identical between files on these races.

| On Those Same 830 Races | Race-Mean Log Loss |
| --- | ---: |
| Older model | 2.130777940 |
| Newer model | 2.128695121 |
| Recorded market, either file | 1.969858385 |

The newer forecast is lower by **0.002082819 nats/race, about 0.098%**, not the apparent large regression. An exploratory equal-meeting-weight bootstrap difference is -0.001396 with interval [-0.012792, +0.010365], spanning zero. That interval estimates a different, meeting-equal-weight quantity from the race-weighted table; it is not a formal confirmation interval for the headline delta.

**Conclusion: meaningful improvement is not established; a material regression between these two forecasts is not demonstrated on their shared scored races either.** This is not a controlled causal experiment: configured protocol parameters are identical, but datasets, realized fold populations, model training cutoffs and training histories differ. Both forecasts were already selected on exposed development data. No claim of untouched generalization follows.

The current dataset reaches October 7, 2026, but this selected prediction file stops April 12. `fold_selection=latest` selects the last complete generated folds, not necessarily a score window ending at the last available race: see [fold construction](../ima/research_evaluation.py#L78). Thus the research headline does not test the current September/October season. That is a real limitation of evaluation relevance, independent of controller uptime.

Worse individual new trials also do not mean the retained champion regressed. Ablations and exploratory failures are expected. The failure would be promoting a worse candidate, losing the earlier model, comparing incomparable populations, or failing to use negative results to guide the next experiment.

### Is It A Self-Learning Loop?

**It is partially adaptive agent-assisted AutoML, not a demonstrated complete autonomous scientific-learning loop.** Calling it wholly deterministic would also be inaccurate.

| Layer | What Is Actually Supported Or Observed | What It Does Not Prove |
| --- | --- | --- |
| Model fitting | Real fitted model parameters and race-aware likelihoods | The research strategy improves over time |
| Optuna | Persistent ask/tell parameter search within declared programs | New feature meanings, useful hypothesis selection or cross-pipeline transfer |
| LLM planning | 24 accepted decisions; parent-linked feature formulas, transforms, datasets and graph proposals | A coherent, complete merit/learning cycle |
| Feature creation | Six candidate manifests; seven completed inline-definition attempts and two discovery attempts | Paired incremental merit stored back against the reusable build |
| Trial memory | Hypotheses, trial outcomes and some parent deltas are persisted | Every prior negative/control is available and used correctly at proposal time |
| Feature-merit memory | Typed lifecycle/outcome/promotion tools exist | The running campaign reliably populates their paired evidence |
| Champion transfer | Shared prediction graphs and transfer APIs exist | The agent systematically tests discoveries in the strongest unchanged pipeline |
| Later evaluation | Confirmation/meeting-study tools exist | A completed autonomous cycle with locked later evidence and justified adoption |

The relevant meaning of self-learning is **results change the next research decisions through persistent, correctly linked evidence**. It does not require retraining the LLM's weights or generating arbitrary Python in production. It also does not require every experiment to improve the score.

### Where The Learning Mechanism Breaks

1. **Feature results are not consistently converted into reusable merit.** F04 identifies the broken build/outcome binding. There is a second integration gap: [the campaign linker](../ima/research_lifecycle.py#L229) calls `record_model_outcome(...)` without its `baseline` argument. [The outcome API](../ima/feature_lifecycle.py#L644) only marks paired evidence when that baseline is supplied and its comparison contract matches. [Promotion ranking](../ima/feature_promotion.py#L149) requires paired evidence. Therefore simply repairing the missing build ID would still not complete that merit-ranking route. External paired screen/transfer workflows exist, but they are not automatically established by this trial callback.
2. **Most executed work targets the mandated classical lane rather than incremental improvements to the strongest system.** R15 completed 31 Benter-lane and eight experimental-lane fits. The strong reference is a Benter/boosted pool, yet only one standalone boosted reference completed; completed hypotheses include repeated pure-Benter replacements of that pool. Such ablations are useful controls, but removing the boosted component while adding features does not isolate those features' value in the champion.
3. **The strongest remaining hypotheses are not equivalent to the most completed trials.** Probit and discovery preparations timed out without scientific outcomes; several pooled transfers remained undispatched. Their absence cannot be interpreted as evidence that classical tuning was superior.
4. **Comparisons do not automatically bridge dataset changes.** Each correctly distinct evaluation contract gets a separate champion, but no displayed scalar reconciles old/new model performance on a common population. This audit had to construct the 830-race comparison explicitly. The planner needs both contract-native results and explicit paired bridge evaluations, not a forced globally comparable number.
5. **Negative outcomes must retain their meaning.** A feature tested with a changed estimator/graph is a joint experiment, not proof that the feature is bad. A timeout is untested work, not a rejected scientific hypothesis. Missing history is not zero activity. These distinctions are necessary for useful memory, not cosmetic MLflow naming.

Within this campaign, 32 completed child-parent comparisons share scored-population, protocol-hash and probability-basis identities: four children have lower scalar loss and 28 higher. These include repeated trials, ablations and multi-axis changes, so this is **not a scientific success rate**. Two inline-feature children have tiny negative deltas against weaker linear parents, roughly -0.0000105 and -0.0000295; neither establishes improvement of the strong pooled champion. The crucial question is whether a result changes a justified follow-up, not whether the database contains many runs.

### What The Corrected System Must Demonstrate

The target behavior is one accountable loop:

```text
diagnose champion errors on declared development populations
    -> propose a falsifiable hypothesis with an exact comparison
    -> create features / dataset / component or pool variant
    -> execute against a frozen, appropriate control
    -> calculate paired incremental outcome and uncertainty
    -> update reusable hypothesis and feature-merit memory
    -> choose the next experiment from that evidence
    -> freeze promising candidates for separate later evaluation
```

The highest-value scientific changes are:

- Fix feature semantics and create a versioned scientific reference; retain old forecasts and bridge comparisons. Do not treat cleaner data as a guaranteed score improvement.
- Complete the build-to-model-to-paired-control linkage, including baseline identities, then prove that the next planner input actually changes.
- Make pure-model ablations explicit controls. Test feature additions on the intact champion first when claiming champion improvement; isolate model/feature/pool changes before interpreting causes.
- Let the agent allocate work from evidence instead of enforcing the removed 80/20 sequence. Explicitly allow boosted-component tuning, graph changes, feature creation/reuse, target changes and abandonment of unproductive directions through qualified existing execution paths.
- Use development diagnostics on declared later/recent windows, then freeze promising candidates before independent temporal confirmation. Do not convert repeated development improvements into confirmed market edge.

Acceptance is a traceable multi-cycle example, not a process-start screenshot: one created feature is evaluated against the champion, receives a persistent paired outcome, influences a subsequent proposal or rejection, transfers to another compatible pipeline when justified, and reaches appropriately labelled later evaluation. Include a genuine negative example. No numerical gain may be promised in advance, but the closed learning mechanism must actually operate without a human repairing its records or choosing every next step.

Restarting the service without these scientific changes would produce **more experiments, not proof of more learning**.

## Scope And Evidence Standard

- Local source: `56bfb3e3a8933a45986e614976655918a7b85beb`, merged `main`; no tracked modifications at audit start.
- Live research: own-user `imaopt@100.95.24.121`, `ima-storage-champion.service`, source-pinned revision `9d64fcd14d7ccedc1238ce4c80687350f75f0ea0`.
- Current campaign: `/home/imaopt/research-v2/canaries/continuing-storage-champion-9d64fcd14d7c-20261029-r15/agentic_v7_clean_storage_champion_20261029_r15`.
- Inspected acquisition, feature construction, dataset registry, targets, models, transforms, graph/pool composition, Optuna, planner context/admission, execution, resource/storage management, tracking, packages, betting, deployment and CI.
- Collected 59 readable own-user research ledgers and saved physical planner receipts from `campaigns/*` and `canaries/*/*`. This is a bounded inventory, not every historical database anywhere on the host.
- Three independent code reviewers examined statistics/data, planner/control, and operations/storage. A fourth reviewer independently checked the integrated report against source and captured evidence; corrections were incorporated and the audit received qualified approval, not implementation certification.
- Primary evidence is source, current systemd/SQLite/Parquet observations and reproducible probes. Historical plans and validation documents are claims to reconcile, not proof of current operation.
- No changes to other users, Cortex or Solar. Read-only provider account/generation GETs used the verified Tailscale route; no completion requests were made.

Acceptance: identify actual progress and actual blockers; distinguish supported safeguards from unjustified restrictions; expose validity and observability gaps with source locations; provide ordered corrections and disconfirming tests without silently implementing them.

Audit edit surface: this report and local evidence/probe artifacts under `.tmp/ima-audit-20261128/`. Existing implementation obligations remain open. Current branch is retained for this documentation-only review. No commit, push or release is implied.

## Current State, Not Historical Heartbeats

| Observation | Live evidence |
| --- | --- |
| Controller process | Active, PID 2346818; current invocation started November 11, 00:08 HKT |
| Completed fits in current campaign | 39; all 39 ledger records are completed, not reserved/running |
| Last completed fit | October 31, 09:21:40 HKT; attempt `fc596d82426f5276e726c0f6993e9bb97de4dbcfa68ddd9a55a5131f538ddf6d` |
| Current work | Zero active fits, preparations or dataset builds |
| Remaining prepared work | Six programs, 16 authorized trials remaining; all classified experimental |
| Additional preparation blocks | Five dependencies persisted blocked after three deadline failures each; not model-fit ledger failures |
| Required next lane | Benter, computed from 39 ledger reservations |
| Planner | D000034 unresolved; paid planning frozen |
| Last failed planner transport | October 31, 09:14:35 HKT; HTTP 402; generation `gen-1793409274-RoGnn92INWpVcCEQ1L0h` |
| Billing recovery now | Timer still retries that generation; GET returns 404; wrapper reports successful service completion with `unresolved` remaining |
| Available resources | Filesystem 76% used, approximately 226 GiB free; approximately 107 GiB available RAM; controller around 3.57 decimal GB |
| Limits | 100 decimal GB memory, 26 CPU-thread budget and 26-fit ceiling; current warmup fit cap 2 |
| Collection | Acquisition unit failed; coverage and snapshot timers inactive since October 20 |
| Dataset | Strict dataset `d130cbfc...`: 230,885 runners, 18,546 races; January 1997 to October 7, 2026 |
| MLflow | HTTP health 200; 26,864 runs, 7,561 model versions, 14,805 traces, 17 experiments |

These observations do not prove an uninterrupted 28-day process lifetime: the ledger proves no new current-campaign completion after October 31, while the current process has been alive since November 11. Host reboot survival was not tested.

## Ranked Findings

### F01 - P1: Removed 80/20 policy still creates a proven dispatch deadlock

Source: [dispatch](../ima/research_expansion.py#L2055), [lane sequence](../ima/research_expansion.py#L2340), [ancestry classification](../ima/research_controller.py#L457), [planner instructions](../ima/research_expansion.py#L2561).

The forward plan explicitly says no 80/20 rule, but runtime dispatch filters every new reservation to the exact next Benter/experimental lane. There is no work-conserving borrowing. Mixed Benter/boosted graphs are experimental even when their outer model name says Benter.

Live proof: 39 total reservations require Benter next. All six prepared, authorized programs are experimental: P3 tuning has 11 remaining trials; P31, P35, P38, P40 and P45 each have one. Thus none is eligible. Clearing the billing issue alone will not immediately run those 16 trials without planner refill or scheduler correction.

This is an actual implementation/intent contradiction, not merely a conservative memory setting. The October 29 validation openly records retaining the restriction; it did not implement the requested policy removal.

Correction: remove the mandatory ratio for the successor; use explicit planner priorities and resource-feasible fair dispatch. If a ratio is ever requested again, implement a soft cumulative preference with borrowing, not a prefix barrier. Preserve immutable old campaign records.

Acceptance test: 39 completed reservations, no Benter capacity, six feasible experimental programs and a blocked planner must still dispatch authorized experimental work under the new unrestricted policy.

### F02 - P1: Rejected HTTP request becomes an indefinite accounting/replanning hold

Source: [transport](../ima/openrouter_transport.py#L139), [planning hold](../ima/research_expansion.py#L1751), [billing reconciliation](../ima/openrouter_billing.py#L145).

The transport saves status/generation headers, then raises on 402 before reading and recording the sanitized rejection body. Recovery only knows an HTTP request was sent and a generation identifier was returned. The current provider GET reports that generation not found. The controller consequently treats cost as unresolved indefinitely.

The timer's external wrapper prints the reconciliation report without failing or escalating when it contains unresolved entries. A successful timer invocation is therefore not successful billing recovery. HTTP 200 from the key endpoint proves authentication now, not sufficient account balance or zero charge for D34. Original 402 subtype/body was not retained, so credit exhaustion versus another credit-policy rejection is not established.

The guard against unknown spending is defensible. **Permanent suspension without a bounded resolution/escalation path is not.** Do not classify a delivered request as unsent or invent zero USD from a 402/404 alone. OpenRouter documents distinct 402 causes, including account/key credit and in-flight-budget limitations: [official error documentation](https://openrouter.ai/docs/api/reference/errors-and-debugging).

Correction: preserve sanitized terminal rejection bodies and retry metadata; distinguish delivery, rejection and charge state; support authoritative billing supplements, bounded escalation and an explicit operator risk decision for genuinely unresolved history. Continue independently authorized non-API work. Do not replay inference to obtain billing evidence.

Acceptance: replay D34-shaped 402/404 records; preserve unknown charge truthfully, issue one actionable persistent incident, and avoid indefinite silent liveness. Demonstrate recovery after a documented account/charge resolution without rewriting history.

### F02A - P1: Preparation timeouts retire untested work as scientific failures

Source: [failure classification](../ima/research_expansion.py#L716), [blocked preparation retirement](../ima/research_expansion.py#L1959), [preparation deadline](../ima/research_expansion.py#L1977).

Five current preparation dependencies are durably blocked: P6 heteroscedastic probit tuning, P25 pure-Benter control, P41 horse discovery, P42 horse/jockey discovery, and P48 boosted context features. Each records three `TimeoutError: Persisted attempt deadline expired` events, `scientific_failures=3`, and no diagnostic. These are separate from the 39 completed model attempts; a zero failed-fit count does not mean these programs ran successfully.

The classifier increments `scientific_failures` for every exception except `StorageBlocked`, then permanently blocks the dependency at three. A preparation timeout is not evidence that a hypothesis or model is scientifically bad. The four-hour probit fit adapter does not automatically fix the separate preparation executor's deadline.

Correction: classify preparation timeout/stall/infrastructure/data-contract errors separately from a completed scientific negative. Retain a bounded incident circuit, but profile/checkpoint preparation, use measured productive-progress deadlines, and allow an explicit safe resume when the failure mechanism has changed. Do not blindly retry the same timed-out work forever or erase interruption records.

Acceptance: a deadline-expired feature preparation remains untested scientific work with preserved diagnostics; a completed valid negative gets a distinct outcome. Demonstrate native preparation completion for the blocked expensive/discovery paths before claiming they were explored. The audit proves their recorded failure class and exclusion, not the underlying reason each preparation exceeded its deadline.

### F03 - P1: Current strict dataset contains incorrect calendar-window predictors

Source: [window implementation](../ima/rich_features.py#L103), [registered builder reuse](../ima/dataset_registry.py#L412), [notebook schema](../ima/feature_sets.py#L70).

`dated.shift().rolling('183D')` moves a result onto the next start's timestamp before windowing. An old result can therefore appear recent. This is a feature-semantics error, not necessarily future-label leakage.

Live Parquet check: 3,636 rows follow a gap greater than 183 days; **3,618 nevertheless contain a nonmissing `avg_result_183d`**. Example: a horse returning after 238 days has `avg_result_183d=6.0`. There cannot be a prior start inside that window in this retained history. A tiny fixture reproduces a 374-day-old result surviving a 183-day window. Other date-window aggregates using the helper require review too.

Correction: window original observation timestamps, excluding the current meeting. Version the changed builder and dataset. Keep the old dataset for replay and run a paired semantic-repair study; a numerical improvement is not guaranteed merely because a feature is now correct.

Acceptance: long layoffs, irregular intervals, same-meeting exclusions and missing results have hand-calculated outputs; source-to-Parquet readback confirms them. Compare old/new models under explicit dataset-change contracts.

### F04 - P1: Feature creation exists, but reusable model feedback loses its linkage

Source: [candidate creation versus preparation binding](../ima/research_lifecycle.py#L272), [outcome linkage](../ima/research_lifecycle.py#L201).

The lifecycle adapter publishes an inline-definition candidate but calls original preparation with the original dataset. Outcome linkage then looks only for `feature_build_id` in the executed dataset's manifest and returns silently when it is absent.

Live corroboration: six candidate dataset manifests were published in this campaign; seven completed attempts have nonempty feature definitions, two use discovery, but **zero of the 39 result lineages contain `feature_build_id`**. The scientific results still exist in trial records; their presence does not complete the reusable candidate feedback loop.

Correction: bind an explicit immutable build/definition identity to every trial that uses created features, regardless of inline versus successor-dataset execution. Attach comparison-scoped outcome records using that identity, not a convenient path inference. Preserve negative outcomes and the exact parent graph.

Acceptance: an inline feature is created, fitted, scored against a fixed champion, recorded in its own MLflow build run, receives a linked model outcome, and appears correctly tested/rejected/promising in the next planner context.

### F05 - P1: Legacy live inference changes predictor meanings

Source: [live-frame mapping](../ima/inference.py#L27), [missing-schema filling](../ima/inference.py#L83), [horse-page parser](../scrapper/horse_pages.py#L146).

`distance` is populated from `prev_dist`; `last_place_odds` is populated from current place prices. Missing model columns are silently filled with NaN/UNKNOWN. A supplied 1,800-metre race can reach the model with two different runner distances, 1,000 and 1,400 metres.

Scope: this is the supported legacy live adapter, not proof every newer season/research package uses it. It is still unsafe to assume a research champion can be dropped into the live path unchanged.

Correction: use today's verified racecard for shared current-race fields, replay historical features from the same versioned builder, and refuse unsupported package/adapter combinations. Missing optional inputs may be allowed by an explicit trained contract; silently inventing required semantics is not acceptable.

Acceptance: train-versus-live vector parity on a frozen historical race, changing today's distance while holding previous history fixed, and deliberate missing-column/incorrect-unit rejection.

### F06 - P1: Data acquisition is not sustaining the research/confirmation loop

Source: live own-user unit/timer properties; [refresh entry point](../scripts/refresh_official_snapshot.py#L88).

The current dataset ends October 7. Acquisition is failed and coverage/snapshot timers are inactive. A model-optimization service can legitimately use frozen data, but claims of ongoing result collection, new fitness coverage or untouched later confirmation are unsupported by these services now.

The current catalog has 237 eligible numeric predictors; 43 are entirely missing and 65 have at most one distinct value. These categories overlap. Ten workout-speed measures are entirely missing; trial speed is present in only 248 rows for several measures. The availability policy correctly refuses to pretend retrospectively captured records were known before a race. Coverage/schema presence is not usable historical information.

Correction: qualify acquisition independently, with last-success/source-coverage alerts and a prospective availability ledger. Rebuild datasets only after validated source changes; report observed, usable and historically available coverage separately. Do not weaken timestamp rules to inflate completeness.

Acceptance: actual new HKJC result/event captures, normalized identity/unit validation, successor publication and independent consumer readback, plus a fresh prospective sample. No claim of exhaustive website coverage from roster spot checks.

### F07 - P2: Some auxiliary-feature paths bypass publication-time safety

Source: [legacy event joins](../ima/rich_features.py#L144), [season injury features](../ima/season_features.py#L455).

The older join discards availability timestamps. The season builder filters general veterinary counts, but recomputes injury/fracture/surgery counts over a different date-only population. A late-published injury can enter an earlier race's predictor while the general event count excludes it.

Important counterevidence: the registered strict builder replaces these legacy auxiliary columns with audited event views at [dataset_registry.py:426](../ima/dataset_registry.py#L426). This is not evidence that every current strict event feature leaks.

Correction/test: share one eligibility-filtered event population across all derived views. A record dated before the race but published afterward must affect no pre-race feature, including subtype counts. Keep retrospective assumptions explicitly separate.

### F08 - P2: Benter fits can be labelled complete without convergence diagnostics

Source: [conditional-logit fitting](../ima/modeling.py#L157).

Optimizer status 1 is accepted despite `success=False`; this includes iteration-limit termination. The object stores coefficients but no optimizer outcome. A `max_iter=1` fixture returns a fitted model with a materially nonzero gradient. Search can reward a deliberately or accidentally unfinished fit without making that distinction visible.

Correction: persist termination reason, objective, iteration/evaluation count and gradient/optimality diagnostics. Either require the declared convergence standard or explicitly label intentional early stopping as part of the experiment. Do not force arbitrarily long fits merely to erase a warning.

Acceptance: converged, intentionally truncated and numerical-failure fixtures produce different, inspectable statuses and cannot silently masquerade as the same fitting outcome.

### F09 - P2: Statistical claims exceed what repeated development selection proves

Source: [legacy champion selection on test loss](../ima/training.py#L99), [Benter grid](../scripts/run_benter_grid.py#L108), [confirmation bootstrap](../ima/research_confirmation.py#L649).

The legacy training command selects the winner using its test set; grid search also picks test winners. In repeated research, these are selection-exposed development scores, regardless of names. Current discipline code acknowledges this correctly. Selecting pool weights/recipes and then reporting the selected score is not independent confirmation.

The basic confirmation helper bootstraps races independently; shared meeting conditions may require meeting-block inference. A separate meeting-study design exists, but this audit did not establish a new powered, untouched confirmation result.

Correction: choose on explicit development/inner windows; freeze the candidate, availability protocol and exposure inventory; evaluate on sufficiently supported later meetings, retaining paired block uncertainty. A blocked or underpowered confirmation stays pending. [scikit-learn explains selection bias](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

Acceptance: a locked study consumes neither evaluation labels nor repeated analyst-selected horizons before freezing, and reports sample size, exposure, effect size and uncertainty rather than only a champion scalar.

### F10 - P2: Scheduler aging can suppress feasible work behind impossible work

Source: [aging feasibility](../ima/research_scheduler.py#L151).

After an aging threshold, standalone feasibility checks configured CPU/RAM but omit disk and observed headroom. A job too large for available disk can then cause `peek_feasible()` to return none even with no active work and a feasible smaller job.

Correction: reserve/drain for an aged job only when draining can actually make it admissible; otherwise continue feasible backfill and report the external blocker. Preserve measured memory accounting and active reservations.

Acceptance: an idle queue with disk demand 200 versus capacity 100 does not starve a job needing 10, either initially or after the aging threshold.

### F11 - P2: Existing costless API responses cannot receive recovery supplements

Source: [response persistence](../ima/research_expansion.py#L270), [reconciler skip](../ima/openrouter_billing.py#L158).

Reconciliation skips an existing physical-response file even when its usage has no cost. The ledger can remain unknown forever, although the generation endpoint could supply final billing. This is separate from D34, which lacks a response receipt.

Correction/test: immutable original response plus separately identified authoritative billing supplement, deduplicated by physical generation identity; never overwrite the original, infer an unreported charge, or sum the same charge twice.

### F12 - P2: Planner context is still large and lacks complete parent details

Source: [parent IDs supplied](../ima/research_expansion.py#L1781), [historical recipe omission](../ima/research_planner_context.py#L202); deployed `qualification_driver.py` captured in the evidence receipt.

The driver appends a large, static predecessor-knowledge message after the core context projection. Across 45 saved outgoing payloads, sizes range from 505,374 to 647,563 bytes, mean 598,095. The last payload contains message contents of 4,864, 28,588, 245,210 and 321,963 characters. The added predecessor memo dominates a large fraction of context. R15 recorded 8,563,937 input and 806,415 output tokens across 43 receipted physical calls.

Meanwhile all completed IDs are offered as parents, but older nonchampion recipes need not be present. A planner can pass incomplete local preflight and then fail authoritative hydrated-control validation. Three current failed decisions cite undeclared model/graph/dataset changes; another asks for an unsupported CatBoost graph path. Exact comparison validation is justified; incomplete actionable context is not.

Correction: a stable compact capability/schema index, exact on-demand parent recipe retrieval, ranked outcome deltas and a short current-state view. Apply context optimization after every external augmentation, not only before it. No arbitrary byte threshold should turn an otherwise valid decision into a failed campaign.

Acceptance: replay recent rejected decisions with complete parent/capability inputs; local preflight and authoritative admission agree. Measure bytes/tokens and accepted executable hypotheses per paid call, while testing preservation of safety and comparison facts.

### F13 - P2: Fitted-artifact identity and legacy registry gates are weaker than their names

Source: [package identity](../ima/research_model_package.py#L314), [load ordering](../ima/research_model_package.py#L512), [registry promotion](../ima/registry.py#L52).

The package ID hashes recipe/protocol/revision and optional contracts, not fitted-model bytes. A different fitted state can share that ID. `joblib.load` occurs before identity validation and requires trusted artifacts. The simple registry's `promote()` checks existence, not its metric/manual-approval policy; writes are not atomic/locked.

Scope: a trusted-artifact integrity and supported legacy-API issue, not evidence of an exposed exploit or automatic real wagering. Current package tests do establish normal readback and overwrite protections.

Correction/test: bind serialized artifact digests and dependency/data identity before trusted loading; transactional champion pointers and explicit promotion authorization. Demonstrate rejection of substituted weights, interrupted pointer writes and an ineligible challenger.

### F14 - P2: Reproducible live release is not the same as repository CI

Source: [CI scope](../.github/workflows/research-expansion.yml#L5), [packaged paths](../.github/workflows/research-expansion.yml#L83), [deployed release](../deploy/releases/storage-champion-20261029-r15-featuretools/manifest.json).

The live launcher is an external `qualification_driver.py`, with an additional Feature-engine systemd override; that exact driver is not a tracked, CI-qualified entry point. CI verifies `deploy/systemd`, not the complete `deploy/releases` launch chain. Source hashing is valuable, but cannot replace testing effective config and adapter installation.

Live readback confirms the relevant controller, billing and lifecycle files match audited source, so those current findings are not merely stale-local-code concerns. Broad dependency ranges and partial lock files still do not reproduce all numerical/serialization dependencies on a clean install.

Correction/test: version the actual production entry point, effective settings and full dependency lock; CI builds that package and verifies optional imports, lifecycle registration, restart/resume and native tracking. Keep independent confirmation separate from deployment acceptance.

### F15 - P2: Storage improvements are real but not universal lifecycle coverage

Source: [legacy training writes](../ima/training.py#L97), [legacy admission](../ima/research_resources.py#L97), [snapshot defaults](../scripts/refresh_official_snapshot.py#L116), [object retirement hold](../ima/research_object_lifecycle.py#L239).

The research system has atomic storage admission, protected cache retirement, read-only shared matrices and retained-artifact checks. Those are useful improvements; current disk is not full. But older supported training paths write directly outside the new reservation mechanism. CPU-pressure admission can return one before checking memory. The committed recurring snapshot entry point defaults to legacy materialization; general object retirement remains a dry run with all objects held pending stronger reference/archive qualification.

Correction: converge supported entry points on the qualified reservation/publication owners; retire or explicitly label legacy unsafe commands. Add tested bounded derived retention while preserving raw/model/history references and stable lock inodes. Do not solve lifecycle incompleteness with blanket deletion or by weakening producer admission.

Acceptance: all supported producers survive simulated ENOSPC and concurrent reservations; active/pinned objects cannot be evicted; a verified derived object can actually retire under the bounded policy; model reload remains valid.

### F16 - P2: Full-suite tests depend on the workstation's real free space

The full unmodified suite finished with **2,259 passed, four failed and 807 subtests passed**, in 666.85 seconds. The failures are two cases in `test_ima_recovery_workflow.py`, the object writer-denial case in `test_research_objects.py`, and the enabled-worker case in `test_worker_guard_storage.py`.

All four encounter the real local storage floor: approximately 31 GB available versus 49,733,129,216 bytes required by the default five-percent headroom rule. Two tests expect ordinary tiny fixture writes; one expects a deliberately injected later denial instead; another creates a custom zero-headroom authority, but helper code instantiates a different authority from the environment root. An isolated rerun reproduces three failures; the object-writer case passes alone, indicating additional suite-order/environment dependence. This run is **not green**, and it does not establish four numerical-model defects or a full-disk condition on the server.

Correction/test: inject deterministic filesystem observations and explicit policy propagation for these contracts; keep a separately identified real-storage integration test. Do not lower the live server's safety floor or purge workstation data to manufacture a passing audit result.

### F17 - P2: Missing market prices also erase valid fundamental history

Source: [market eligibility before history](../ima/rich_features.py#L230), [whole-race rebuilding](../ima/dataset_registry.py#L412).

A single missing final WIN price rejects the whole race before history features are computed. The registered builder inherits that eligibility and rebuilds after exclusion. A reproducible two-race fixture changes both horses' second-race prior starts from one to zero after only one first-race price is removed. Price completeness therefore changes more than the market benchmark: it changes the fundamental history and population.

Correction/test: separate history/outcome validity from market-benchmark eligibility. Preserve valid past performance even when a quote is unavailable, and compare against the market on an explicit common subset. Validate whole-field/identity rules independently rather than retaining a genuinely corrupt race to inflate coverage. Measure resulting exclusions and model changes; improved log loss is not guaranteed.

Additional bounded identity issue: [protocol fingerprinting](../ima/research_evaluation.py#L160) includes target parameters only with whole-meeting boundaries. Default top-one/top-two placing protocols can share an ID. R15 uses whole-meeting boundaries and richer target comparison keys, so this is not evidence that its current champion table mixes those targets. Include complete target parameters in future protocol identities while preserving old replay.

## Restrictions: Justification Versus Accidental Suppression

| Restriction | Assessment |
| --- | --- |
| 100 decimal GB total research memory, measured resource reservations | Justified and user-authorized; not the present blocking cause |
| 26 simultaneous-fit ceiling | Justified ceiling, not a trial budget or required batch multiple |
| Warmup cap 2, cold expensive caps | Reasonable only with measured ramp/recovery; current cap alone does not explain zero dispatch |
| Four-hour initial probit allowance, productive extensions, censored timeout observations | Implemented safeguard; do not repeat the old blanket 40-minute claim |
| Exact dataset/target/fold/control axes | Necessary for interpretable experiments; provide the planner the facts needed to comply |
| Availability timestamps and untouched confirmation | Necessary; missing history must not be fabricated |
| Fixed 80/20 Benter allocation | Contrary to requested policy, still active, and proven to starve authorized work |
| Unknown-cost freeze | Reasonable initial containment; missing terminal resolution/escalation makes it operationally destructive |
| USD4.50 planner threshold | Still in live external driver; the below-threshold known subtotal is not today's direct blocker, while total spend remains unresolved; reconcile with earlier request not to impose a budget limit |
| 260 trials per decision | Ceiling, not compulsory spend or concurrency; 24 accepted decisions show smaller and zero allocations |
| Gaussian probit excluded from nested selector; numeric-only probit inputs | Explicit implementation limits, not proof the family is unpromising; qualify adapters/matched controls before scientific comparisons |
| Nonempty retention-hold requirement in old launcher | Unnecessarily rejects a valid reviewed empty-hold inventory; not today's running R15 launcher |

## What Actually Ran And What The Scores Mean

The 59 inventoried ledgers contain 6,549 completed and 1,109 failed records, plus 13 labelled running and five reserved. These include historical canaries (one early canary alone has 702 failures), stale states and different protocols. **They are not a current active-job count, a unique physical-fit count, or a defensible overall production failure rate.** Current native worker evidence shows no active R15 fits.

| Campaign | Completed | Recorded fundamental development minimum | Interpretation |
| --- | ---: | ---: | --- |
| V3 fundamental | 1,514 | 2.194789423 | Old cohort/protocol |
| V4 features | 1,005 | 2.159721151 | Boosted; not an isolated same-cohort V3 delta |
| V5 discovery | 469 | 2.156091110 | Boosted; discovery nonnull in many recipes |
| October 7 V7 recovery | 974 | 2.149415374 | Old dataset `19aaa959...`, pooled model |
| Current clean R15 | 39 | 2.172945857 | Different strict/full-history dataset and scored population |

An October 29 qualification record also reports a selected-development feature-transfer candidate at 2.147849141 on its original population. This audit did not independently refit that candidate or establish its comparability to R15; do not promote it to a new current champion by comparing the scalar alone.

The clean qualification reference is 2.172943896, effectively the same as R15's 2.172945857. R15's summary improvement against predecessor 2.172950567 is only about 0.00000471 nats/race, not demonstrated scientific progress. The original-versus-clean score difference cannot establish regression or improvement without common scored populations.

For the current clean champion's own scored folds:

| Forecast | Mean race log loss | Top-pick win rate | Winner in top three selections |
| --- | ---: | ---: | ---: |
| Uniform | 2.499724340 | Not a random-choice estimate | Not a random-choice estimate |
| Fundamental Benter/boosted graph | 2.172945857 | 26.15% | 51.50% |
| Raw recorded final-odds market | 2.011345431 | 31.03% | 61.86% |
| Calibrated recorded market | 2.009471944 | 31.03% | 61.86% |

The fundamental model beats uniform but not this recorded-market benchmark. These are fold means, not a stake-weighted return or proof of pre-off executable prices. The last column is winner coverage, **not PLACE-ticket hit rate**.

Uniform predictions tie all runners. The saved 12.75%/30.50% selection statistics depend on the evaluator's tie ordering, not random-choice expectation, so they are omitted from the comparison cells. Uniform log loss is well defined.

Two conceptual corrections also matter. Market probabilities are already normalized within a race; there is no demonstrated premise that the market only evaluates isolated horses. Heteroscedasticity permits different conditional spreads, but does not by itself establish a fully correlated model of race dynamics. The implemented Gaussian probit explicitly assumes independent Gaussian performances conditional on its predictors; synthetic variance recovery does not prove real-horse uncertainty calibration.

MLflow's 26,864 runs include 10,000 blend-search and 5,146 betting-policy runs; do not describe every MLflow row as a newly trained model. Current experiment 7 retains the name `ima-agentic-v6-research` for the V7 campaign; campaign/revision tags are needed to disambiguate it.

## API Cost And Trace Accounting

Saved, generation-deduplicated receipts within the stated inventory: 820 calls, 84,178,748 input tokens, 9,249,104 output tokens, **93,427,852 total tokens and USD21.694687899 known cost**. Their saved timestamps span October 1-31, 2026 (UTC). Unreceipted failed calls such as D34 remain outside that known subtotal; reasoning/cache subsets must not be added again. Zero November monthly usage is therefore consistent with these historical October receipts.

R15: 43 receipted physical calls, **9,370,352 tokens and USD1.969693177** known spend; 24 accepted and 10 failed decisions, with retries meaning decisions and calls are different units. USD0.490820936 of saved receipts belongs to failed decisions. This is not all retry waste or proof those validations were unnecessary.

The provider's read-only key endpoint currently reports cumulative usage USD80.307823321 and zero daily/weekly/monthly usage. That is key-scope accounting, not proof all USD80.31 belongs to this project; other usage, uncollected receipts and different scopes were not reconciled. It does not report an account balance in this response.

The native MLflow database has token-usage metadata on 736 traces and cost metadata on 1,188. Many other traces are non-LLM executions, so these counts alone do not prove missing accounting. The R15 outbox shows 34 decision, 199 execution and 12 betting traces all delivered; no current pending tells/tracking. Delivery proves publication, not that the optimizer has progressed. [MLflow's native token/cost contracts](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/index.html) should remain the UI authority, with explicit unknowns and separate outcome counters.

## Root-Cause Baseline

| Classification | Evidence and boundary |
| --- | --- |
| Proven current mechanism | No eligible next-lane work despite 16 authorized experimental trials; missing-lane refill blocked by D34 cost hold |
| Proven additional preparation blocker | Five dependencies excluded after three deadline failures each, classified as scientific failures; underlying slow/stuck causes not established |
| Proven data defect | Incorrect dated-window values in the current strict Parquet, not just a synthetic test |
| Proven observability limitation | Fresh heartbeat and successful timer completion coexist with no new fits and unresolved recovery |
| Proven implementation gap | Inline candidate creation does not establish reusable outcome linkage; seven inline-definition completions have no build lineage |
| Proven policy divergence | Mandatory 80/20 retained; external USD4.50 threshold still present |
| Likely contributing limitation | Unusable fitness coverage and repeated exposed-development selection limit discovery value |
| Not established | Deliberate competitive suppression, current credit balance, complete website coverage, true betting edge, guaranteed score improvement after repairs |
| Disproved as sufficient current explanation | Present full disk, present RAM exhaustion, lack of any implemented discovery/probit tooling, or all results being independent confirmation |
| Generic hardening, not root cause | Artifact checksums, complete locks, registry transactions and launcher CI improve integrity but do not themselves unblock this queue |

## Recommended Correction Order

This is the audit's prioritized work list, not execution approval or a claim of fixes:

1. Qualify removal of lane gating and terminal HTTP/accounting recovery in a source-pinned successor. Preserve all old records; demonstrate useful authorized fits continue without paid planning. Diagnose the five blocked preparations separately, without treating their timeouts as scientific rejection.
2. Add semantic-progress health: last completed experiment, stalled duration, dispatch-blocked budget, unresolved incident age and last successful acquisition. Alert on a stuck outcome, not merely a dead PID.
3. Correct/calendar-test feature windows and live feature semantics, publish a new versioned dataset, and replay the fixed reference. Do not mix repaired scores into the old comparison contract.
4. Complete build-to-trial-to-comparison feedback and exact parent/capability retrieval. The decisive success is a new feature tested against the champion and accurately influencing the next decision, including rejection.
5. Restore independently validated HKJC acquisition/prospective outcomes; attack missing fitness information without backdating it.
6. Test component ablations and learned forward pools on the repaired cohort, including boosted-primary and appropriate numeric-matched probit controls; keep costly productive fits under measured policies.
7. Lock later confirmation and realistic price/dividend evaluation. Preserve zero model blend weights when supported; do not force a positive contribution to manufacture an edge.
8. Finish packaging, full runtime locks, registry gates and all-entry-point retention; make actual production drivers first-class CI inputs.

## Verification And Residual Limits

- Full local regression suite: **2,259 passed, four failed, 807 subtests passed, 551 warnings, 666.85 seconds**. Command: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -m pytest -q tests --disable-warnings --tb=short -p no:cacheprovider`. The four real-storage environment failures are described in F16, not silently excluded.
- Independent statistical reviewer: 124 selected tests passed, plus targeted in-memory defect reproductions.
- Independent control reviewer: 112 selected tests and 135 subtests passed, plus billing/scheduler/feedback reproductions.
- Passing tests demonstrate substantial real machinery: race-normalized conditional likelihoods, analytical probit gradients, synthetic heteroscedastic recovery, chronological fold restrictions, adapter validation, real MLflow/model reload paths, cache pin/lock protection and shared Joblib arrays.
- No full retraining, provider completion, website-wide scrape, host reboot, package restore from an independent backup, penetration test, or statistically powered prospective betting study was performed. Those are explicit residual coverage limits, not presumed successes.

Evidence artifacts (local, retained, not published to GitHub):

Archive maintenance, December 29, 2026: the historical `.tmp` paths below are now
members of the private local archive
`.git/local-archives/ima-audit-20261128-20261229/evidence.tar.gz` at the repository
root. The adjacent `manifest.json` contains SHA256 hashes and sizes. Every member
was verified by readback before the temporary originals were moved to macOS
Trash. This changes evidence storage only; the findings remain dated November 28.

- `../.tmp/ima-audit-20261128/collect_readonly.py`: bounded own-user collector.
- `../.tmp/ima-audit-20261128/server-evidence.json`: 59-ledger readback, exact current driver, call inventory and source hashes; SHA256 `a21861d01ca02d36a8e8d04dee308ea4cf300956a063cd26389a11fff105259e`.
- `../.tmp/ima-audit-20261128/collect_supplement.py`: read-only Parquet, MLflow and Tailscale/provider GET checks.
- `../.tmp/ima-audit-20261128/supplement-evidence.json`: current dataset-window defect, provider 404, native tracking and journals; SHA256 `82d929b5b84c5a89dbb72fe5d4f9a5d7473ea3322d8cf75b26f0a28415235ab1`.
- `../.tmp/ima-audit-20261128/probe_semantics.py` and `probe-results.json`: seven executable reproductions, including live-evidence lane replay, stale windows, inference skew, erased history, unconverged fitting, disk aging and skipped billing supplementation.
- `../.tmp/ima-audit-20261128/full-suite-result.json`: actual full-suite exit/counts and the four failure identities; summary, not an independently saved JUnit transcript.
- `../.tmp/ima-audit-20261128/INDEPENDENT_REVIEW.md`: integrated-review findings, corrections and qualified approval. Native closure receipts preserve each reviewer's final response.
- `../.tmp/ima-audit-20261128/compare_scientific_progress.py` and `scientific-progress-comparison.json`: hash-verified saved predictions, complete-field intersection, identical-market check and exploratory meeting-level resampling; no retraining.
- `../.tmp/ima-audit-20261128/parent-outcome-analysis.json`: descriptive child/parent outcome analysis, with explicit multi-axis and selection-exposure limitations.

**Audit verdict: material corrective work required. No implementation is certified by this report.**
