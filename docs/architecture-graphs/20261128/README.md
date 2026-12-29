# IMA Architecture Diagram Evidence

Generated November 28, 2026 from tracked source at `56bfb3e3a8933a45986e614976655918a7b85beb`.

Open `ml-pipeline-madge.html` directly in Chromium. No server or external CDN is needed.

- Default view: the complete Megatect-derived module dependency graph, with all 192 modules and 547 imports retained. Graphviz's seeded `sfdp` spread layout, Prism node separation, separate curved edge routing, disabled edge concentration and source-group edge colors replace the stacked polyline layout. The layout does not force strongly connected modules into tall columns. Crossings can still exist in a graph this size; no zero-crossing claim is made. Router warnings are preserved in `routing-receipt.json`; preservation of every rendered node/edge is checked independently.
- Research loop: the full 16-component view is restored, including storage, workers, model composition, tracking and confirmation. Incomplete feature feedback remains dashed red. Normal arrows identify supported interactions, not proof of current live operation or scientific effectiveness. This is no longer the six-stage simplification.
- Module dependencies: 192 tracked Python files under `ima`, `scripts` and `scrapper`, 547 statically resolved import edges. Arrows point from importer to dependency. External packages, historical temporary copies and root tests are excluded; `scrapper/tests` is included. This is a Madge-style Python AST graph, not output from the JavaScript Madge parser.
- `architecture-index.json`: source hashes, edges, scope and generation metadata. Megatect's resolver is supplemented with structured `from ... import ...` alias handling. Function-local and type-checking imports are included; dynamic imports and monkeypatch activation are not proven by static edges.
- Cycle output contains up to 50 witnesses found with standard-library `graphlib`, not an exhaustive enumeration. This run found 28 witnesses.
- Boundary/scorecard output is heuristic evidence, not accepted repository policy. In particular, imports from CLI scripts into application modules are expected in many modular monoliths; raw violation counts must not be treated as that many defects or used to mandate a rewrite.

Existing architecture context was stale and described 127 files and an older revision. Dated evidence was regenerated without overwriting human architecture direction or the older snapshots.

Generation: `.venv/bin/python .tmp/ima-audit-20261128/render_dependency_diagram.py` reuses the installed Megatect inventory/diagram implementation and Graphviz.

Verification: `.venv/bin/python .tmp/ima-audit-20261128/verify_dependency_diagram.py` passed Chromium checks at 1440x960 and 390x844: rendered nodes, missing-feedback annotation, module search, empty search, zoom, fit, no page errors and no horizontal page overflow. Desktop/mobile screenshots are retained under `.tmp/ima-audit-20261128/diagram-*.png`.

No model, planner, training, dataset, server service or architectural policy was changed.

## Local evidence archive (December 29, 2026)

The completed temporary evidence, generator and verifier were archived privately at
`.git/local-archives/ima-audit-20261128-20261229/evidence.tar.gz`.
Its adjacent `manifest.json` records per-file SHA256 hashes and sizes; all 24 files
were read back and verified before the temporary originals were moved to macOS
Trash. The historical `.tmp` commands above require restoring the helpers first.
The full browser diagram and its source/index artifacts remain here. The archive
is local only and is not included in Git clones. Browser verification was repeated
successfully before archiving; no campaign or server job was started.
