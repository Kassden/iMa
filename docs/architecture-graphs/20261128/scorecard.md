# Architecture Scorecard

- Risk tier: systemic
- Risk points: 13
- systems: 3
- file_edges: 547
- cycles: 28
- max_hub_degree: 38
- api_routes: 0
- workers: 12
- schemas: 23
- integrations: 6

## Recommendations
- Break dependency cycles before extracting services.
- Review top hubs for accidental shared-kernel or god-module behavior.
