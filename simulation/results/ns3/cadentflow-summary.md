# CadentFlow-inspired matrix results

Backend: ns-3. One training step, 16 ranks. JCT is the shared runner’s maximum finish time.
NCCL reference: checked-in measurements (simulator revision equivalence not established)

| Workload | Topology | JCT (µs) — report | JCT (ms) — slides | NCCL (ms) | JCT change (%) | Independent unequal-priority pairs (all ranks) |
|---|---|---:|---:|---:|---:|---:|
| llm-v1 | ring | 16406.3 | 16.4063 | 16.4063 | +0.000 | 0 |
| llm-v1 | torus | 16452.1 | 16.4521 | 16.4521 | +0.000 | 0 |
| llm-v1 | rail | 5786.0 | 5.7860 | 5.7860 | +0.000 | 0 |
| moe-v1 | ring | 62028.9 | 62.0289 | 62.0289 | +0.000 | 0 |
| moe-v1 | torus | 33869.6 | 33.8696 | 33.8696 | +0.000 | 0 |
| moe-v1 | rail | 12477.5 | 12.4775 | 12.4775 | +0.000 | 0 |

## Observed patterns

- llm-v1: lowest absolute JCT on rail (5.7860 ms), highest on torus (16.4521 ms); lowest relative JCT change versus NCCL on ring (+0.000%).
- moe-v1: lowest absolute JCT on rail (12.4775 ms), highest on ring (62.0289 ms); lowest relative JCT change versus NCCL on ring (+0.000%).
- The generated DAGs contain no dependency-independent positive-byte collective pairs of unequal urgency. This is a structural constraint on the opportunity for application-aware reordering, not a runtime queue measurement.

Negative JCT change is an improvement; positive is a regression. Do not attribute a topology effect or a timing change to priority alone without checking the trace and the comparable reference run.
