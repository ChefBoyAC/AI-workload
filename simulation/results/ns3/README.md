# NCCL column, ns-3 backend

Six NCCL cells run with `SCHEDULER=nccl BACKEND=ns3` on main at d863727 (fabrics aligned to the Progress Report 2 doc, HYBRID_DATA_MODEL trace, ns-3 boot stubs, ring AllToAll on Ring/Torus).

| Config | JCT (us) | Exposed comm (us) | Compute (us) |
|---|---:|---:|---:|
| LLM-v1 Torus | 16452.132 | 13449.132 | 3003.0 |
| LLM-v1 Ring | 16406.309 | 13403.309 | 3003.0 |
| LLM-v1 Rail | 5786.011 | 2783.011 | 3003.0 |
| MoE-v1 Torus | 33869.566 | 27862.566 | 6007.0 |
| MoE-v1 Ring | 62028.885 | 56021.885 | 6007.0 |
| MoE-v1 Rail | 12477.455 | 6470.455 | 6007.0 |

Files: `nccl-<workload>-<topology>.json` is `generated/results.json` from that run; `.astra_sim.log` is the ASTRA-sim log.

Note: Rail still uses `direct` AllToAll; Ring and Torus use `ring` (direct aborts ns-3 there). The MoE cells are therefore not on identical AllToAll settings.

# SYNDICATE column, ns-3 backend

Six SYNDICATE-inspired cells (`SCHEDULER=syndicate`), same fabrics, workloads and ASTRA-sim build. Each is the best of 4–5 plans from the MCMC search re-run on ns-3 (`results/syndicate/search-*.json`). Re-running NCCL LLM-v1 Rail on this build reproduced 5786.011 us exactly.

| Config | JCT (us) | Exposed comm (us) | Compute (us) | vs NCCL |
|---|---:|---:|---:|---:|
| LLM-v1 Torus | 13658.444 | 10645.444 | 3013.0 | 1.20x |
| LLM-v1 Ring | 16371.780 | 13358.780 | 3013.0 | 1.002x |
| LLM-v1 Rail | 5719.771 | 2691.771 | 3028.0 | 1.012x |
| MoE-v1 Torus | 28160.802 | 22133.802 | 6027.0 | 1.20x |
| MoE-v1 Ring | 62044.885 | 56017.885 | 6027.0 | 0.9997x |
| MoE-v1 Rail | 12397.037 | 6350.037 | 6047.0 | 1.006x |

Compute is higher than NCCL by the enforcer overhead (5 us per motif, modeled as a GPU compute node). Files: `syndicate-<workload>-<topology>.json` / `.astra_sim.log`. Explanation: `schedulers/syndicate/REPORT.md`.
