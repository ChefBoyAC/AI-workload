# NCCL vs TACCL, analytical backend

Twelve cells run with `BACKEND=analytical` (congestion-unaware) on branch `taccl`: `SCHEDULER=nccl` and `SCHEDULER=taccl` for LLM-v1 / MoE-v1 on Ring / Rail / Torus.

TACCL is the Gurobi MILP path with `input_chunkup = 2`: `taccl solve` (Allgather, Alltoall) → `taccl combine` (AllReduce) → `taccl ncclize` → Chakra ETs. The solver outputs are in `schedulers/taccl/schedules/<topo>/gurobi/`.

All times are in microseconds. Compute is the same for both schedulers.

| Config | Compute | NCCL JCT | NCCL exposed comm | TACCL JCT | TACCL exposed comm | NCCL ÷ TACCL (JCT) |
|---|---:|---:|---:|---:|---:|---:|
| LLM-v1 Ring | 3003.0 | 4600.715 | 1597.715 | 49926.005 | 46923.005 | 0.092 |
| LLM-v1 Rail | 3003.0 | 3414.571 | 411.571 | 9320.485 | 6317.485 | 0.366 |
| LLM-v1 Torus | 3003.0 | 4560.145 | 1557.145 | 49026.005 | 46023.005 | 0.093 |
| MoE-v1 Ring | 6007.0 | 12471.815 | 6464.815 | 91594.509 | 85587.509 | 0.136 |
| MoE-v1 Rail | 6007.0 | 6756.731 | 749.731 | 20694.073 | 14687.073 | 0.327 |
| MoE-v1 Torus | 6007.0 | 9151.465 | 3144.465 | 89962.509 | 83955.509 | 0.102 |

NCCL ÷ TACCL below 1 means NCCL finishes sooner; 0.366 means NCCL's JCT is 36.6% of TACCL's.

Files: `<scheduler>-<workload>-<topology>.json` is `generated/results.json` from that run; `.astra_sim.log` is the ASTRA-sim log.

## Read these numbers with care

- **Not the ns-3 matrix.** `REQUIREMENTS.md` asks for ns-3 numbers, but the TACCL custom ETs crash the ns-3 backend, so both schedulers were run on analytical instead. Do not compare this table with `results/ns3/`.
- **TACCL runs single-channel.** Custom ETs deadlock with `preferred-dataset-splits` above 1, so TACCL uses 1 while NCCL uses 8.
- **One ET per collective type.** Astra takes message sizes from the custom ET, not from the workload, so every AllReduce is simulated with the 256 MiB ET. The 64 MiB AllReduce is therefore overcounted.
- **Ring and Torus sketches are not the physical fabric.** They were solved with a single-switch sketch rather than neighbour-only links. Rail uses its real switch-plus-rail sketch.
- **AllReduce message size.** Each AllReduce message is buffer / (ngpus × chunkup), set by `schedulers/taccl/scripts/patch_et_comm_size.py`. An earlier version divided by chunkup only, which made AllReduce messages 16× too large.
