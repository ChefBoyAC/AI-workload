# Scheduler: TACCL (sketch → schedule → custom collective ETs)

Feature branch for Progress Report 2 **TACCL** column. Kept off `main` until the six JCTs pass.

Aligned with [TACCL.pdf](file:///Users/aaronchanner/Desktop/TACCL.pdf) / NSDI’23: human-in-the-loop **communication sketches** guide synthesis; schedules lower to **TACCL-EF / MSCCL XML**, then **Chakra ETs** for Astra-SIM’s CollectiveAPI.

## Layout

```text
taccl/
  sketches/     # Ring / Rail / Torus communication sketches (TACCL JSON schema)
  topo/         # Link profile costs for synthesizer
  schedules/    # Synthesized XML (+ manifest); size-tagged copies 64/128/256 MiB
  collectives/  # Chakra ET prefixes for AllReduce + AllToAll
  ring.json | rail.json | torus.json
  scripts/generate_schedules.py
  scripts/convert_ets.sh
```

## Pipeline

1. **Sketches** (`sketches/*.json`) — logical topology, switch policy (`uc-min` on Rail), symmetry, chunkup, target sizes.
2. **Synthesize** — `python scripts/generate_schedules.py`
   - Prefers real `taccl solve` when Gurobi + microsoft/taccl are installed.
   - Otherwise emits **sketch-guided** MSCCL XML whose sends only use sketch-allowed edges (safe for ns-3 Ring/Torus).
3. **Custom ETs** — `bash scripts/convert_ets.sh` inside the matrix Docker image with CollectiveAPI mounted:
   ```bash
   docker compose run --rm -e COLLECTIVEAPI_PATH=/opt/collectiveapi \
     -v /path/to/collectiveapi:/opt/collectiveapi \
     --entrypoint bash matrix -c 'bash schedulers/taccl/scripts/convert_ets.sh'
   ```
4. **Run** — `SCHEDULER=taccl` on the same workloads / ns-3 fabrics as NCCL.

## System.json mapping

| Collective | Custom ET (default pointer) |
|---|---|
| AllReduce | `collectives/<topo>/allreduce_256mib/collective` |
| AllToAll | `collectives/<topo>/alltoall_128mib/collective` |

64 / 128 / 256 MiB ET sets are all generated so size-specific Gurobi re-synthesis can drop in later. Astra currently substitutes one custom algorithm graph per collective type; payload bytes still come from the workload COMM nodes.

## What this is / is not

- **Is:** sketch files + synthesized schedules + custom collective ETs wired like the paper’s evaluation path into Astra-SIM.
- **Is not yet:** guaranteed bit-identical to Gurobi TACCL MILP output. When `taccl solve` is available, `generate_schedules.py` will prefer it and record that in `schedules/*/manifest.json`.
