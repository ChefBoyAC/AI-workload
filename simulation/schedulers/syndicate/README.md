# Scheduler: SYNDICATE (Astra-SIM approximation)

Owner: Varindra Seegobin. Reported as **"SYNDICATE-inspired"** (Scheduler 5 in Progress Report 2).

SYNDICATE [Mahajan et al., NSDI 2023] plans and schedules collectives jointly. It splits
each collective into smaller **motifs**, picks which links each motif uses, and sets the
order the motifs run in. A runtime **enforcer** makes every GPU follow that order.
Astra-SIM has no SYNDICATE, so this folder reproduces the core mechanism as a stand-in.

## What the stand-in does

| SYNDICATE mechanism | How it is represented here | Status |
|---|---|---|
| Split collectives into motifs | `SYNDICATE_MOTIFS=k` splits every collective layer in the text trace into `k` motif layers (`<layer>_m0..m{k-1}`), equal bytes each | done |
| Motif order (schedule) | Layer order in the trace = dependency order; motifs of one collective run in emitted order | done (fixed order) |
| Enforcer overhead | `SYNDICATE_MOTIF_DELAY_NS` of compute placed before every motif after the first | done |
| Link choice per motif (plan) | Same per-dimension `system.json` knobs as NCCL (`ring`/`direct`) | TODO |
| AllToAll as custom collective ("splines") | Should go through the Astra-SIM CollectiveAPI (Chakra custom collective) | TODO |
| Offline plan search | Sweep `SYNDICATE_MOTIFS` × order per config, keep the best JCT | TODO |

`system.json` files here match `schedulers/nccl/` on purpose. That way the only thing that
differs from the NCCL column is the motif split and ordering, so a JCT gap can be
attributed to SYNDICATE's mechanism.

## Run

From `simulation/`:

```bash
SCHEDULER=syndicate docker compose run --rm moe-rail
SCHEDULER=syndicate SYNDICATE_MOTIFS=8 SYNDICATE_MOTIF_DELAY_NS=500 docker compose run --rm llm-ring
```

The knobs used are recorded in `generated/results.json` under `extra.syndicate`.
With `SYNDICATE_MOTIFS=1` the trace is byte-identical to the NCCL/baseline trace.

## Expected results (from the Related Work table)

- **Best:** MoE-v1 on Rail. Motifs can keep the AllToAll on the 300 GB/s intra-server links.
- **Worst:** LLM-v1 on Ring. There is one link class and a single path, so planning has
  nothing to choose between and the per-motif overhead is pure cost.

## Next steps

1. Run all 6 cells with the default knobs and save the results under `results/ns3/syndicate-*.json`.
2. Offline search: sweep `k ∈ {1,2,4,8,16}` and the delay per cell, then report the best one and the sweep.
3. Add the AllToAll custom collective via the CollectiveAPI so link choice is modeled.
4. Fill the SYNDICATE row and subsection in the report.
