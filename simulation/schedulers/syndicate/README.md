# Scheduler: SYNDICATE (ASTRA-sim stand-in)

Owner: Varindra Seegobin. Reported as **"SYNDICATE-inspired"** (Scheduler 5 in Progress Report 2).
Paper: K. Mahajan, C.-H. Chu, S. Sridharan, A. Akella, *Better Together: Jointly Optimizing ML
Collective Scheduling and Execution Planning using SYNDICATE*, NSDI 2023.

## What SYNDICATE is (one paragraph)

Today's stack decides two things in two different places. The **framework** (PyTorch DDP,
ByteScheduler) decides the *order* comm-ops are issued (default PyTorch order is FIFO). The
**comm library** (NCCL) decides *how* each comm-op runs, greedily picking the fastest
algorithm for that one op (ring vs tree, which links). Each comm-op is one non-preemptible
kernel. SYNDICATE (1) breaks comm-ops into smaller **motifs** (segmentation = fewer bytes per
motif, splining = fewer destinations per motif), (2) **jointly** chooses the execution plan
for every motif and the order motifs run in, using an MCMC search driven by a simulator/cost
model, and (3) runs a per-worker **enforcer** that makes every GPU execute motifs in exactly
that order. Gains come from better compute/comm overlap, comm/comm overlap on separate
links, and less incast.

## How each mechanism is represented in ASTRA-sim

| SYNDICATE (paper section) | Stand-in here | Code |
|---|---|---|
| Training DAG input (§4.1 A) | The exact DAG Chakra builds from the shared text workload, rebuilt node for node. With an unchanged plan the JCT equals the NCCL column | `src/syndicate/dag.py` |
| Segmentation into motifs (§4.2.1) | Comm-op of S bytes → k motif nodes of S/k; children wait for all k (output repack) | `plan.apply_plan` |
| Splining of all-to-all (§4.2.1) | `direct<w>` all-to-all: each GPU sends to at most w peers at a time (Rail only; Ring/Torus all-to-all must relay) | `plan.ALGOS` |
| Physical / execution plan per motif (§4.2, Fig. 10) | Per-dimension algorithm (ring / direct / halvingDoubling / doubleBinaryTree), chunking, inter-dimension order | `Plan.system_json` |
| Scheduling order (§4.3) | Motif priority → node id. ASTRA-sim issues the lowest-id ready collective first, so ids = the order the enforcer imposes | `plan._priority_topo_sort` |
| Joint optimizer, MCMC (§4.3.1, Pseudocode 1) | Metropolis-Hastings over plans; start = NCCL plan; cost = ASTRA-sim analytical congestion-aware JCT | `src/syndicate/search.py` |
| Feedback / replanning (§4.4) | Top-N plans re-run on ns-3; the best ns-3 JCT is reported | `search.py` |
| Enforcer overhead (§4.4) | Node of `enforcer_us` (default 5 µs) before every motif. It is a GPU compute node: a CPU-op node is more faithful but makes ns-3 never finish (`SYNDICATE_ENFORCER_KIND=cpu` to try it) | `plan.apply_plan` |
| Microbenchmarks as cost model (§6.6) | Per-collective timing per plan | `src/syndicate/microbench.py` |

### What the stand-in cannot model (say this in the report)

* **Comm/comm overlap on separate channels.** ASTRA-sim's workload layer allows **one
  collective in flight per NPU** (`HardwareResource::is_available`). That is the same
  "one comm-op at a time" interface the paper criticizes. SYNDICATE's ability to run an
  all-reduce over NVLink *while* an all-to-all uses PCIe/Ethernet (§6.5) is therefore not
  modeled. Motif *ordering* and *interleaving* are.
* **Heterogeneous parallel channels.** Our fabrics have one link class per dimension;
  SYNDICATE's testbed had NVLink + PCIe + RoCE + TCP between the same GPUs.
* **Optimizer runtime.** Search happens offline, so its cost is not part of the JCT
  (also true in the paper: the optimizer is out-of-band).

## Results

See [`REPORT.md`](REPORT.md) for the matrix numbers, ablation and explanation. Speedup vs
NCCL (ns-3, 1 step): LLM Torus 1.20×, Ring 1.002×, Rail 1.012×; MoE Torus 1.20×,
Ring 0.9997×, Rail 1.006×.

| File | Contents |
|---|---|
| `results/ns3/syndicate-*.json` / `.astra_sim.log` | Matrix cells, same format as `nccl-*` |
| `results/syndicate/search-*.json` | Every ns-3-validated candidate and the chosen plan |
| `results/syndicate/trace-*.json` | Full MCMC trace (each proposal, cost, accepted or not) |
| `results/syndicate/ablation-*.json` | Each part of the chosen plan applied alone |
| `results/syndicate/micro/*.json` | Per-collective microbenchmarks |
| `results/syndicate/torus-split-sweep.json` | LLM-Torus JCT vs number of chunks |
| `schedulers/syndicate/plans/*.json` | Chosen plan per config (used by `SCHEDULER=syndicate`) |

## Run

```bash
cd simulation
docker compose build                     # once
# 1) search (writes schedulers/syndicate/plans/<wl>-<topo>-p<passes>.json + results/syndicate/)
docker compose run --rm --entrypoint python matrix -m src.syndicate.search --workload moe-v1 --topology rail
# 2) matrix cell with the saved plan (same interface as the other columns)
SCHEDULER=syndicate docker compose run --rm moe-rail
# 3) per-collective microbenchmarks / ablation / export to results/ns3
docker compose run --rm --entrypoint python matrix -m src.syndicate.microbench --topology rail
docker compose run --rm --entrypoint python matrix -m src.syndicate.ablate --workload llm-v1 --topology torus
python -m src.syndicate.export
```

On Windows, check out with LF line endings for the files the container reads
(`simulation/.gitattributes` handles this), or the entrypoint fails with `bash\r`.
