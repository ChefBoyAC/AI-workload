# CadentFlow-inspired (application-aware collective priority)

## Mechanism

CadentFlow (Abdu Jyothi et al., HotCloud 2020) proposes an application-network interface that carries individual flow requirements and an application objective. Its DNN example estimates priority or deadlines from the computation DAG. Early-needed parameter transfers may be more urgent than transfers that can finish later; the objective is iteration completion rather than equal flow completion times. See [paper](https://pbg.cs.illinois.edu/papers/jyothi20cadentflow.pdf), especially §4.1–4.2.

This stand-in assigns explicit priority to each nonzero-size Chakra collective after the **existing** text-to-ET conversion. A collective with a nearer downstream compute consumer receives a greater `comm_priority`; a terminal synchronization has priority 1 and converter placeholders priority 0. Concretely, for N nodes and shortest dependency-edge distance d to any downstream compute, priority = N+2-d. Equal scores retain the native queue order. `scheduling-policy: EXPLICIT` passes these priorities to native ASTRA-sim stream queues; An offline topological numbering also breaks eligible collective ties by urgency when independent positive-byte collectives have unequal priorities. It rewrites IDs and their references consistently, not dependency relationships. ASTRA-sim scans ready nodes in ID order. This is a static approximation; it cannot reorder a chain of dependent collectives or preempt an active operation. See upstream [Workload.cc](https://github.com/astra-sim/astra-sim/blob/master/astra-sim/workload/Workload.cc) and [Sys.cc](https://github.com/astra-sim/astra-sim/blob/master/astra-sim/system/Sys.cc). No dependency is added/removed, no payload is changed, and the shared NCCL-like collective algorithms, chunk counts, endpoint delay, topology and ns-3 backend are retained. No packet-level priority enforcement, global controller, flow deadlines, preemption, topology optimization, or extra overhead model is implemented. The offline calculation is not counted in JCT.

## Fair-comparison and limitations

- The shared matrix uses one step of a simplified converter-generated trace, not the earlier three-step analytical Ring experiment. The shared runner passes an empty communication-group file; TP/DP/EP roles in metadata are not explicit per-collective subgroup constraints. This is a limitation shared with the existing NCCL baseline.
- ASTRA-sim's workload layer permits one in-flight GPU communication operation per rank. Explicit priority affects queued streams; static numbering can influence launch order when independently ready operations exist. Neither can bypass a hard dependency or preempt an active stream. The shared trace has few positive-byte collectives and most are ordered by forward dependencies; the single gradient bucket is terminal. Thus little or no gain against NCCL is plausible. A richer *shared* layerwise trace with independently ready traffic would be needed to test CadentFlow's full opportunity; do not change only this scheduler's workload to force a gain.
- Ring/Torus keep the team's Ring AllToAll implementation, and Rail keeps its direct AllToAll. Faster Rail links and fewer expensive relay hops can affect absolute JCT independently of urgency. Compare each result with the matching topology's NCCL value, not across topologies alone.
- The original paper evaluates parameter-server DNNs and flow-level network control, not these collective workloads. Its reported improvements are not predicted speedups for this experiment.

## Run all six cases

From `simulation/` with the team's existing Docker image:

```bash
bash scripts/run_cadentflow_matrix.sh
```

For the strongest comparison, run both schedulers using the same image:

```bash
RERUN_NCCL=1 bash scripts/run_cadentflow_matrix.sh
```

The script preserves each JSON, simulator log and priority audit in `results/ns3/` and creates `cadentflow-summary.csv` and `cadentflow-summary.md`. It keeps the checked-in NCCL reference files intact. The summary includes both the report units (µs) and slide units (ms). The priority audit records independent positive-byte collective pairs, including whether they have different urgency; independence is a necessary structural opportunity for reordering, not a measurement of simultaneous readiness.

For one test: `docker compose run --rm -e SCHEDULER=cadentflow -e BACKEND=ns3 llm-ring`. This overwrites the ordinary `generated/` files, so use the matrix script to preserve results. Run tests with `python3 -m unittest discover -s tests -v` (from `simulation/`).

No measured CadentFlow results are included in this patch; run the simulator before reporting numbers.
