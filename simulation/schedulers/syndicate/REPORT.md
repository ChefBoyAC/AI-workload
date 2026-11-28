# SYNDICATE: text for Progress Report 2

Paste-ready sections for the group doc. All numbers are ns-3, 16 GPUs, one training
step, same workloads/topologies/backend as the NCCL column. Raw files:
`results/ns3/syndicate-*.json`, search/ablation data in `results/syndicate/`.

---

## Row for "How each scheduler is represented in ASTRA-sim"

**SYNDICATE (Varindra Seegobin).**
*What it controls:* how each collective is split into motifs (segmentation: fewer bytes per
motif; splining: fewer destinations per motif), which execution plan each motif uses
(algorithm and links), and the order motifs run in. Plan and order are chosen jointly by an
MCMC search, and an enforcer on every GPU makes all GPUs follow that order.
*ASTRA-sim representation:* we emit the Chakra ET directly (the same DAG the text converter
builds, node for node; an unchanged plan reproduces the NCCL JCT exactly). Motifs are
separate collective nodes; children wait for all motifs. The order is set through node ids,
because ASTRA-sim issues the lowest-id ready collective first. The execution plan is the
per-dimension algorithm (`ring`/`direct`/`halvingDoubling`), all-to-all splining
(`direct<w>`), chunking and inter-dimension order. The enforcer costs 5 µs per motif. The plan
comes from a Metropolis-Hastings search (4 chains × 150 proposals on the analytical backend),
and the top plans are re-run on ns-3. Reported as "SYNDICATE-inspired".

---

## Related Work: SYNDICATE (Varindra Seegobin)

**How it works.** In today's stack two layers decide two different things. The framework's
comm-op scheduler (PyTorch DDP, ByteScheduler) decides the *order* collectives are issued.
PyTorch's default is FIFO. The communication library (NCCL) decides *how* each collective
runs, greedily picking the fastest algorithm for that one collective. Each collective is one
non-preemptible kernel. SYNDICATE [5] moves both decisions into one central optimizer. It
breaks collectives into **motifs**, either by *segmentation* (each motif carries a slice of
the payload) or *splining* (each motif sends to a subset of destinations). It then searches
jointly over the *execution plan* (how each motif runs and on which links) and the
*scheduling order* (when it runs). The search is MCMC (Metropolis-Hastings), and each
candidate plan is scored by simulating the training DAG. A per-worker **enforcer** intercepts
collectives, splits them into motifs and issues motifs in the planned order on every GPU, so
GPUs never disagree on order and deadlock.

**What it optimizes.** Training iteration time, through three effects:
1. better compute/communication overlap, because finer motifs can be reordered around compute
2. communication/communication overlap on non-overlapping links (multipath)
3. less incast for all-to-all, through splining

**Where it should win or lose in our matrix.** SYNDICATE needs *choices* to exploit: several
valid execution plans, or independent collectives that can be reordered.
- *Prediction, best:* MoE-v1 on Rail. It has an all-to-all, two link classes and a switch that
  allows any algorithm.
- *Prediction, worst:* LLM-v1 on Ring. It has one link class, one valid algorithm and a serial
  chain of AllReduces, so the enforcer overhead is pure cost.

The paper reports exactly this kind of case: a data-parallel CV model with serially dependent
collectives ran at 0.97× the baseline.

**Assumptions.**
- The training DAG is known ahead of time and repeats every iteration.
- The optimizer runs off the critical path.
- The hardware offers several channels between the same GPUs (NVLink, PCIe, RDMA).
- Motif dispatch overhead is small compared with collective time.

---

## Results by configuration: SYNDICATE column (JCT, µs)

| Config | NCCL | SYNDICATE | Speedup vs NCCL |
|---|---|---|---|
| LLM-v1 Torus | 16452.1 | **13658.4** | **1.20×** |
| LLM-v1 Ring | 16406.3 | 16371.8 | 1.002× |
| LLM-v1 Rail | 5786.0 | 5719.8 | 1.012× |
| MoE-v1 Torus | 33869.6 | **28160.8** | **1.20×** |
| MoE-v1 Ring | 62028.9 | 62044.9 | 0.9997× |
| MoE-v1 Rail | 12477.5 | 12397.0 | 1.006× |

---

## Results by scheduler: SYNDICATE

**Why SYNDICATE is 20% faster on Torus, about 1% faster on Rail, and no faster on Ring**

SYNDICATE starts from NCCL's plan and keeps a change only if the simulated JCT improves.
Every reported plan was re-run on ns-3. To find out *which* part of SYNDICATE produced each
result, we applied each part of the chosen plan on its own to NCCL's plan (ablation, ns-3).
The ablation shows that **in every configuration the gain comes from SYNDICATE's
execution-plan half. Its scheduling half (motifs and order) adds nothing or costs a little.**

| Part applied alone (ns-3) | LLM Torus | MoE Torus | LLM Rail | MoE Rail |
|---|---|---|---|---|
| NCCL plan + enforcer (start) | 16462.1 | 33889.6 | 5796.0 | 12497.5 |
| Algorithm choice | n/a (ring only) | n/a | **5721.3** | **12403.0** |
| Chunking (dataset splits) | **13661.4** | **28160.8** | 5758.2 | 12459.4 |
| Inter-dimension order | 16462.1 | 33889.6 | 5796.0 | 12497.5 |
| Motifs + scheduling order | 16459.1 | 33889.6 | 5818.4 | 12498.9 |

*Why scheduling does not help here.*
- Within one training step, both workloads are a single chain of collectives. Each forward
  collective depends on the previous one, and the DP gradient AllReduce is the last thing
  to run.
- ASTRA-sim, like the stack the paper criticizes, runs one collective at a time per GPU.
- So at no point are two independent collectives ready together, and there is nothing for
  the enforcer to reorder.
- Splitting a collective into motifs only adds an enforcer delay (5 µs each) and removes
  pipelining between the pieces. On LLM-Rail, motifs alone made JCT 22 µs worse.
- This is the paper's own 0.97× case: serial dependencies leave no room to optimize.

*Torus (1.20× on both workloads).*
- NCCL's plan cuts each AllReduce into 8 chunks. SYNDICATE's search chose 32.
- An ns-3 sweep on LLM-Torus shows a **step, not a slope**:
  - 8 chunks: 16462 µs
  - 16 chunks: 16424 µs
  - 24 chunks: 13932 µs
  - 32 chunks: 13736 µs
  - 64 chunks: 13829 µs
- More chunks *in flight* (16 vs 8) changes nothing, and neither does the inter-dimension
  order. The gain comes only from the smaller pieces.
- On the 4×2×2 torus, each chunk goes through reduce-scatter on the 4-GPU ring and then the
  two 2-GPU rings. Somewhere between 16 and 24 chunks, ns-3 starts to overlap those
  dimensions far better:
  exposed communication fell from 13.4 ms to 10.6 ms (LLM) and from 27.9 ms to 22.1 ms (MoE).
- Microbenchmarks on ns-3 (each collective alone) show the speed-up is uniform:
  - 64 MiB AllReduce: 2692.0 → 2136.0 µs (−20.7%)
  - 256 MiB AllReduce: 10738.8 → 8496.0 µs (−20.9%)
  - 128 MiB all-to-all: 7188.4 → 5721.2 µs (−20.4%)
- Those per-collective savings add up to the end-to-end gains: 2799 µs predicted vs 2794 µs
  measured for LLM, and 5733 µs vs 5709 µs for MoE (two all-to-alls).
- The analytical backend, which does not model congestion, shows only a 6% effect, so the
  step is a transport-level effect in ns-3. We have not pinned down the exact ns-3 mechanism.
- This connects to the NCCL finding that the extra torus links went unused. The finer
  segmentation SYNDICATE searches over is what puts them to work.

*Rail (1.012× LLM, 1.006× MoE).*
- Rail's 8 GPUs per server hang off a switch, so `direct` AllReduce (exchange with every
  peer at once) is valid there; NCCL always uses `ring`.
- Microbenchmarks: `direct` with 16 chunks is 2.0% faster on the 64 MiB TP AllReduce
  (557.1 → 546.0 µs) and 2.3% faster on the 256 MiB DP AllReduce (2212.3 → 2160.8 µs).
  It needs fewer sequential steps for the same bytes.
- The 128 MiB all-to-all did not improve. Splining (`direct2`, `direct4`) was 0.3% slower
  than NCCL's `direct` (1830.1 vs 1835.0 µs). The fast switch has no incast to relieve, so
  the search kept NCCL's all-to-all.
- MoE gains less in relative terms because the all-to-alls, which did not improve, are half
  of its communication.

*Ring (1.002× LLM, 0.9997× MoE).*
- The 16-GPU ring has neighbour links only. `ring` is therefore the only valid algorithm:
  `direct` and `halvingDoubling` abort ns-3 because they address non-neighbours.
- That leaves SYNDICATE only chunking. 16 chunks saves 29 µs on the 256 MiB AllReduce
  (LLM: −34.5 µs).
- MoE-Ring is the one configuration where SYNDICATE is slower: +16 µs, which is 4
  collectives × 5 µs of enforcer overhead minus about 4 µs regained. A pure cost with
  nothing to optimize.

**Prediction vs result (flag as surprising).** We predicted SYNDICATE's best configuration
would be MoE-v1 on Rail and its worst LLM-v1 on Ring.
- *Measured best:* Torus, 1.20× on both workloads.
- *Measured predicted-best:* MoE-Rail gained only 0.6%.
- *Measured worst:* MoE-v1 on Ring, not LLM-v1.

The prediction assumed SYNDICATE's gains come from all-to-all splining and comm/comm
overlap. Our fabrics have one link class per dimension, and ASTRA-sim allows one collective
at a time, so neither mechanism is available. What remains is execution-plan search, and
that pays off where NCCL's fixed plan is furthest from the best one: the torus.

**Limitations of the stand-in.**
1. ASTRA-sim allows one collective in flight per GPU (`HardwareResource`), so SYNDICATE's
   comm/comm overlap over separate channels is not modeled.
2. The enforcer is a 5 µs GPU compute node per motif. A CPU-op node is the faithful choice,
   but it makes the ns-3 backend never finish. The GPU node overstates the cost slightly,
   because it also blocks compute.
3. The search uses ASTRA-sim's analytical backend as its cost model. That model is
   congestion-unaware for Torus and Rail and underestimates ns-3 JCT by up to 3.6×, so every
   reported number is the best of 4–5 plans re-run on ns-3.
4. With one training step there is no cross-iteration reordering, which is where the paper's
   scheduling gains come from (e.g. moving the next batch's all-to-all into the previous
   iteration).
