"""
SYNDICATE optimizer plan = execution plan + scheduling order (paper §4.3).

Execution plan (how each comm-op runs):
  * motifs[c]      segmentation: split comm-op c into k equal-payload motifs (§4.2.1)
  * system knobs   per-dimension collective algorithm (ring / direct / halvingDoubling
                   / doubleBinaryTree), all-to-all splining via `direct<w>` (each GPU
                   sends to at most w peers at once), chunking, inter-dimension order
Scheduling order (when each motif runs):
  * priority[c]    motifs with a lower value get lower node ids; ASTRA-sim issues the
                   lowest-id ready comm first, so this is the motif order the
                   enforcer imposes (§4.4)
Enforcer overhead:
  * enforcer_us    CPU-side cost per motif before it is dispatched (fixed, not searched)
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass, field

from .dag import Dag, Node

# Collective algorithms each topology dimension may use. Ring/Torus links only reach
# ring neighbours, so every collective must relay hop by hop (`ring`): `direct`,
# `halvingDoubling` and `doubleBinaryTree` send to non-neighbours and abort ns-3 with
# "We assume at least one NIC is alive" (verified; see schedulers/nccl/README.md).
# Rail dims are a full mesh (NVSwitch) / switch, so every algorithm is valid there.
ALGOS = {
    "ring": {
        "ar": [["ring"]],
        "a2a": [["ring"]],
    },
    "torus": {
        "ar_dim": ["ring"],
        "a2a_dim": ["ring"],
        "dims": 3,
    },
    "rail": {
        "ar_dim": ["ring", "direct", "halvingDoubling"],
        "a2a_dim": ["direct", "direct2", "direct4"],
        "dims": 2,
    },
}
SPLITS = [4, 8, 16, 32]
# Enforcer node type. "cpu" (is_cpu_op) is the faithful choice but makes the ns-3
# backend spin without finishing; "comp" (a GPU compute node) runs on every backend
# and slightly overstates the cost, since it also blocks GPU compute for enforcer_us.
import os as _os
ENFORCER_KIND = _os.environ.get("SYNDICATE_ENFORCER_KIND", "comp")
ACTIVE_CHUNKS = [4, 8, 16]
INTER_DIM = ["baseline", "roundRobin", "offlineGreedy"]
MOTIFS = [1, 2, 4, 8]
PRIORITIES = [0, 1, 2]


@dataclass
class Plan:
    topology: str
    ar_impl: list[str]
    a2a_impl: list[str]
    splits: int = 8
    active_chunks: int = 8
    inter_dim: str = "baseline"
    motifs: dict[str, int] = field(default_factory=dict)
    priority: dict[str, int] = field(default_factory=dict)
    enforcer_us: int = 0

    # ---------- identity / io ----------
    def key(self) -> str:
        d = asdict(self)
        return json.dumps(d, sort_keys=True)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Plan":
        return Plan(**d)

    # ---------- system.json ----------
    def system_json(self, base: dict) -> dict:
        """NCCL system.json with only the execution-plan knobs replaced."""
        s = copy.deepcopy(base)
        s.pop("_comment", None)
        s["all-reduce-implementation"] = list(self.ar_impl)
        s["reduce-scatter-implementation"] = list(self.ar_impl)
        s["all-gather-implementation"] = list(self.ar_impl)
        s["all-to-all-implementation"] = list(self.a2a_impl)
        s["preferred-dataset-splits"] = self.splits
        s["active-chunks-per-dimension"] = self.active_chunks
        if len(self.ar_impl) > 1:
            s["inter-dimension-scheduling"] = self.inter_dim
        return s


def nccl_plan(topology: str, nccl_system: dict, collectives: list[str], enforcer_us: int) -> Plan:
    """G*: the greedy starting point = exactly what the NCCL column runs."""
    return Plan(
        topology=topology,
        ar_impl=list(nccl_system["all-reduce-implementation"]),
        a2a_impl=list(nccl_system["all-to-all-implementation"]),
        splits=int(nccl_system.get("preferred-dataset-splits", 8)),
        active_chunks=int(nccl_system.get("active-chunks-per-dimension", 8)),
        inter_dim=nccl_system.get("inter-dimension-scheduling", "baseline"),
        motifs={c: 1 for c in collectives},
        priority={c: 0 for c in collectives},
        enforcer_us=enforcer_us,
    )


def mutate(plan: Plan, rng: random.Random) -> Plan:
    """Change one choice at random (one MCMC proposal, Pseudocode 1 line 5)."""
    p = copy.deepcopy(plan)
    cfg = ALGOS[p.topology]
    moves = ["motifs", "priority", "splits", "chunks"]
    if len(cfg.get("ar", [])) > 1 or len(cfg.get("ar_dim", [])) > 1:
        moves.append("ar")
    if len(cfg.get("a2a", [])) > 1 or len(cfg.get("a2a_dim", [])) > 1:
        moves.append("a2a")
    if len(p.ar_impl) > 1:
        moves.append("inter")
    move = rng.choice(moves)
    if move == "motifs" and p.motifs:
        c = rng.choice(sorted(p.motifs))
        p.motifs[c] = rng.choice([m for m in MOTIFS if m != p.motifs[c]])
    elif move == "priority" and p.priority:
        c = rng.choice(sorted(p.priority))
        p.priority[c] = rng.choice([v for v in PRIORITIES if v != p.priority[c]])
    elif move == "splits":
        p.splits = rng.choice([v for v in SPLITS if v != p.splits])
    elif move == "chunks":
        p.active_chunks = rng.choice([v for v in ACTIVE_CHUNKS if v != p.active_chunks])
    elif move == "inter":
        p.inter_dim = rng.choice([v for v in INTER_DIM if v != p.inter_dim])
    elif move == "ar":
        if "ar" in cfg:
            p.ar_impl = list(rng.choice(cfg["ar"]))
        else:
            d = rng.randrange(cfg["dims"])
            p.ar_impl[d] = rng.choice(cfg["ar_dim"])
    elif move == "a2a":
        if "a2a" in cfg:
            p.a2a_impl = list(rng.choice(cfg["a2a"]))
        else:
            d = rng.randrange(cfg["dims"])
            p.a2a_impl[d] = rng.choice(cfg["a2a_dim"])
    return p


# ---------------------------------------------------------------- DAG transform
def apply_plan(dag: Dag, plan: Plan) -> list[Node]:
    """
    Turn the training DAG into the motif DAG the enforcer executes, and return
    its nodes in issue order (node id = position in the returned list).

    * Each comm-op with k > 1 becomes k motifs that each move 1/k of the bytes;
      every child of the comm-op waits for all k motifs (output tensor repack,
      Pseudocode 2 line 20).
    * Each motif of a real comm-op (bytes > 0) is preceded by an enforcer CPU node
      of `enforcer_us` (dispatch / busy-loop cost). Size-0 placeholder comms from
      the shared text format are passed through untouched so the workload stays
      the same as every other column.
    * Node ids follow a priority-aware topological sort: (priority, creation order).
    """
    out: dict[str, Node] = {}
    replace: dict[str, list[str]] = {}

    for node in sorted(dag.nodes.values(), key=lambda x: x.order):
        deps = [d2 for d in node.deps for d2 in replace.get(d, [d])]
        real_comm = node.kind == "comm" and node.comm_size > 0 and node.collective
        if not real_comm:
            out[node.key] = Node(**{**node.__dict__, "deps": deps})
            replace[node.key] = [node.key]
            continue
        k = max(1, plan.motifs.get(node.collective, 1))
        prio = plan.priority.get(node.collective, 0)
        motif_keys = []
        base, rem = divmod(node.comm_size, k)
        for i in range(k):
            size = base + (rem if i == k - 1 else 0)
            mkey = node.key if k == 1 else f"{node.key}#m{i}"
            mdeps = list(deps)
            if plan.enforcer_us > 0:
                ekey = f"{mkey}.ENFORCE"
                out[ekey] = Node(
                    key=ekey, kind=ENFORCER_KIND, order=node.order + (i, 0),
                    duration_us=plan.enforcer_us, deps=list(deps),
                    pass_idx=node.pass_idx, priority=prio,
                )
                mdeps = [ekey]
            out[mkey] = Node(
                key=mkey, kind="comm", order=node.order + (i, 1),
                comm_type=node.comm_type, comm_size=size, deps=mdeps,
                collective=node.collective, pass_idx=node.pass_idx, priority=prio,
            )
            motif_keys.append(mkey)
        replace[node.key] = motif_keys

    return _priority_topo_sort(out)


def _priority_topo_sort(nodes: dict[str, Node]) -> list[Node]:
    import heapq

    indeg = {k: len(n.deps) for k, n in nodes.items()}
    kids: dict[str, list[str]] = {k: [] for k in nodes}
    for n in nodes.values():
        for d in n.deps:
            kids[d].append(n.key)
    heap = [(n.priority, n.order, k) for k, n in nodes.items() if indeg[k] == 0]
    heapq.heapify(heap)
    ordered = []
    while heap:
        _, _, k = heapq.heappop(heap)
        ordered.append(nodes[k])
        for c in kids[k]:
            indeg[c] -= 1
            if indeg[c] == 0:
                cn = nodes[c]
                heapq.heappush(heap, (cn.priority, cn.order, c))
    if len(ordered) != len(nodes):
        raise RuntimeError("cycle in motif DAG")
    return ordered
