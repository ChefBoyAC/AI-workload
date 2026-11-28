"""
Training DAG for the SYNDICATE-inspired scheduler.

`build_training_dag` rebuilds, node for node, the graph that Chakra's
`TextConverter.convert_hybrid_data_model` makes from the shared text workload
(the graph every other scheduler column runs). Keeping it identical means a
SYNDICATE plan that changes nothing reproduces the NCCL JCT exactly, so any
JCT gap comes only from what SYNDICATE changes.

Units follow Chakra: compute durations are microseconds, comm sizes are bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Node:
    key: str                    # unique, stable name
    kind: str                   # "comp" | "comm" | "cpu"
    order: tuple                # creation order (a topological order)
    duration_us: int = 0
    comm_type: str = "NONE"     # ALLREDUCE | ALLTOALL | ALLGATHER | REDUCESCATTER | NONE
    comm_size: int = 0
    deps: list[str] = field(default_factory=list)
    collective: str | None = None   # logical comm-op this node belongs to
    pass_idx: int = 0
    priority: int = 0           # schedule priority (lower runs first)


@dataclass
class LayerSpec:
    name: str
    fwd_comp: int
    fwd_type: str
    fwd_size: int
    ig_comp: int
    ig_type: str
    ig_size: int
    wg_comp: int
    wg_type: str
    wg_size: int


def parse_text_workload(text: str) -> list[LayerSpec]:
    """Parse the HYBRID_DATA_MODEL text the shared generators write."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if lines[0].split()[0] != "HYBRID_DATA_MODEL":
        raise ValueError(f"Expected HYBRID_DATA_MODEL, got {lines[0]!r}")
    n = int(lines[1])
    layers = []
    for ln in lines[2 : 2 + n]:
        c = ln.split()
        layers.append(
            LayerSpec(
                name=c[0],
                fwd_comp=int(c[2]), fwd_type=c[3], fwd_size=int(c[4]),
                ig_comp=int(c[5]), ig_type=c[6], ig_size=int(c[7]),
                wg_comp=int(c[8]), wg_type=c[9], wg_size=int(c[10]),
            )
        )
    return layers


class Dag:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self._seq = 0

    def add(self, key: str, kind: str, deps: list[str] | None = None, **kw) -> Node:
        if key in self.nodes:
            raise KeyError(f"duplicate node {key}")
        node = Node(key=key, kind=kind, order=(self._seq,), deps=list(deps or []), **kw)
        self._seq += 1
        self.nodes[key] = node
        return node

    def children(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {k: [] for k in self.nodes}
        for n in self.nodes.values():
            for d in n.deps:
                out[d].append(n.key)
        return out

    def collectives(self) -> list[str]:
        """Logical comm-ops that move bytes (size-0 placeholders excluded)."""
        seen: dict[str, None] = {}
        for n in sorted(self.nodes.values(), key=lambda x: x.order):
            if n.kind == "comm" and n.comm_size > 0 and n.collective:
                seen.setdefault(n.collective, None)
        return list(seen)


def build_training_dag(layers: list[LayerSpec], passes: int = 1) -> Dag:
    """Mirror of Chakra convert_hybrid_data_model (same nodes, same edges)."""
    dag = Dag()
    n = len(layers)
    wg_comm: dict[int, str] = {}
    for p in range(passes):
        fwd_comm: dict[int, str] = {}
        ig_comm: dict[int, str] = {}
        wg_comp: dict[int, str] = {}
        last_fwd_comm = None
        for i, L in enumerate(layers):
            deps = []
            if i in wg_comm:
                deps.append(wg_comm[i])
            if i != 0:
                deps.append(fwd_comm[i - 1])
            c = dag.add(f"p{p}.{L.name}.FWD", "comp", deps, duration_us=L.fwd_comp, pass_idx=p)
            m = dag.add(
                f"p{p}.{L.name}.FWD_COMM", "comm", [c.key],
                comm_type=L.fwd_type, comm_size=L.fwd_size,
                collective=f"{L.name}.FWD", pass_idx=p,
            )
            fwd_comm[i] = m.key
            last_fwd_comm = m.key
        for idx, L in enumerate(reversed(layers)):
            i = n - 1 - idx
            if idx == 0:
                deps = [last_fwd_comm]
            else:
                prev = i + 1
                deps = [wg_comp[prev], ig_comm[prev]]
            ig = dag.add(f"p{p}.{L.name}.BWD_IG", "comp", deps, duration_us=L.ig_comp, pass_idx=p)
            if idx != n - 1:
                m = dag.add(
                    f"p{p}.{L.name}.IG_COMM", "comm", [ig.key],
                    comm_type=L.ig_type, comm_size=L.ig_size,
                    collective=f"{L.name}.IG", pass_idx=p,
                )
                ig_comm[i] = m.key
            wc = dag.add(f"p{p}.{L.name}.BWD_WG", "comp", [ig.key], duration_us=L.wg_comp, pass_idx=p)
            wg_comp[i] = wc.key
            wm = dag.add(
                f"p{p}.{L.name}.WG_COMM", "comm", [wc.key],
                comm_type=L.wg_type, comm_size=L.wg_size,
                collective=f"{L.name}.WG", pass_idx=p,
            )
            wg_comm[i] = wm.key
    return dag
