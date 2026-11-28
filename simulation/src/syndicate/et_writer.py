"""Write an ordered motif DAG as per-NPU Chakra ET files (what ASTRA-sim reads)."""

from __future__ import annotations

from pathlib import Path

from .dag import Node

COMM_TYPES = {"ALLREDUCE": 0, "ALLTOALL": 6, "ALLGATHER": 2, "REDUCESCATTER": 7}


def write_et(ordered: list[Node], prefix: Path, num_npus: int) -> Path:
    # Imported lazily: only the Docker image has Chakra installed.
    from chakra.schema.protobuf.et_def_pb2 import (
        COMM_COLL_NODE,
        COMP_NODE,
        AttributeProto as Attr,
        GlobalMetadata,
        Node as PbNode,
    )
    from chakra.src.third_party.utils.protolib import encodeMessage

    ids = {n.key: i for i, n in enumerate(ordered)}
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for stale in prefix.parent.glob(f"{prefix.name}.*.et"):
        stale.unlink()

    msgs = []
    for n in ordered:
        pb = PbNode()
        pb.id = ids[n.key]
        pb.name = n.key
        pb.data_deps.extend(ids[d] for d in n.deps)
        if n.kind == "comm":
            pb.type = COMM_COLL_NODE
            # Text converter maps unknown types (incl. NONE) to 0 = ALL_REDUCE; keep that.
            pb.attr.append(Attr(name="comm_type", int64_val=COMM_TYPES.get(n.comm_type, 0)))
            pb.attr.append(Attr(name="comm_size", int64_val=n.comm_size))
        else:
            pb.type = COMP_NODE
            pb.duration_micros = n.duration_us
            if n.kind == "cpu":
                pb.attr.append(Attr(name="is_cpu_op", bool_val=True))
        msgs.append(pb)

    meta = GlobalMetadata(attr=[Attr(name="schema", string_val="1.0.2-chakra.0.0.4")])
    for npu in range(num_npus):
        with open(f"{prefix}.{npu}.et", "wb") as g:
            encodeMessage(g, meta)
            for pb in msgs:
                encodeMessage(g, pb)
    return prefix
