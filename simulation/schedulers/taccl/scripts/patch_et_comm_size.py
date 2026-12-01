#!/usr/bin/env python3
"""
Add Astra-required `comm_size` attrs to CollectiveAPI ETs.

Working Astra samples include comm_size on every COMM_SEND/RECV node.
The CollectiveAPI MSCCL→Chakra converter we used omitted it, which makes
Astra abort with: Attribute comm_size not found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from chakra.schema.protobuf.et_def_pb2 import (
    AttributeProto as ChakraAttr,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    GlobalMetadata,
    Node,
)
from chakra.src.third_party.utils.protolib import (
    decodeMessage as decode_message,
    encodeMessage as encode_message,
)


def _attr_map(node: Node) -> dict:
    out = {}
    for a in node.attr:
        if a.HasField("int64_val"):
            out[a.name] = a.int64_val
        elif a.HasField("int32_val"):
            out[a.name] = a.int32_val
        elif a.HasField("string_val"):
            out[a.name] = a.string_val
    return out


def chunk_scale(coll_dir: Path) -> int:
    """
    How many times finer the real chunks are than the ET's `total_chunk_cnt` says.

    `taccl combine` builds AllReduce from an Allgather solution, and `ncclize`
    writes it in Allgather shape: each rank owns `i_chunks` (= chunkup) chunks and
    keeps every other rank's chunks in scratch, so i_chunks + s_chunks equals
    ngpus * i_chunks. The schedule therefore moves buffer / (ngpus * chunkup) per
    chunk, while `total_chunk_cnt` only reports chunkup. Dividing by chunkup alone
    made every AllReduce message ngpus (16) times too large.

    AllToAll XMLs, and the sketch-guided ring XMLs, already report the full chunk
    count, so they are left unscaled.
    """
    if not coll_dir.name.startswith("allreduce_"):
        return 1
    xml = coll_dir / "collective.xml"
    if not xml.exists():
        print(f"warn: no collective.xml in {coll_dir}; AllReduce left unscaled", file=sys.stderr)
        return 1
    text = xml.read_text(encoding="utf-8")
    algo = re.search(r'<algo\b[^>]*\bngpus="(\d+)"', text)
    gpu = re.search(r'<gpu\b[^>]*\bi_chunks="(\d+)"[^>]*\bs_chunks="(\d+)"', text)
    if not algo or not gpu:
        print(f"warn: cannot read chunk layout from {xml}; left unscaled", file=sys.stderr)
        return 1
    ngpus, i_chunks, s_chunks = int(algo.group(1)), int(gpu.group(1)), int(gpu.group(2))
    return ngpus if i_chunks + s_chunks == ngpus * i_chunks else 1


def patch_file(path: Path, total_bytes: int, scale: int = 1) -> None:
    nodes: list[Node] = []
    with path.open("rb") as f:
        md = GlobalMetadata()
        decode_message(f, md)
        while True:
            node = Node()
            if not decode_message(f, node):
                break
            nodes.append(node)

    changed = 0
    for node in nodes:
        if node.type not in (COMM_SEND_NODE, COMM_RECV_NODE):
            continue
        attrs = _attr_map(node)
        total_chunks = int(attrs.get("total_chunk_cnt") or 1) * scale
        msg_chunks = int(attrs.get("msg_chunk_cnt") or 1)
        size = max(int(total_bytes * msg_chunks / max(total_chunks, 1)), 1)
        # Upsert comm_size so size-bucket dirs always match intended bytes.
        found = False
        for a in node.attr:
            if a.name == "comm_size":
                a.int64_val = size
                found = True
                break
        if not found:
            node.attr.append(ChakraAttr(name="comm_size", int64_val=size))
        changed += 1

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        encode_message(f, md)
        for node in nodes:
            encode_message(f, node)
    tmp.replace(path)
    print(
        f"patched {path.parent.parent.name}/{path.parent.name}/{path.name}: comm_size on "
        f"{changed} nodes (total_bytes={total_bytes}, chunk_scale={scale})"
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "collectives"
    scales: dict[Path, int] = {}
    for et in sorted(root.glob("*/*/*.et")):
        m = re.search(r"_(\d+)mib", str(et.parent.name))
        if not m:
            print(f"skip (no size in path): {et}", file=sys.stderr)
            continue
        size_mib = int(m.group(1))
        if et.parent not in scales:
            scales[et.parent] = chunk_scale(et.parent)
        patch_file(et, size_mib * 1024 * 1024, scales[et.parent])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
