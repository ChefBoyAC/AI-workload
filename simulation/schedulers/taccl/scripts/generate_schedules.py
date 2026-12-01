#!/usr/bin/env python3
"""
Sketch-guided schedule generator for the TACCL feature branch.

Aligned with TACCL.pdf / NSDI'23 flow:
  communication sketch → synthesized schedule (MSCCL / TACCL-EF XML) → Chakra ET

Real `taccl solve` (Gurobi MILP) is preferred when available. Without Gurobi we emit
deterministic schedules whose *sends only use sketch-allowed logical edges*, so ns-3
Ring/Torus do not abort with 'NIC is alive'.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]  # schedulers/taccl
SIZES_MIB = (64, 128, 256)
NPUS = 16


def torus_edges() -> list[tuple[int, int]]:
    nx, ny, nz = 4, 2, 2

    def idx(x: int, y: int, z: int) -> int:
        return x + nx * (y + ny * z)

    edges: set[tuple[int, int]] = set()
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                a = idx(x, y, z)
                for b in (
                    idx((x + 1) % nx, y, z),
                    idx(x, (y + 1) % ny, z),
                    idx(x, y, (z + 1) % nz),
                ):
                    edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def ring_edges() -> list[tuple[int, int]]:
    return [(i, (i + 1) % NPUS) for i in range(NPUS)]


def rail_edges() -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    # Intra-node fully connected via switch (logical).
    for node in (0, 1):
        base = node * 8
        for i in range(8):
            for j in range(i + 1, 8):
                edges.add((base + i, base + j))
    # Rail relays.
    for i in range(8):
        edges.add((i, i + 8))
    return sorted(edges)


def load_sketch(topology: str) -> dict:
    path = ROOT / "sketches" / f"{topology}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def logical_adjacency(topology: str) -> dict[int, set[int]]:
    if topology == "ring":
        edges = ring_edges()
    elif topology == "rail":
        edges = rail_edges()
    elif topology == "torus":
        edges = torus_edges()
    else:
        raise ValueError(topology)
    adj: dict[int, set[int]] = {i: set() for i in range(NPUS)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def try_real_taccl(topology: str, collective: str, out_json: Path) -> bool:
    """Invoke upstream `taccl solve` when installed + licensed (Gurobi).

    Uses HubAndSpoke for our profiled topo JSON (node_invbws_list / no full links
    matrix). Prefer sketches/<topo>.taccl_solve.json (CLI schema) when present.
    Output dir is out_json.parent (-d); CLI has no -o for solve.
    """
    if shutil.which("taccl") is None:
        return False
    topo_file = ROOT / "topo" / f"{topology}.json"
    sketch_cli = ROOT / "sketches" / f"{topology}.taccl_solve.json"
    sketch_file = sketch_cli if sketch_cli.exists() else ROOT / "sketches" / f"{topology}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Upstream collective names are capitalized (Allgather, Alltoall, …).
    coll = collective[:1].upper() + collective[1:].lower()
    if coll == "Allreduce":
        coll = "Allgather"  # paper path: AG first, then `taccl combine` → AllReduce
    cmd = [
        "taccl",
        "solve",
        "HubAndSpoke",
        coll,
        "--topology-file",
        str(topo_file),
        "--sketch-file",
        str(sketch_file),
        "-d",
        str(out_json.parent),
        "-f",
    ]
    try:
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except OSError:
        return False
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "")[-800:]
        print(f"[taccl solve] skipped/failed: {err}", file=sys.stderr)
        return False
    # Solver writes a timestamped *.sccl.json into -d; copy/rename to out_json if needed.
    produced = sorted(out_json.parent.glob("*.sccl.json"), key=lambda p: p.stat().st_mtime)
    if produced:
        shutil.copyfile(produced[-1], out_json)
        print(f"[taccl solve] wrote {out_json} (from {produced[-1].name})")
        return True
    print(f"[taccl solve] finished but no *.sccl.json in {out_json.parent}", file=sys.stderr)
    return False


def _step(s: int, typ: str, off: int, cnt: int = 1) -> str:
    return (
        f'      <step s="{s}" type="{typ}" srcbuf="i" srcoff="{off}" '
        f'dstbuf="i" dstoff="{off}" cnt="{cnt}" depid="-1" deps="-1" hasdep="0"/>'
    )


def generate_ring_allreduce_xml(
    n: int,
    name: str,
    cycle: list[int],
    *,
    nchannels: int = 1,
    chunkup: int = 1,
) -> str:
    """Ring AllReduce on a sketch-legal Hamiltonian cycle (RS + AG)."""
    if len(cycle) != n or sorted(cycle) != list(range(n)):
        raise ValueError(f"cycle must be a permutation of 0..{n-1}")
    pos = {gpu: i for i, gpu in enumerate(cycle)}
    nxt = {cycle[i]: cycle[(i + 1) % n] for i in range(n)}
    prv = {cycle[i]: cycle[(i - 1) % n] for i in range(n)}
    # TACCL.pdf: small messages → more parallelism; large → ring-like (fewer channels).
    nchunks = n * max(chunkup, 1)

    lines = [
        f'<algo name="{name}" proto="Simple" nchannels="{nchannels}" '
        f'nchunksperloop="{nchunks}" ngpus="{n}" coll="allreduce" inplace="1">'
    ]
    for gpu in range(n):
        send = nxt[gpu]
        recv = prv[gpu]
        gi = pos[gpu]
        lines.append(
            f'  <gpu id="{gpu}" i_chunks="{nchunks}" o_chunks="0" s_chunks="0">'
        )
        for ch in range(nchannels):
            lines.append(
                f'    <tb id="{ch}" send="{send}" recv="{recv}" chan="{ch}">'
            )
            s = 0
            for k in range(n - 1):
                off = cycle[(gi - k) % n] + ch * n
                if off >= nchunks:
                    off %= nchunks
                lines.append(_step(s, "s", off))
                s += 1
                off_r = cycle[(gi - 1 - k) % n] + ch * n
                if off_r >= nchunks:
                    off_r %= nchunks
                lines.append(_step(s, "rrc", off_r))
                s += 1
            for k in range(n - 1):
                off = cycle[(gi - k) % n] + ch * n
                if off >= nchunks:
                    off %= nchunks
                lines.append(_step(s, "s", off))
                s += 1
                off_r = cycle[(gi - 1 - k) % n] + ch * n
                if off_r >= nchunks:
                    off_r %= nchunks
                lines.append(_step(s, "r", off_r))
                s += 1
            lines.append("    </tb>")
        lines.append("  </gpu>")
    lines.append("</algo>")
    return "\n".join(lines) + "\n"


def hamiltonian_cycle(topology: str) -> list[int]:
    """
    One circulation whose consecutive hops are sketch-legal edges.
    Used for neighbor-only AllToAll (avoids ns-3 'NIC is alive' on Ring/Torus).
    """
    if topology == "ring":
        return list(range(NPUS))
    if topology == "rail":
        # Snake: node0 left→right, cross rail 7↔15, node1 right→left, cross rail 8↔0.
        return [0, 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12, 11, 10, 9, 8]
    if topology == "torus":
        # Serpentine through xy planes then wrap in z (4x2x2).
        # ids: x + 4*(y + 2*z)
        return [0, 1, 2, 3, 7, 6, 5, 4, 12, 13, 14, 15, 11, 10, 9, 8]
    raise ValueError(topology)


def size_policy(size_mib: int) -> tuple[int, int]:
    """
    Map payload size → (nchannels, chunkup) from TACCL.pdf guidance:
    small/moderate → more parallelism; large → ring-like fewer channels.
    """
    if size_mib <= 64:
        return 2, 2  # ~max connections / more chunks
    if size_mib <= 128:
        return 2, 1
    return 1, 1  # uc-min / large-message style


def generate_neighbor_alltoall_xml(
    n: int,
    adj: dict[int, set[int]],
    name: str,
    cycle: list[int],
    *,
    nchannels: int = 1,
    chunkup: int = 1,
) -> str:
    """AllToAll via repeated sends along a sketch-legal Hamiltonian cycle."""
    if len(cycle) != n or sorted(cycle) != list(range(n)):
        raise ValueError(f"cycle must be a permutation of 0..{n-1}, got {cycle}")
    pos = {gpu: i for i, gpu in enumerate(cycle)}
    nxt = {cycle[i]: cycle[(i + 1) % n] for i in range(n)}
    prv = {cycle[i]: cycle[(i - 1) % n] for i in range(n)}
    for g, d in nxt.items():
        if d not in adj[g]:
            raise ValueError(f"cycle hop {g}->{d} not in sketch adjacency")
    nchunks = n * max(chunkup, 1)

    lines = [
        f'<algo name="{name}" proto="Simple" nchannels="{nchannels}" '
        f'nchunksperloop="{nchunks}" ngpus="{n}" coll="alltoall" inplace="0">'
    ]
    for gpu in range(n):
        send = nxt[gpu]
        recv = prv[gpu]
        lines.append(
            f'  <gpu id="{gpu}" i_chunks="{nchunks}" o_chunks="{nchunks}" s_chunks="0">'
        )
        for ch in range(nchannels):
            lines.append(
                f'    <tb id="{ch}" send="{send}" recv="{recv}" chan="{ch}">'
            )
            s = 0
            gi = pos[gpu]
            for k in range(n - 1):
                off = (cycle[(gi - k) % n] + ch * n) % nchunks
                lines.append(_step(s, "s", off))
                s += 1
                off_r = (cycle[(gi - 1 - k) % n] + ch * n) % nchunks
                lines.append(_step(s, "r", off_r))
                s += 1
            lines.append("    </tb>")
        lines.append("  </gpu>")
    lines.append("</algo>")
    return "\n".join(lines) + "\n"


def write_schedule_artifacts(topology: str) -> list[Path]:
    sketch = load_sketch(topology)
    adj = logical_adjacency(topology)
    out_dir = ROOT / "schedules" / topology
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    manifest = {
        "topology": topology,
        "sketch": str(ROOT / "sketches" / f"{topology}.json"),
        "topo_profile": str(ROOT / "topo" / f"{topology}.json"),
        "npus": NPUS,
        "synthesis": "sketch_guided_fallback",
        "sizes_mib": list(SIZES_MIB),
        "collectives": {},
    }

    cycle = hamiltonian_cycle(topology)
    for coll in ("allreduce", "alltoall"):
        taccl_json = out_dir / f"{coll}.taccl.json"
        used_real = try_real_taccl(
            topology, coll.capitalize().replace("alltoall", "Alltoall"), taccl_json
        )
        if used_real:
            manifest["synthesis"] = "taccl_solve"
            manifest["collectives"][coll] = {"algorithm_json": str(taccl_json)}

        # Default (256 MiB / large-message) schedule.
        nch, cup = size_policy(256)
        if coll == "allreduce":
            xml_body = generate_ring_allreduce_xml(
                NPUS, f"taccl_{topology}_allreduce", cycle, nchannels=nch, chunkup=cup
            )
        else:
            xml_body = generate_neighbor_alltoall_xml(
                NPUS, adj, f"taccl_{topology}_alltoall", cycle, nchannels=nch, chunkup=cup
            )
        xml_path = out_dir / f"{coll}.xml"
        xml_path.write_text(xml_body, encoding="utf-8")
        written.append(xml_path)
        manifest["collectives"].setdefault(coll, {})["xml"] = str(xml_path)
        manifest["collectives"][coll]["sketch_chunkup"] = sketch.get("hyperparameters", {}).get(
            "input_chunkup", 1
        )

        # Size-specific schedules (TACCL.pdf switch/chunk policy by message size).
        for size in SIZES_MIB:
            nch, cup = size_policy(size)
            if coll == "allreduce":
                body = generate_ring_allreduce_xml(
                    NPUS,
                    f"taccl_{topology}_allreduce_{size}mib",
                    cycle,
                    nchannels=nch,
                    chunkup=cup,
                )
            else:
                body = generate_neighbor_alltoall_xml(
                    NPUS,
                    adj,
                    f"taccl_{topology}_alltoall_{size}mib",
                    cycle,
                    nchannels=nch,
                    chunkup=cup,
                )
            sized = out_dir / f"{coll}_{size}mib.xml"
            header = (
                f"<!-- intended_coll_size_mib={size} topology={topology} "
                f"nchannels={nch} chunkup={cup} sketch-guided -->\n"
            )
            sized.write_text(header + body, encoding="utf-8")
            written.append(sized)

    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written.append(man_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topology",
        choices=["ring", "rail", "torus", "all"],
        default="all",
    )
    args = parser.parse_args()
    topologies = ["ring", "rail", "torus"] if args.topology == "all" else [args.topology]
    for topo in topologies:
        paths = write_schedule_artifacts(topo)
        print(f"{topo}: wrote {len(paths)} schedule artifacts under {ROOT / 'schedules' / topo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
