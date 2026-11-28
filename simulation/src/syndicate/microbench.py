"""
Collective microbenchmarks (paper §6.6): time one collective on its own on a
topology under a given execution plan, so a JCT difference can be traced to a
specific collective and algorithm.

  python -m src.syndicate.microbench --topology rail --backend ns3 \
      --plan schedulers/syndicate/plans/moe-v1-rail-p1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config_loader import project_root
from ..io_util import write_json_replace
from .dag import Dag
from .plan import Plan, nccl_plan
from .runner import nccl_system, run_plan

MIB = 1 << 20
CASES = [
    ("AR 64MiB (TP activation)", "ALLREDUCE", 64 * MIB),
    ("AR 256MiB (DP gradient)", "ALLREDUCE", 256 * MIB),
    ("A2A 128MiB (MoE dispatch/combine)", "ALLTOALL", 128 * MIB),
]


def single_collective_dag(comm_type: str, size: int, motifs: int = 1) -> Dag:
    dag = Dag()
    c = dag.add("start", "comp", [], duration_us=1)
    dag.add("coll", "comm", [c.key], comm_type=comm_type, comm_size=size, collective="coll")
    return dag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True)
    ap.add_argument("--backend", default="ns3")
    ap.add_argument("--plan", help="plan json (default: NCCL plan)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--motifs", type=int, default=1)
    args = ap.parse_args()

    root = project_root()
    if args.plan:
        base = Plan.from_json(json.loads((root / args.plan).read_text(encoding="utf-8")))
    else:
        base = nccl_plan(args.topology, nccl_system(args.topology), [], 0)
    label = args.label or (Path(args.plan).stem if args.plan else "nccl")

    import src.syndicate.runner as R

    rows = []
    for name, ctype, size in CASES:
        plan = Plan.from_json({**base.to_json(), "motifs": {"coll": args.motifs}, "priority": {}})
        orig = R.training_dag
        R.training_dag = lambda *_a, _c=ctype, _s=size: single_collective_dag(_c, _s)
        try:
            r = run_plan(workload="llm-v1", topology=args.topology, plan=plan, passes=1,
                         backend=args.backend,
                         work_dir=root / "generated" / "syndicate" / "micro" / f"{args.topology}-{label}-{ctype}-{size}")
        finally:
            R.training_dag = orig
        t = (r.jct_us - 1.0) if r.ok else None
        rows.append({"case": name, "time_us": t, "busbw_GBps": round(size / (t * 1e3), 2) if t else None,
                     "ok": r.ok, "error": r.error})
        print(f"{args.topology:6s} {label:24s} {name:36s} {t}", flush=True)
    out = root / "results" / "syndicate" / "micro" / f"{args.topology}-{label}-{args.backend}.json"
    write_json_replace(out, {"topology": args.topology, "label": label, "backend": args.backend,
                             "plan": base.to_json(), "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
