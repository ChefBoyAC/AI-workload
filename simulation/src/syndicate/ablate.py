"""
Ablation: apply one part of SYNDICATE's chosen plan at a time to the start plan
(NCCL plan + enforcer) on ns-3, to attribute the JCT change to a specific choice.

  python -m src.syndicate.ablate --workload llm-v1 --topology torus
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from ..config_loader import project_root
from ..io_util import write_json_replace
from .plan import Plan, nccl_plan
from .runner import nccl_system, run_plan, training_dag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--enforcer-us", type=int, default=5)
    args = ap.parse_args()
    root = project_root()
    tag = f"{args.workload}-{args.topology}-p1"
    best = Plan.from_json(json.loads((root / "schedulers/syndicate/plans" / f"{tag}.json").read_text(encoding="utf-8")))
    start = nccl_plan(args.topology, nccl_system(args.topology), training_dag(args.workload, 1).collectives(),
                      args.enforcer_us)

    def variant(**kw):
        return Plan.from_json({**start.to_json(), **kw})

    variants = {
        "algorithms": variant(ar_impl=best.ar_impl, a2a_impl=best.a2a_impl),
        "chunking": variant(splits=best.splits, active_chunks=best.active_chunks),
        "inter_dim": variant(inter_dim=best.inter_dim),
        "motifs+order": variant(motifs=best.motifs, priority=best.priority),
        "no_enforcer_best": Plan.from_json({**best.to_json(), "enforcer_us": 0}),
    }
    # Drop variants identical to the start plan (nothing to measure).
    variants = {k: v for k, v in variants.items() if v.key() != start.key()}

    def run(item):
        name, plan = item
        r = run_plan(workload=args.workload, topology=args.topology, plan=plan, passes=1, backend="ns3",
                     work_dir=root / "generated" / "syndicate" / "ablate" / f"{tag}-{name}", timeout_s=2400)
        print(f"[ablate] {tag} {name}: {r.jct_us} ({r.wall_s:.0f}s) {r.error or ''}", flush=True)
        return {"variant": name, "jct_us": r.jct_us, "exposed_comm_us": r.exposed_comm_us, "ok": r.ok,
                "plan": plan.to_json()}

    with ThreadPoolExecutor(max_workers=len(variants)) as ex:
        rows = list(ex.map(run, variants.items()))
    write_json_replace(root / "results" / "syndicate" / f"ablation-{tag}.json", {"config": tag, "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
