"""
SYNDICATE central optimizer: MCMC (Metropolis-Hastings) search over plans
(paper §4.3.1, Pseudocode 1), then ns-3 validation of the best candidates.

  cost model    ASTRA-sim analytical congestion-aware backend (fast). The paper's
                optimizer likewise simulates plans against a cost model built from
                microbenchmarks, then refines with feedback from real runs (§4.4).
  start (G*)    the NCCL plan: same algorithms/chunking NCCL uses, k=1, FIFO order
  proposal      change one choice at random (plan.mutate)
  accept        alpha = min(1, exp(beta * (C* - C_temp)))
  stop          iteration budget, or no improvement for half of the iterations run
  validate      re-run the top-N distinct plans + G* on ns-3; report the best

Usage (inside the Docker image, from /workspace):
  python -m src.syndicate.search --workload moe-v1 --topology rail --passes 1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config_loader import project_root
from ..io_util import write_json_replace
from .plan import Plan, mutate, nccl_plan
from .runner import nccl_system, run_plan, training_dag


def _chain(args, seed: int, start: Plan, cache: dict, lock, scratch: Path) -> list[dict]:
    rng = random.Random(seed)
    trace = []

    def cost(plan: Plan) -> float:
        k = plan.key()
        with lock:
            if k in cache:
                return cache[k]
        r = run_plan(
            workload=args.workload, topology=args.topology, plan=plan, passes=args.passes,
            backend="analytical", work_dir=scratch / f"c{seed}", timeout_s=600,
        )
        c = r.jct_us if r.ok else math.inf
        with lock:
            cache[k] = c
        return c

    cur, cur_c = start, cost(start)
    best_c = cur_c
    beta = 1.0 / (args.temperature * cur_c)
    last_improve = 0
    for it in range(1, args.iters + 1):
        prop = mutate(cur, rng)
        c = cost(prop)
        alpha = 1.0 if c <= cur_c else (0.0 if math.isinf(c) else math.exp(beta * (cur_c - c)))
        accepted = rng.random() < alpha
        trace.append({"chain": seed, "iter": it, "cost_us": c, "accepted": accepted, "plan": prop.to_json()})
        if accepted:
            cur, cur_c = prop, c
        if c < best_c - 1e-6:
            best_c, last_improve = c, it
        if it >= args.min_iters and it - last_improve > it / 2:
            break
    return trace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True, choices=["llm-v1", "moe-v1"])
    ap.add_argument("--topology", required=True, choices=["ring", "rail", "torus"])
    ap.add_argument("--passes", type=int, default=1, help="training iterations in the DAG")
    ap.add_argument("--iters", type=int, default=120, help="MCMC proposals per chain")
    ap.add_argument("--min-iters", type=int, default=40)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.01, help="a T-fraction worse plan is accepted w.p. 1/e")
    ap.add_argument("--validate", type=int, default=3, help="top-N plans re-run on ns-3")
    ap.add_argument("--enforcer-us", type=int, default=5)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--out", default="results/syndicate")
    args = ap.parse_args()

    root = project_root()
    tag = f"{args.workload}-{args.topology}-p{args.passes}"
    scratch = root / "generated" / "syndicate" / tag
    out_dir = root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    collectives = training_dag(args.workload, args.passes).collectives()
    start = nccl_plan(args.topology, nccl_system(args.topology), collectives, args.enforcer_us)

    import threading

    cache: dict[str, float] = {}
    lock = threading.Lock()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.chains) as ex:
        futs = [ex.submit(_chain, args, args.seed + i, start, cache, lock, scratch) for i in range(args.chains)]
        trace = [row for f in futs for row in f.result()]
    search_s = time.time() - t0

    # Top-N distinct plans by analytical cost, plus the start plan (NCCL plan + enforcer).
    seen: dict[str, dict] = {}
    for row in sorted(trace, key=lambda r: r["cost_us"]):
        k = Plan.from_json(row["plan"]).key()
        if k not in seen and math.isfinite(row["cost_us"]):
            seen[k] = row
        if len(seen) >= args.validate:
            break
    candidates = [("start", start, cache.get(start.key()))] + [
        (f"top{i+1}", Plan.from_json(r["plan"]), r["cost_us"]) for i, r in enumerate(seen.values())
    ]

    validated = []
    for name, plan, a_cost in candidates:
        r = run_plan(
            workload=args.workload, topology=args.topology, plan=plan, passes=args.passes,
            backend="ns3", work_dir=scratch / f"ns3-{name}", timeout_s=2400,
        )
        validated.append({
            "name": name, "analytical_us": a_cost, "ns3_ok": r.ok, "ns3_jct_us": r.jct_us,
            "ns3_exposed_comm_us": r.exposed_comm_us, "ns3_wall_s": round(r.wall_s, 1),
            "error": r.error, "plan": plan.to_json(),
        })
        print(f"[validate] {name}: analytical={a_cost} ns3={r.jct_us} ok={r.ok} ({r.wall_s:.0f}s)", flush=True)

    ok = [v for v in validated if v["ns3_ok"]]
    best = min(ok, key=lambda v: v["ns3_jct_us"]) if ok else None
    doc = {
        "config": tag, "workload": args.workload, "topology": args.topology, "passes": args.passes,
        "enforcer_us": args.enforcer_us, "chains": args.chains, "iters": args.iters,
        "temperature": args.temperature, "search_seconds": round(search_s, 1),
        "evaluated_plans": len(cache), "proposals": len(trace),
        "start_analytical_us": cache.get(start.key()),
        "best_analytical_us": min(cache.values()) if cache else None,
        "validated": validated, "best": best,
    }
    write_json_replace(out_dir / f"search-{tag}.json", doc)
    write_json_replace(out_dir / f"trace-{tag}.json", trace)
    if best:
        plans_dir = root / "schedulers" / "syndicate" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        write_json_replace(plans_dir / f"{tag}.json", best["plan"])
    print(json.dumps({k: doc[k] for k in ("config", "evaluated_plans", "start_analytical_us", "best_analytical_us")}))
    print("BEST:", json.dumps(best, indent=1) if best else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
