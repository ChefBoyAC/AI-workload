"""
Copy each config's best ns-3 SYNDICATE run into results/ns3/ in the same format
as the NCCL files (syndicate-<llm|moe>-<topology>.json + .astra_sim.log), and
print the Progress Report 2 table.

  python -m src.syndicate.export
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..config_loader import project_root
from ..io_util import write_json_replace
from ..results_parser import build_results_document

NCCL_DOC = {  # results/ns3/nccl-*.json
    ("llm-v1", "torus"): "nccl-llm-torus", ("llm-v1", "ring"): "nccl-llm-ring",
    ("llm-v1", "rail"): "nccl-llm-rail", ("moe-v1", "torus"): "nccl-moe-torus",
    ("moe-v1", "ring"): "nccl-moe-ring", ("moe-v1", "rail"): "nccl-moe-rail",
}


def main() -> int:
    root = project_root()
    out = root / "results" / "ns3"
    rows = []
    for (wl, topo), nccl_name in NCCL_DOC.items():
        tag = f"{wl}-{topo}-p1"
        search = root / "results" / "syndicate" / f"search-{tag}.json"
        if not search.exists():
            print(f"skip {tag}: no search yet")
            continue
        doc = json.loads(search.read_text(encoding="utf-8"))
        best = doc["best"]
        log_src = root / "generated" / "syndicate" / tag / f"ns3-{best['name']}" / "astra_sim.log"
        short = f"syndicate-{wl.split('-')[0]}-{topo}"
        shutil.copyfile(log_src, out / f"{short}.astra_sim.log")
        nccl_wl = json.loads((out / f"{nccl_name}.json").read_text(encoding="utf-8"))
        res = build_results_document(
            run_name=f"{wl}_{topo}_syndicate_ns3",
            log_text=log_src.read_text(encoding="utf-8"),
            workload_doc={"total_message_size_mib": nccl_wl["message_size_detail"]["total_message_size_mib"],
                          "training_steps": 1},
            extra={"workload": wl, "topology": topo, "scheduler": "syndicate", "backend": "ns3",
                   "npus": 16, "passes": 1, "plan": best["plan"], "selected_candidate": best["name"],
                   "search": f"results/syndicate/search-{tag}.json"},
        )
        res["message_size_detail"] = nccl_wl["message_size_detail"]
        res["metrics"]["Total Message Size (MiB, from workload contract)"] = nccl_wl["metrics"][
            "Total Message Size (MiB, from workload contract)"]
        write_json_replace(out / f"{short}.json", res)
        nccl = nccl_wl["jct_proxy_us"]
        rows.append((wl, topo, nccl, res["jct_proxy_us"]))

    print(f"{'config':16s} {'NCCL us':>10s} {'SYNDICATE us':>13s} {'speedup':>8s}")
    for wl, topo, n, s in rows:
        print(f"{wl+' '+topo:16s} {n:10.1f} {s:13.1f} {n/s:8.4f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
