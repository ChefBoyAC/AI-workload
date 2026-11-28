"""
Run one SYNDICATE plan (or the NCCL-equivalent plan) through ASTRA-sim.

Every run uses its own work directory so many runs can go in parallel without
touching the shared `generated/` folder the rest of the team uses.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..config_loader import load_config, project_root
from ..io_util import write_json_replace
from ..ns3_backend import ns3_binary, ns3_root, prepare_ns3_inputs, run_ns3_cmd
from ..results_parser import parse_astra_log
from ..run_sim import astra_home
from ..workload.llm_params import llm_params_from_config
from ..workload.moe_params import moe_params_from_config
from ..workload.text_trace import build_llm_text_workload, build_moe_text_workload
from .dag import build_training_dag, parse_text_workload
from .et_writer import write_et
from .plan import Plan, apply_plan

NPUS = 16


def workload_text(workload: str) -> str:
    root = project_root()
    if workload == "llm-v1":
        return build_llm_text_workload(llm_params_from_config(load_config(root / "config" / "llm_v1_rail.yaml")))
    if workload == "moe-v1":
        return build_moe_text_workload(moe_params_from_config(load_config(root / "config" / "moe_rail.yaml")))
    raise ValueError(workload)


def training_dag(workload: str, passes: int):
    return build_training_dag(parse_text_workload(workload_text(workload)), passes=passes)


def nccl_system(topology: str) -> dict:
    return json.loads((project_root() / "schedulers" / "nccl" / f"{topology}.json").read_text(encoding="utf-8"))


@dataclass
class RunResult:
    ok: bool
    jct_us: float | None
    exposed_comm_us: float | None
    wall_s: float
    log_path: str
    error: str | None = None


def _analytical_binary(home: Path, topology: str) -> Path:
    # Congestion-aware analytical only supports 1-D topologies (Ring). Torus/Rail
    # use the congestion-unaware model; ns-3 validation catches mispredictions.
    kind = "Aware" if topology == "ring" else "Unaware"
    b = home / f"build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_{kind}"
    if not b.exists():
        raise FileNotFoundError(b)
    return b


def run_plan(
    *,
    workload: str,
    topology: str,
    plan: Plan,
    passes: int,
    backend: str,
    work_dir: Path,
    timeout_s: int = 3600,
) -> RunResult:
    """backend: 'ns3' (reported numbers) or 'analytical' (congestion-aware; optimizer cost model)."""
    root = project_root()
    home = astra_home()
    work_dir = work_dir.resolve()  # ns-3 runs from its own scratch dir
    work_dir.mkdir(parents=True, exist_ok=True)

    dag = training_dag(workload, passes)
    ordered = apply_plan(dag, plan)
    et_prefix = write_et(ordered, work_dir / "et" / "workload_et", NPUS)

    system = work_dir / "system.json"
    write_json_replace(system, plan.system_json(nccl_system(topology)))
    write_json_replace(work_dir / "plan.json", plan.to_json())
    remote = work_dir / "remote_memory.json"
    shutil.copyfile(root / "shared" / "remote_memory.json", remote)

    if backend == "ns3":
        network, logical = prepare_ns3_inputs(root=root, astra_home=home, topology=topology, out_dir=work_dir / "ns3")
        cmd = run_ns3_cmd(
            binary=ns3_binary(home), workload_prefix=et_prefix, system=system,
            network_config=network, remote_memory=remote, logical_topology=logical,
        )
        cwd = ns3_root(home) / "build" / "scratch"
    elif backend == "analytical":
        cmd = [
            str(_analytical_binary(home, topology)),
            f"--workload-configuration={et_prefix}",
            f"--system-configuration={system}",
            f"--network-configuration={root / 'topologies' / topology / 'network.yml'}",
            f"--remote-memory-configuration={remote}",
        ]
        cwd = None
    else:
        raise ValueError(backend)

    log_path = work_dir / "astra_sim.log"
    t0 = time.time()
    try:
        cp = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
        text = (cp.stdout or "") + "\n" + (cp.stderr or "")
        rc = cp.returncode
    except subprocess.TimeoutExpired as exc:
        text, rc = f"TIMEOUT {exc}", -1
    wall = time.time() - t0
    log_path.write_text(text, encoding="utf-8")
    if rc != 0:
        return RunResult(False, None, None, wall, str(log_path), f"exit {rc}: {text[-400:]}")
    try:
        parsed = parse_astra_log(text)
    except Exception as exc:  # noqa: BLE001
        return RunResult(False, None, None, wall, str(log_path), f"parse: {exc}")
    jct = parsed["total_cycles"] / 1000.0
    exposed = parsed["exposed_comm_cycles"] / 1000.0
    return RunResult(True, jct, exposed, wall, str(log_path))
