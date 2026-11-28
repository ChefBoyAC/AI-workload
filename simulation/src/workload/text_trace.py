"""
Convert MoE / LLM params into an ASTRA-sim 1.0 text workload.

Phase C uses Chakra's Text converter → per-NPU `.et` files
  (workload_et.0.et … workload_et.15.et).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..io_util import write_text_replace
from .llm_params import LlmParams
from .moe_params import MoEParams


class _HasStubAndSteps(Protocol):
    compute_stub_ns: int
    training_steps: int


def build_moe_text_workload(
    params: MoEParams, *, motifs: int = 1, motif_delay_ns: int = 0
) -> str:
    """MoE layers: TP AR → EP A2A dispatch → EP A2A combine → DP AR.

    motifs > 1 enables the SYNDICATE-inspired split (see _layers).
    """
    stub = max(params.compute_stub_ns, 1)
    act = params.payload_bytes("activation")
    moe = params.payload_bytes("moe_routed_aggregate")
    grad = params.payload_bytes("dp_gradient_bucket")
    expert_compute = stub * params.experts_per_ep_rank

    m = {"motifs": motifs, "motif_delay_ns": motif_delay_ns}
    layers = [
        *_layers("tp_activation", fwd_comp=stub, fwd_type="ALLREDUCE", fwd_size=act, **m),
        *_layers("moe_dispatch", fwd_comp=stub, fwd_type="ALLTOALL", fwd_size=moe, **m),
        *_layers("moe_combine", fwd_comp=expert_compute, fwd_type="ALLTOALL", fwd_size=moe, **m),
        *_layers(
            "dp_grad_bucket",
            fwd_comp=stub,
            fwd_type="NONE",
            fwd_size=0,
            wg_comp=stub,
            wg_type="ALLREDUCE",
            wg_size=grad,
            **m,
        ),
    ]
    return _format_data_workload(layers, params.training_steps)


def build_llm_text_workload(
    params: LlmParams, *, motifs: int = 1, motif_delay_ns: int = 0
) -> str:
    """LLM-v1 layers: TP AllReduce(activation) → DP AllReduce(grad).

    motifs > 1 enables the SYNDICATE-inspired split (see _layers).
    """
    stub = max(params.compute_stub_ns, 1)
    act = params.payload_bytes("activation")
    grad = params.payload_bytes("dp_gradient_bucket")

    m = {"motifs": motifs, "motif_delay_ns": motif_delay_ns}
    layers = [
        *_layers("tp_activation", fwd_comp=stub, fwd_type="ALLREDUCE", fwd_size=act, **m),
        *_layers(
            "dp_grad_bucket",
            fwd_comp=stub,
            fwd_type="NONE",
            fwd_size=0,
            wg_comp=stub,
            wg_type="ALLREDUCE",
            wg_size=grad,
            **m,
        ),
    ]
    return _format_data_workload(layers, params.training_steps)


def write_moe_text_workload(
    params: MoEParams, output_dir: Path, *, motifs: int = 1, motif_delay_ns: int = 0
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "moe_workload.txt"
    write_text_replace(
        path, build_moe_text_workload(params, motifs=motifs, motif_delay_ns=motif_delay_ns)
    )
    return path


def write_llm_text_workload(
    params: LlmParams, output_dir: Path, *, motifs: int = 1, motif_delay_ns: int = 0
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "llm_v1_workload.txt"
    write_text_replace(
        path, build_llm_text_workload(params, motifs=motifs, motif_delay_ns=motif_delay_ns)
    )
    return path


# Back-compat alias used by older generate imports.
def write_text_workload(params: MoEParams, output_dir: Path) -> Path:
    return write_moe_text_workload(params, output_dir)


def _format_data_workload(layers: list[str], training_steps: int) -> str:
    """
    Emit Chakra text with HYBRID_DATA_MODEL so forward collectives are kept.

    Plain DATA mode only converts weight-gradient (WG) communication, which
    zeroed out TP AllReduce / MoE AllToAll and left only the DP gradient AR.
    HYBRID_DATA_MODEL keeps forward + WG collectives for the matrix baseline.
    """
    expanded = layers * training_steps
    lines = ["HYBRID_DATA_MODEL", str(len(expanded)), *expanded]
    return "\n".join(lines) + "\n"


def _layers(
    name: str,
    *,
    fwd_comp: int,
    fwd_type: str,
    fwd_size: int,
    wg_comp: int = 1,
    wg_type: str = "NONE",
    wg_size: int = 0,
    motifs: int = 1,
    motif_delay_ns: int = 0,
) -> list[str]:
    """
    One layer, or k SYNDICATE-inspired motif layers when motifs > 1.

    Each collective is cut into k equal motifs (remainder bytes go to the last).
    Layer order in the text trace is the dependency order, so motifs of one
    collective run back to back in the order emitted here. Motif 0 keeps the
    layer's real compute; every later motif gets `motif_delay_ns` of compute
    in front of its transfer, which models SYNDICATE's per-motif enforcer cost.
    """
    if motifs <= 1 or (fwd_size == 0 and wg_size == 0):
        return [
            _layer(
                name,
                fwd_comp=fwd_comp, fwd_type=fwd_type, fwd_size=fwd_size,
                wg_comp=wg_comp, wg_type=wg_type, wg_size=wg_size,
            )
        ]
    delay = max(motif_delay_ns, 1)
    out = []
    for i in range(motifs):
        last = i == motifs - 1
        f = fwd_size // motifs + (fwd_size % motifs if last else 0)
        w = wg_size // motifs + (wg_size % motifs if last else 0)
        out.append(
            _layer(
                f"{name}_m{i}",
                # Enforcer delay sits right before the phase that carries the motif.
                fwd_comp=fwd_comp if i == 0 else (delay if f else 1),
                fwd_type=fwd_type if f else "NONE",
                fwd_size=f,
                wg_comp=wg_comp if i == 0 else (delay if w else 1),
                wg_type=wg_type if w else "NONE",
                wg_size=w,
            )
        )
    return out


def _layer(
    name: str,
    *,
    fwd_comp: int,
    fwd_type: str,
    fwd_size: int,
    ig_comp: int = 1,
    ig_type: str = "NONE",
    ig_size: int = 0,
    wg_comp: int = 1,
    wg_type: str = "NONE",
    wg_size: int = 0,
    delay: int = 0,
) -> str:
    """One layer line; fields must stay on a single line for the converter."""
    return (
        f"{name} -1 {fwd_comp} {fwd_type} {fwd_size} "
        f"{ig_comp} {ig_type} {ig_size} "
        f"{wg_comp} {wg_type} {wg_size} {delay}"
    )
