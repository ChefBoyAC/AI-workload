#!/usr/bin/env bash
# Execute from the host. The shared compose image must already be built.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/ns3
mkdir -p "$out"
for workload in llm moe; do
  for topology in ring torus rail; do
    if [[ "${RERUN_NCCL:-0}" == 1 ]]; then schedulers=(nccl cadentflow); else schedulers=(cadentflow); fi
    for scheduler in "${schedulers[@]}"; do
      prefix="$out/$scheduler-$workload-$topology"
      if [[ "$scheduler" == nccl ]]; then prefix="$out/nccl-paired-$workload-$topology"; fi
      rm -f generated/results.json generated/astra_sim.log generated/cadentflow-priorities.json
      echo "=== $scheduler / $workload / $topology ==="
      docker compose run --rm -e SCHEDULER="$scheduler" -e BACKEND=ns3 -e GENERATE=1 "$workload-$topology"
      cp generated/results.json "$prefix.json"
      cp generated/astra_sim.log "$prefix.astra_sim.log"
      if [[ "$scheduler" == cadentflow ]]; then
        cp generated/cadentflow-priorities.json "$prefix.priorities.json"
      fi
    done
  done
done
if [[ "${RERUN_NCCL:-0}" == 1 ]]; then
  python3 scripts/summarize_cadentflow.py --paired
else
  python3 scripts/summarize_cadentflow.py
fi
