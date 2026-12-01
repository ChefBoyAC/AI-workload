#!/usr/bin/env bash
# Paper TACCL: Gurobi MILP solve for Ring / Rail / Torus (Allgather→Allreduce + Alltoall).
set -euo pipefail
PYBIN="${TACCL_ENV_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/taccl-solve/bin}"
export PATH="$PYBIN:$PATH"
export GRB_LICENSE_FILE="${GRB_LICENSE_FILE:-$HOME/gurobi.lic}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_ROOT="${TACCL_SOLVE_OUT:-/tmp/taccl_solve_out}"
TOPOS=(ring rail torus)

clean_json() {
  python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
def clean(d):
  if isinstance(d, dict):
    return {k: clean(v) for k, v in d.items() if not str(k).startswith("_")}
  if isinstance(d, list):
    return [clean(x) for x in d]
  return d
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.write_text(json.dumps(clean(json.loads(src.read_text())), indent=2) + "\n")
PY
}

extract_ts() {
  # timestamp embedded before _taccl.sccl.json in Allgather filename
  local f="$1"
  if [[ "$f" =~ improve-([0-9]+)_taccl ]]; then
    echo "${BASH_REMATCH[1]}"
  elif [[ "$f" =~ -([0-9]+)_taccl ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo ""
  fi
}

for topo in "${TOPOS[@]}"; do
  odir="$OUT_ROOT/$topo"
  mkdir -p "$odir"
  clean_json "$ROOT/topo/${topo}.json" "$odir/topo.json"
  sketch="$ROOT/sketches/${topo}.taccl_solve.json"
  if [[ ! -f "$sketch" ]]; then
    sketch="$ROOT/sketches/${topo}.json"
  fi
  clean_json "$sketch" "$odir/sketch.json"

  echo "========== $topo Allgather =========="
  cd "$odir"
  taccl solve HubAndSpoke Allgather \
    --topology-file "$odir/topo.json" \
    --sketch-file "$odir/sketch.json" \
    -d "$odir" -f 2>&1 | tee "$odir/solve_allgather.log"
  AG=$(ls -t "$odir"/Allgather*_taccl.sccl.json | head -1)
  TS=$(extract_ts "$(basename "$AG")")
  echo "AG=$AG TS=$TS"

  echo "========== $topo combine Allreduce (ts=$TS) =========="
  taccl combine HubAndSpoke Allgather \
    --topology-file "$odir/topo.json" \
    --sketch-file "$odir/sketch.json" \
    --ts "$TS" \
    -d "$odir" -f 2>&1 | tee "$odir/combine_allreduce.log"
  AR=$(ls -t "$odir"/Allreduce*_taccl.sccl.json | head -1)
  echo "AR=$AR"

  echo "========== $topo Alltoall =========="
  taccl solve HubAndSpoke Alltoall \
    --topology-file "$odir/topo.json" \
    --sketch-file "$odir/sketch.json" \
    -d "$odir" -f 2>&1 | tee "$odir/solve_alltoall.log"
  A2A=$(ls -t "$odir"/Alltoall*_taccl.sccl.json | head -1)
  echo "A2A=$A2A"

  echo "========== $topo ncclize =========="
  taccl ncclize "$AR" --instances 1 -d "$odir" -f 2>&1 | tee "$odir/ncclize_ar.log"
  taccl ncclize "$A2A" --instances 1 -d "$odir" -f 2>&1 | tee "$odir/ncclize_a2a.log"

  dest="$ROOT/schedules/${topo}/gurobi"
  mkdir -p "$dest"
  cp -f "$odir"/Allgather*_taccl.sccl.json \
        "$odir"/Allreduce*_taccl.sccl.json \
        "$odir"/Alltoall*_taccl.sccl.json \
        "$odir"/Allreduce*_IBContig.sccl.xml \
        "$odir"/Alltoall*_IBContig.sccl.xml \
        "$dest/" 2>/dev/null || true
  python3 - <<PY
import json
from pathlib import Path
d=Path("$dest")
manifest={
  "topology":"$topo",
  "synthesis":"taccl_solve_gurobi_milp",
  "files":sorted(p.name for p in d.iterdir() if p.name!="manifest.json"),
}
(d/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
print("wrote", d/"manifest.json")
PY
done

echo "ALL TOPOLOGIES SOLVED"
