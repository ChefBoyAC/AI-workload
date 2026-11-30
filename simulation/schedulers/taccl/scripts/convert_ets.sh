#!/usr/bin/env bash
# Convert sketch-guided MSCCL/TACCL-EF XML schedules into Chakra ET collectives.
# Runs inside the matrix Docker image (chakra + protobuf 7.35.1).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TACCL_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
SIM_ROOT=$(cd "${TACCL_ROOT}/../.." && pwd)
COLLECTIVEAPI="${COLLECTIVEAPI_PATH:-/opt/collectiveapi}"
SIZES=(64 128 256)
TOPOS=(ring rail torus)
COLLS=(allreduce alltoall)

echo "=== TACCL XML → Chakra ET ==="
echo "TACCL_ROOT=${TACCL_ROOT}"
echo "COLLECTIVEAPI=${COLLECTIVEAPI}"

python -m pip install -q "protobuf==7.35.1" >/dev/null

if [[ ! -f "${COLLECTIVEAPI}/chakra_converter/et_converter.py" ]]; then
  echo "ERROR: et_converter.py not found at ${COLLECTIVEAPI}/chakra_converter/"
  echo "Mount or clone https://github.com/astra-sim/collectiveapi and set COLLECTIVEAPI_PATH."
  exit 1
fi

python "${TACCL_ROOT}/scripts/generate_schedules.py" --topology all

for topo in "${TOPOS[@]}"; do
  for coll in "${COLLS[@]}"; do
    for size in "${SIZES[@]}"; do
      xml="${TACCL_ROOT}/schedules/${topo}/${coll}_${size}mib.xml"
      out_dir="${TACCL_ROOT}/collectives/${topo}/${coll}_${size}mib"
      mkdir -p "${out_dir}"
      # Strip XML comments for the converter.
      clean_xml="${out_dir}/collective.xml"
      grep -v '^[[:space:]]*<!--' "${xml}" > "${clean_xml}"
      prefix="${out_dir}/collective"
      echo "Converting ${topo} ${coll} ${size}MiB → ${prefix}.*.et"
      python "${COLLECTIVEAPI}/chakra_converter/et_converter.py" \
        --input_filename "${clean_xml}" \
        --output_filename "${prefix}" \
        --log_filename "${out_dir}/convert.log"
      # Sanity: 16 rank ETs
      test -f "${prefix}.0.et"
      test -f "${prefix}.15.et"
      cat > "${out_dir}/README.md" << EOF
# Custom collective: ${coll} @ ${size} MiB on ${topo}

Sketch-guided schedule → MSCCL XML → Chakra ET for Astra-SIM CollectiveAPI.

System.json should reference the prefix (no \`.N.et\` suffix):

\`schedulers/taccl/collectives/${topo}/${coll}_${size}mib/collective\`
EOF
    done
  done
done

echo "Done. Custom collective ETs under ${TACCL_ROOT}/collectives/"
