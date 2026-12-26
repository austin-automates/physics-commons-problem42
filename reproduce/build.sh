#!/usr/bin/env bash
# Build the finite-field superoptimizer / MITM binaries used by the reproduction pipeline.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC="${CC:-gcc}"
for v in v3 v6b v7; do
  "$CC" -O2 -fopenmp -o "$HERE/thermo/thermo_superopt_$v" "$HERE/thermo/thermo_superopt_$v.c" -lm
done
"$CC" -O2 -fopenmp -o "$HERE/miner/thermo_mitm/mitm3_expanded" "$HERE/miner/thermo_mitm/mitm3_expanded.c" -lm
echo "built: thermo_superopt_v3 thermo_superopt_v6b thermo_superopt_v7 mitm3_expanded"
