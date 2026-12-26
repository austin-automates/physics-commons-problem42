# Reproduction scripts

These files regenerate `submission/n6.slp` from scratch.

## Requirements

- Python 3 with NumPy (tested: Python 3.13.5, NumPy 2.5.5)
- A C compiler with OpenMP support (tested: GCC 14.2.0)

## Command

From the repository root:

```bash
bash reproduce/build.sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=3 python3 reproduce/thermo/run_n6_r35_strict_pipeline.py /tmp/repro_n6.slp
sha256sum /tmp/repro_n6.slp
```

Expected SHA-256: `0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa`.

## What runs

`thermo/run_n6_r35_strict_pipeline.py` calls the Round 34 pipeline driver with the Round 35 generator in strict mode:

1. `thermo/gen_n6_r35.py`, `build_n6_r35(strict=True)`: builds the DAG and emits the raw program (2,240 ops). It loads earlier generator modules, including `gen_n6_r14_v2.py`, which `gen_n6_r15.py` reads and patches in memory.
2. `thermo/thermo_superopt_v3` (built from `thermo_superopt_v3.c`)
3. `thermo/thermo_superopt_v6b` (built from `thermo_superopt_v6b.c`)
4. `thermo/thermo_superopt_v7` (built from `thermo_superopt_v7.c`)
5. `miner/thermo_mitm/mitm3_expanded` (built from `mitm3_expanded.c`), with point generation from `miner/run_miner.py`
6. v3, v6b and v7 again until no rewrite is accepted

`verify_p42.py` is the local finite-field verifier used by the research scripts for parsing and evaluation. It is not the official Physics Commons checker.

## Changes from the research copies

The only changes are path changes. Absolute paths under the original research directory were replaced by paths computed from the location of `reproduce/`, and two comments that named the original research directory were reworded. No arithmetic operation, search order, constant or seed was changed. The compiled binaries are not committed; `build.sh` builds them from the included C sources.
