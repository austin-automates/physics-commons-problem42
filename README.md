# Physics Commons Problem 42 (`gluon-amplitude-slp`): six-gluon squared matrix element in 2,199 operations

**Contributor:** Austin Broyles
**Track:** `n = 6` only (`submission/n6.slp`; no `n5.slp` is submitted)
**Artifact:** `submission/n6.slp`, 48,836 bytes, SHA-256 `0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa`

## Result

`submission/n6.slp` is a straight-line program for the colour- and helicity-summed tree-level squared matrix element of `gg -> gggg` that uses **2,199 real arithmetic operations** (`add: 659`, `sub: 432`, `mul: 1,013`, `div: 95`, `neg: 0`).

- This is **28 operations below** the accepted community record in issue [#930](https://github.com/OpenRSI-Foundation/physics-commons/issues/930) (2,227 operations for `n = 6`).
- It is 2,124 operations below the task's built-in reference line of 4,323 operations.
- The program uses only the 20 real four-momentum components of legs 1, 2, 4, 5 and 6 (leg 3 is removed by momentum conservation). It has no dead operations.
- The checker's formal degree bound is 17,703,789,069,391, below the 2^64 limit, and the net degree is -4, matching the mass dimension of `S_6`.

## Source rules and parity with #930

The task sets a literature freeze date of 2026-11-03. Issue #930 states that its programs were derived strictly from pre-2026-11-03 primary physics sources. This submission is built to the same standard:

- Every algebraic identity used comes from standard pre-cutoff tree-level QCD literature (Parke-Taylor, Berends-Giele, the Del Duca-Dixon-Maltoni colour decomposition, BCFW recursion, BCJ relations) or from original algebra and compiler-style optimization.
- The subleading-colour MHV contraction (Stage 2c) is evaluated explicitly with the pre-cutoff three-matching Del Duca-Dixon-Maltoni structure. An earlier internal candidate (2,224 operations, Round 33) used a rank-1 determinant-square form of that contraction that the internal audit judged numerically equivalent to the construction in post-cutoff issue [#158](https://github.com/OpenRSI-Foundation/physics-commons/issues/158). That form was removed, and the strict variant submitted here does not contain it.
- The submitted program is therefore intended as a strict like-for-like comparison with #930. Whether the source-cutoff rules are met is for the Physics Commons reviewers to decide.

## Verification

| Check | Result |
|---|---|
| Official Physics Commons checker, `python3 -I check.py submission` | `valid: true`, `level: A`, `milestone: L3`, `cost_n6: 2199`, n6 track score `64.1144`, weighted score `51.2915` (n6 only). Full output in [`check_output.txt`](check_output.txt). |
| Internal independent audit, written without shared code with the generator (summarized in [`log.md`](log.md)) | 48/48 finite-field points across 61-, 64- and 160-bit primes, 48/48 Berends-Giele cross-checks agree, 0 mismatches; leg permutations, parity, boosts, rotations and scaling agree to <= 8.3e-13; 60/60 collinear `±z` beam assignments finite and positive; byte-exact replay. |
| Internal referee check with the local verifier `verify_p42.py --n 6 --seed 42` | `valid: true`, 21/21 points, 0 mismatches. |
| Deterministic reproduction from [`reproduce/`](reproduce/) | Byte-identical output, SHA-256 `0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa`. |

A shorter program improves on the best known count. It does not prove that 2,199 is the minimum.

## Method in brief

The generator builds the six-gluon sum from a real spin-2 (`Sym^4`) form of the NMHV sector in a Möbius spinor-ratio gauge, then applies exact algebraic reductions and a deterministic finite-field superoptimization pipeline. The main reductions are:

1. Real spin-2 `Sym^4` NMHV basis with an exact `4x4` `LDL^T` factorization of the colour contraction.
2. Reciprocal-pole Möbius map `t_L = 1/(w_I - w_L)`.
3. Row sum-zero quartic collapse to three moments `(P, Q, R)`.
4. `2x2` subgrid collapse of all four paired moment grids in `T_R`.
5. BCJ Step-1 ratio hoisting and the rescaling `g4 = 4*c234*s01`.
6. Explicit three-matching DDM evaluation of Stage 2c.
7. A zero-operation proper `SO(3)` rotation of the spatial axes, `(p1, p2, p3) -> (p2, p3, p1)`, so that the beam-axis denominators are `p0 + p1` instead of `p0 + p3`. This keeps the program finite for `±z` collider beams.

Details, the milestone history and the failed attempts are in [`log.md`](log.md).

## Reproduction

Requirements: Python 3 with NumPy, and a C compiler with OpenMP (GCC). Tested with Python 3.13.5, NumPy 2.5.5 and GCC 14.2.0 on x86-64 Linux.

From the repository root:

```bash
bash reproduce/build.sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=3 python3 reproduce/thermo/run_n6_r35_strict_pipeline.py /tmp/repro_n6.slp
sha256sum /tmp/repro_n6.slp
# expected: 0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa
cmp /tmp/repro_n6.slp submission/n6.slp && echo identical
```

The pipeline is `gen_n6_r35(strict=True) -> v3 -> v6b -> v7 -> mitm3_expanded -> v3/v6b/v7`. It takes about one minute. The files in `reproduce/` are the research scripts with one kind of change only: absolute paths were rewritten to paths relative to `reproduce/`. No arithmetic, search order or seed was changed. See [`reproduce/README.md`](reproduce/README.md).

To rerun the official checker, copy the checker's `check.py` and its `files/` folder from the problem package into one directory and run, from that directory:

```bash
python3 -I check.py /absolute/path/to/physics-commons-problem42/submission
```

The checker itself is part of the gated problem package and is not redistributed here.

## Discovery trace

[`trace/`](trace/) holds a pc-trace/1 record of the discovery milestones, reconstructed from the research logs and file timestamps. It is a work log, not an export of the original agent sessions, which were not saved in an exportable form. [`trace/README.md`](trace/README.md) explains what it contains and what is missing.

## Repository layout

```
submission/n6.slp     the submitted program
check_output.txt      stdout of the official checker on submission/
README.md             this file
log.md                technical write-up and research log
reproduce/            generator, optimizer sources and build script
trace/                pc-trace/1 milestone record
LICENSE               Apache-2.0
```

## License

- Code (`reproduce/`) and the submitted program (`submission/n6.slp`): Apache License 2.0 (see [`LICENSE`](LICENSE)).
- Text and documentation (`README.md`, `log.md`, `trace/`): Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.
