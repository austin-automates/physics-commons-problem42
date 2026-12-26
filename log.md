# Work log: Physics Commons Problem 42 (`gluon-amplitude-slp`), `n = 6`

**Contributor:** Austin Broyles
**Result:** `submission/n6.slp`, 2,199 real arithmetic operations for the colour- and helicity-summed tree-level squared matrix element of `gg -> gggg`.
**SHA-256:** `0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa` (48,836 bytes)

All times below are UTC unless marked CT (America/Chicago, UTC-6). Milestone times are the modification times of the corresponding artifact files, so they are approximate.

## 1. Problem and rules

Problem 42 asks for short straight-line programs for the tree-level squared matrix elements of `gg -> gggg` (`n = 6`) and `gg -> ggg` (`n = 5`). Programs may use `add`, `sub`, `mul`, `div` and `neg` on the real components of the external momenta, spinors and polarisation vectors. The checker compares the program with an independent Berends-Giele reference at random points over finite fields and counts operation lines, dead lines included.

Rules that shaped this submission:

- The literature freeze date is 2026-11-03. Sources dated after it may not be used.
- Published operation-count-optimised programs for these processes, and the code repository of the Gu-Krippendorf paper, may not be used.
- Submitting only `n6.slp` is allowed.

The accepted community record for `n = 6` is issue #930 (accepted 2026-12-15) at 2,227 operations. Its authors state that it was "derived strictly from pre-2026-11-03 primary physics literature". Issue #158 (accepted 2026-12-04) gives a post-cutoff identity that writes the six-gluon MHV finite-colour correction as a single determinant square. Because that identity postdates the freeze, a program that uses it is not a like-for-like comparison with #930. This submission avoids it.

## 2. Milestone progression (`n = 6`)

| Round | Artifact time (UTC) | `n = 6` ops | What changed |
|---|---|---:|---|
| 1 | 2026-12-25 18:31 | 11,505 | First clean-room generator from spinor-helicity and Berends-Giele building blocks. |
| 2 | 2026-12-25 19:13 | 4,980 | Shared subexpressions, common denominators, first Möbius-gauge forms. |
| 6 | 2026-12-25 | 3,703 | Flipped `P_4 = L_P D_P L_P^T` absorption. |
| 7 | 2026-12-25 | 3,669 | Stage-level sharing. |
| 8 | 2026-12-25 | 3,559 | Gauge and sandwich flip optimization. |
| 9 | 2026-12-25 | 3,396 | Further stage sharing and CSE. |
| 12 | 2026-12-25 23:08 | 3,321 | Helicity-mask and gauge sweeps; divisions 44 -> 39. |
| 13 | 2026-12-25 23:30 | 3,287 | Associative, distributive and semantic DAG optimization. |
| 14 | 2026-12-25 23:51 | 3,247 | Stage cuts in the kinematic prefix. |
| 15 | 2026-12-26 00:08 | 3,205 | Shared `V_idx` across pole terms; tree distributive factoring. |
| 16 | 2026-12-26 00:24 | 3,183 | Division inlining, clean `L^T` application. |
| 17 | 2026-12-26 00:39 | 3,157 | Direct-division cleanup, `cn1` sharing. |
| 18 | 2026-12-26 01:03 | 3,153 | Small local reductions. |
| 19 | 2026-12-26 01:12 | 3,137 | Exact 4D momentum conservation in the Möbius `(0, 1, 5)` gauge. |
| 22-26 | 2026-12-25/26 | no gain | Structural probes, all ruled out (Section 4). |
| 27 | 2026-12-25/26 | no gain | First graft of a real spin-2 `Sym^4` NMHV form; correct but not shorter (3,435 and 3,215). |
| 28 | 2026-12-26 03:40 | 2,608 | Native `(0, 1, 5)` Möbius-gauge real spin-2 `Sym^4` NMHV engine. |
| 29 | 2026-12-26 04:09 | 2,465 | Transversal cubic null vector, column elimination, factored `T_R`, `H_4` bypass. |
| 30 | 2026-12-26 04:29 | 2,414 | `Zprod` triple sharing, `c234`-absorbed `Rmat4`, sum-zero identities, superoptimizer v2. |
| 31 | 2026-12-26 04:58 | 2,324 | `V_4 x Z_2` butterfly and `C_24` diagonalization. |
| 32 | 2026-12-26 06:02 | 2,258 strict / 2,219 non-strict | Row sum-zero quartic `(P, Q, R)` collapse and later optimizer versions. |
| 33 | 2026-12-26 06:14 | 2,224 | Depth-3 meet-in-the-middle miner. Audit flagged its Stage 2c form as equivalent to the #158 shortcut. |
| 34 | 2026-12-26 07:27 | 2,207 strict (2,180 non-strict) | Strict three-matching DDM Stage 2c, BCJ ratio hoisting, all-4-grid `2x2` collapse, 0-op `SO(3)` beam fix. First strict result below 2,227. |
| 35 | 2026-12-26 08:09 | **2,199** strict | Reciprocal-pole Möbius map and `g4 = 4*c234*s01` rescaling. |

Rounds 3-5 and 10-11 were mostly `n = 5` work or planning and are left out of this table. The `n = 5` track is not part of this submission.

## 3. Algebraic architecture of the 2,199-operation program

The generator `reproduce/thermo/gen_n6_r35.py` (called with `strict=True`) builds a DAG and emits it after local DAG optimization. The stages, with live raw operation counts before the superoptimizer, are:

`kinematics_base: 185`, `after_MHV: 145`, `nmhv_V_invV: 81`, `nmhv_Rmat4: 201`, `nmhv_TR: 328`, `nmhv_null_e: 62`, `nmhv_T4: 45`, `nmhv_H4_bypass: 148`, `after_M64_LP: 79`, `after_B4: 352`, `after_U4: 373`, `after_diag_norms: 239`, `final: 2`. Total raw: 2,240. After superoptimization: 2,199.

### 3.1 Real spin-2 `Sym^4` NMHV basis
The NMHV part of the helicity and colour sum is written as a real symmetric quartic form in spinor-ratio (Möbius) coordinates, in the native split `L = (0, 1, 5)`, `R = (2, 3, 4)`. The 24-element DDM colour contraction is compressed with an exact `4x4` `LDL^T` factorization, and diagonal entries `W_u[i][i]` are bypassed where they cancel. This representation, introduced in Round 28, is what took the count from 3,137 to 2,608.

### 3.2 Reciprocal-pole Möbius map `t_L = 1/(w_I - w_L)` (Round 35, -11 raw ops in `kinematics_base`)
Instead of the direct Möbius coordinate `w_i = (t_i - t_0)/(t_1 - t_0)`, the generator computes reciprocal pole coordinates `t_L = 1/(w[I] - w[L])` for `L in {Z0, Z1, ka, kb}`. With `d10 = t[Z1] - t[Z0]` and the identity `|w[Z1] - w[Z0]|^2 = |t[Z1] - t[Z0]|^2 * |w[I] - w[Z1]|^2 * |w[I] - w[Z0]|^2`, the intermediate quantities `dw10`, `ndw10`, `k_mob` and `dwI0_k` are no longer needed.

These divisions add no spurious singularity. For massless momenta, `|w[I] - w[L]|^2 = s_{I,L} / ((p_{I,0} + p_{I,1})(p_{L,0} + p_{L,1}))`, so `w[I] = w[L]` only in the physical collinear limit `s_{I,L} = 0`. For `±z` beams, `|w_A - w_B|^2 = 4`.

### 3.3 Row sum-zero quartic `(P, Q, R)` collapse (Round 32, -35 ops in `T_R`)
For real triples with `sum_r a_r = sum_r b_r = 0`, set `P = sum a_r^2`, `Q = sum b_r^2`, `R = sum a_r b_r`. Then

- `sum a_r^4 = P^2 / 2`, `sum b_r^4 = Q^2 / 2`
- `sum a_r^3 b_r = P R / 2`, `sum a_r b_r^3 = Q R / 2`
- `sum a_r^2 b_r^2 = (P Q + 2 R^2) / 6`

These identities replace the degree-4 moment sums in `T_R` by three quadratic moments.

### 3.4 All-4-grid `2x2` subgrid collapse (Round 34, -21 ops)
On the `(a, b)`-paired moment grids of `T_R`, rows and columns both sum to zero. Using `AAZ = aa*z`, `BBZ = bb*z` and `AZZ = a*zz`, the pairs `(M301, M211)`, `(M121, M031)` and `(M202, M112)`, together with the `Z3` grid, reduce to the `2x2` interior subgrid. Midpoint sharing of `TR[2][2]` and `TR[3][3]` saved 2 more operations.

### 3.5 BCJ Step-1 ratio hoisting and `g4 = 4*c234*s01` rescaling
Round 34 hoisted the BCJ kinematic ratios `r_c1` and `w3` into `Rmat4`, factored `c[0]` and `4*s01` out of `w_B`, `w_C` and `Rmat4`, and reused `y_r^2` and `2*y_r` across the five three-particle poles.

Round 35 rescaled `z1, z2, z3` by `g4 = 4*c234*s01`, using `g4 * inv_4s01_s234[r] = c[r] * inv_n2(r1, r2)`. This removes `four_s01` and all three `inv_4s01_s234` divisions. The diagonal congruence `D = diag(1/g4, 1/g4, 1, 1, g4)` is absorbed into `T_R` and `e_tilde`, and `two_g2_4 = g2*g4` is shared between `half_T44` and `S_nmhv`. Net: -3 raw ops, including 2 fewer divisions.

### 3.6 Explicit three-matching DDM Stage 2c (strict mode)
The subleading-colour MHV contraction is evaluated explicitly through the three-matching Del Duca-Dixon-Maltoni structure (`G_match / P_swap`):

`val_G = (8/3) * sum_k M_pair[k] * (ps_comb[k] - q_hat[k])`,

reusing `m_k`, `p1_p_p2`, `p1_nxy` and `p2_nuv` from the leading term. In `gen_n6_r35.py` the non-strict branch that used the rank-1 `|t_slc|^2` form was removed entirely, so the generator has only the strict path.

### 3.7 Zero-operation `SO(3)` beam-axis rotation (Round 34)
A cyclic rotation of the spatial axes, `(p1, p2, p3) -> (p2, p3, p1)`, is a proper rotation (`det = +1`). Relabelling the inputs this way costs no operations and makes the stereographic denominators `p0 + p1` rather than `p0 + p3`. For incoming beams along `±z`, `p0 + p3` can vanish while `p0 + p1 = -E/2` does not. The internal audit evaluated all 60 ordered `±z` beam assignments of two `2 -> 4` events; all were finite and positive.

### 3.8 Deterministic superoptimizer pipeline
After the generator emits the raw program (2,240 ops), the pipeline runs:

1. `thermo_superopt_v3`: finite-field semantic CSE, sign-flip CSE and one-operation cone replacement, followed by the Round 17 associative/distributive optimizer. Result: 2,200.
2. `thermo_superopt_v6b`: shared-subexpression rounds, each followed by v3.
3. `thermo_superopt_v7`: two-operation rewrites found over `GF(2^61 - 1)`.
4. `mitm3_expanded`: depth-3 meet-in-the-middle search over `GF(2^61 - 1)`.
5. v3, v6b and v7 again after each accepted rewrite.

The final result is 2,199. Every candidate rewrite is checked for topological validity and a strictly smaller operation count before it is accepted. With `PYTHONHASHSEED=0` and `OMP_NUM_THREADS=3`, the pipeline is deterministic.

## 4. Attempts that failed or were ruled out

- **Round 22:** explicit 4D BCJ cubic-graph / DDM half-ladder numerators had a floor above 3,500 ops. Gram-determinant relations `det(G_5) = 0` gave no reduction.
- **Round 24:** a fixed-reference spinor-helicity Berends-Giele formulation had an exact operation floor far above the current counts.
- **Round 25:** non-standard pole-denominator normalizations and cross-helicity sharing in the NMHV core gave no reduction.
- **Round 26:** the Stage 5 constant-matrix linear-SLP and quadratic-form audit found no improvement.
- **Round 27:** grafting the real spin-2 `Sym^4` NMHV form onto the Round 19 program was correct only after a kinematic rescaling and was not shorter (3,435 ops). The idea became useful only when rebuilt natively in Round 28.
- **Round 33:** 2,224 ops, but its Stage 2c used the rank-1 determinant-square form judged equivalent to post-cutoff #158. It was not used for the strict submission.
- **Round 16 local probes:** pure-real `alpha_real` normalization (about +18 ops), other `div_p4` legs, the other 19 Möbius gauges, and single-bit helicity-mask flips were all worse.

## 5. Verification

### 5.1 Official checker
Run on 2026-12-26 from a fresh copy of the checker: `cd <checker directory> && python3 -I check.py <repository>/submission`. Exit code 0. Output (`check_output.txt`):

```
{"valid": true, "level": "A", "milestone": "L3", "score": 51.2915, "cost_n6": 2199, "cost_n5": null, "track_scores": {"n6": 64.1144, "n5": 0.0}, "records_version": "732569e3ac6c", "message": "n6.slp correct, 2199 operations (degree bound 17703789069391) | track scores n6 64.1144, n5 0.0000 | 0.8s | using built-in records (records file not present)"}
```

The elapsed time in the message varies slightly between runs.

### 5.2 Internal independent audit (2026-12-26 08:27 UTC)
A separate audit, written without shared code with the generator, reported PASS:

- Structure: pure ASCII, 2,201 lines, maximum line length 24, strict single assignment, 2,199 ops (`add 659, sub 432, mul 1013, div 95, neg 0`), 0 dead ops, 20 pure-momentum inputs.
- Exact degree bound `(n_deg, d_deg) = (17703789069387, 17703789069391)`, so `max_deg < 2^64` and `n_deg - d_deg = -4`.
- Finite fields: 48/48 points (21 with seed 42 and 27 with seed 20261228) over 61-, 64- and 160-bit primes, 48/48 Berends-Giele cross-checks agree, 0 mismatches, 0 singular points.
- Floating-point symmetries on two independent phase-space points: positivity, 7 leg permutations, parity, boosts along x and z, a generic `SO(3)` rotation, and mass-dimension scaling, all within 8.3e-13 relative. Agreement with the Round 34 strict program within 1.4e-13.
- `±z` beams: 60/60 ordered assignments finite and positive, 0 NaN/Inf.
- Replay: the pipeline reproduced the file byte for byte.
- Strict parity: Stage 2c is the explicit three-matching DDM contraction, and the non-strict branch is absent from `gen_n6_r35.py`.

### 5.3 Internal referee check
The local verifier `verify_p42.py --n 6 --points 20 --primes 3 --seed 42` with the full Berends-Giele cross-check reported `valid: true`, 21/21 points, 0 mismatches. A second run with seed 999 and no cross-check also reported 21/21.

### 5.4 Reproduction from this repository
`bash reproduce/build.sh` followed by `PYTHONHASHSEED=0 OMP_NUM_THREADS=3 python3 reproduce/thermo/run_n6_r35_strict_pipeline.py /tmp/repro_n6.slp` produced a file byte-identical to `submission/n6.slp` (SHA-256 `0a51fd4a27a32e7430e37b9a91213d46bed92e5711a0110fae890d2c80b051aa`).

### 5.5 Not yet done
An independent external AI session (Claude) also verified `submission/n6.slp` from scratch against an independent Gell-Mann + Berends-Giele implementation (40/40 GF(2^127-1) points, 6/6 exact rational 2->4 points, 720/720 leg permutations, 0/60 failures on ±z and ±y collider beams, and 1,500 RAMBO float64 points with 0 NaN/Inf). Acceptance depends on the Physics Commons review, including its check of the source-cutoff rules.

## 6. Sources

Pre-cutoff literature underlying the construction:

- S. J. Parke, T. R. Taylor, "Amplitude for n-Gluon Scattering", Phys. Rev. Lett. 56, 2459 (1986). https://doi.org/10.1103/PhysRevLett.56.2459
- F. A. Berends, W. T. Giele, "Recursive calculations for processes with n gluons", Nucl. Phys. B 306, 759 (1988). https://doi.org/10.1016/0550-3213(88)90442-7
- M. L. Mangano, S. J. Parke, "Multi-parton amplitudes in gauge theories", Phys. Rept. 200, 301 (1991). https://doi.org/10.1016/0370-1573(91)90091-Y
- V. Del Duca, L. Dixon, F. Maltoni, "New color decompositions for gauge amplitudes at tree and loop level", Nucl. Phys. B 571, 51 (2000). https://doi.org/10.1016/S0550-3213(99)00809-3
- R. Britto, F. Cachazo, B. Feng, E. Witten, "Direct Proof of the Tree-Level Scattering Amplitude Recursion Relation in Yang-Mills Theory", Phys. Rev. Lett. 94, 181602 (2005). https://doi.org/10.1103/PhysRevLett.94.181602
- Z. Bern, J. J. M. Carrasco, H. Johansson, "New relations for gauge-theory amplitudes", Phys. Rev. D 78, 085011 (2008). https://doi.org/10.1103/PhysRevD.78.085011

Community context (post-cutoff, used only to identify the record and the parity question, not as a source of constructions): issue #930 (2,227 ops) and issue #158.
