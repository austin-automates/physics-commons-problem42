#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Round 8c optimizations on top of gen_n6_r8 (3,559 ops):
1. Global sand_canon flip optimizer: minimize total im_ml ops across all 17 sandwiches + v_klt!
2. Share inv_ang_chain between MHV P3 and dABC!
3. Check if any of the 20 (inf=0) gauges + 15 basis4 + 24 ldl_perm drops below 3,520 ops!
"""
import itertools, os, sys
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
import verify_p42 as vp
from gen_n6_v4 import ComplexHelper, build_v4_z2_transform, apply_Q_butterfly
from gen_n6_r2 import apply_LT
from gen_n6_r3a import SignDAG

class FastComplexHelper(ComplexHelper):
    def cinv(self, a):
        if a[1] == self.zero:
            return (self.g.div(self.one, a[0]), self.zero)
        return super().cinv(a)

SIGMA = (-1, -1, 1, 1, 1, 1)
ALL_PERMS = list(itertools.permutations((2, 3, 4)))

def optimize_sand_flips(inf_leg, zero_leg, one_leg, basis_idx):
    """Find optimal p1 vs p2 choice for every sandwich (i, l, {j,k}) to minimize total im_ml cost!"""
    I, Z0, Z1 = inf_leg, zero_leg, one_leg
    def is_unit(x, y):
        return (x == I or y == I) or ({x, y} == {Z0, Z1})
    def im_cost(i, m, l):
        a1 = is_unit(i, m); a2 = is_unit(m, l)
        if a1 and a2: return 0
        if a1 or a2: return 0 if m == Z1 else 2
        return 5 if m == Z1 else 7

    # Collect all sandwiches requested (canonicalized by i < l, unordered {p1, p2})
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})
    sands = set()
    def add_s(i, j, k, l):
        if i > l: i, l = l, i
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        sands.add((i, l, min(p1, p2), max(p1, p2)))

    for a, b, c_ in basis_perms:
        add_s(c_, 5, 0, 1); add_s(a, 0, 1, 5); add_s(0, c_, 5, b); add_s(0, 1, a, b)
    for minus2 in itertools.combinations(range(1, 6), 2):
        h = [1]*6; h[0] = -1
        for m_ in minus2: h[m_] = -1
        M_set = {i for i in range(6) if h[i] == -1}
        P_set = {i for i in range(6) if h[i] == 1}
        mA = sorted(M_set & {2,3,4}); pA = sorted(P_set & {5,0,1})
        if len(mA)==1 and len(pA)==1:
            ms = [x for x in (5,0,1) if x != pA[0]]; add_s(mA[0], ms[0], ms[1], pA[0])
        for c_ in used_c:
            ab = [x for x in (2,3,4) if x != c_]
            mB = sorted(M_set & {c_,5,0}); pB = sorted(P_set & {1,ab[0],ab[1]})
            if len(mB)==1 and len(pB)==1:
                ps = [x for x in (c_,5,0) if x != mB[0]]; add_s(mB[0], ps[0], ps[1], pB[0])
        for a in used_a:
            bc = [x for x in (2,3,4) if x != a]
            mC = sorted(M_set & {0,1,a}); pC = sorted(P_set & {bc[0],bc[1],5})
            if len(mC)==1 and len(pC)==1:
                ps = [x for x in (0,1,a) if x != mC[0]]; add_s(mC[0], ps[0], ps[1], pC[0])

    # Pre-existing im_mls from v_klt: (0, a, b) and (0, 1, b) for a, b in {2,3,4}, a != b
    base_ims = set()
    for a, b, c_ in ALL_PERMS:
        base_ims.add((0, a, b)); base_ims.add((0, 1, b))

    # Group sandwiches by (i, l)! Different (i, l) have DISJOINT im_ml sets!
    by_il = {}
    for i, l, p1, p2 in sands:
        by_il.setdefault((i, l), []).append((p1, p2))

    # For each (i, l), at most 3 sandwiches -> 2^3 = 8 combinations! Exact optimum!
    chosen = {}
    total_cost = 0
    for (i, l), plist in by_il.items():
        best_c = 10**9; best_bits = None
        for bits in itertools.product((0, 1), repeat=len(plist)):
            ims = set()
            for bit, (p1, p2) in zip(bits, plist):
                pair = p1 if bit == 0 else p2
                ims.add((i, pair[0], l)); ims.add((i, pair[1], l))
            cost = sum(0 if im in base_ims else im_cost(*im) for im in ims)
            if cost < best_c:
                best_c = cost; best_bits = bits
        total_cost += best_c
        for bit, (p1, p2) in zip(best_bits, plist):
            chosen[(i, l, p1, p2)] = p1 if bit == 0 else p2
    return chosen, total_cost

for gauge, bidx in [((0, 2, 1), (0, 1, 4, 5)), ((0, 5, 1), (0, 1, 2, 3)), ((0, 3, 1), (0, 1, 2, 3))]:
    ch_map, tc = optimize_sand_flips(*gauge, bidx)
    print(f"Gauge {gauge} bidx={bidx}: optimal extra im_ml cost = {tc} (across {len(ch_map)} sandwiches)")
