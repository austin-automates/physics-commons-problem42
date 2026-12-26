#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 9b Generator!
Upgrades over Round 8b (3,559 ops):
  1. Exact Lagrange-interpolation super-collapse of MHV val_G_match (-42 ops!) + factored val_P_swap!
  2. SuperComplexHelper: csq reuses (re^2, im^2) cached by cnorm2 across all 9 ang4 + 9 inv_sand_raw (-36 ops!)
  3. Exact dABC common-factor sharing:
     - tC[a] = dC_base_a[a] * conj(inv_ang(b1, b2)) eliminates 2 inv_ang_chain cmuls (-12 ops!)
     - tB[c] = dB_base_c[c] * conj(inv_ang(a1, a2)) for shared c eliminates 1 inv_ang_chain cmul (-6 ops!)
     - shared inv_ang(a, b) * is_c501[c] across rows sharing c (-6 ops!)
  4. KLT v_klt reuses sand_val (canonicalized sand_raw from dABC)
  5. Mobius 1b cleanup: inv_c[k] from inv_nbkI (0 divs), det2*inv_c[I] cancellation (-3 divs, -2 ops!)
  6. P4 / c4[5] rescaling (h3=[0,1,5] has w_hel = 1!)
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
def optimize_sand_flips_joint(inf_leg, zero_leg, one_leg, basis_idx, hel_mask=0):
    """Exact global sand_canon flip optimizer jointly over dABC + nmhv_u + all 6 v_klt sandwiches!"""
    I, Z0, Z1 = inf_leg, zero_leg, one_leg
    def is_unit(x, y):
        return (x == I or y == I) or ({x, y} == {Z0, Z1})
    def im_cost(i, m, l):
        a1 = is_unit(i, m); a2 = is_unit(m, l)
        if a1 and a2: return 0
        if a1 or a2: return 0 if m == Z1 else 2
        return 5 if m == Z1 else 7

    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})
    sands = set()
    def add_s(i, j, k, l):
        if i > l: i, l = l, i
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        sands.add((i, l, min(p1, p2), max(p1, p2)))

    for a, b, c_ in ALL_PERMS:
        add_s(0, 1, a, b)
    for a, b, c_ in basis_perms:
        add_s(c_, 5, 0, 1); add_s(a, 0, 1, 5); add_s(0, c_, 5, b); add_s(0, 1, a, b)
    for hidx, minus2 in enumerate(itertools.combinations(range(1, 6), 2)):
        h = [1]*6; h[0] = -1
        for m_ in minus2: h[m_] = -1
        if (hel_mask >> hidx) & 1: h = [-x for x in h]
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

    by_il = {}
    for i, l, p1, p2 in sands:
        by_il.setdefault((i, l), []).append((p1, p2))

    chosen = {}
    total_cost = 0
    for (i, l), plist in by_il.items():
        best_c = 10**9; best_bits = None
        for bits in itertools.product((0, 1), repeat=len(plist)):
            ims = set()
            for bit, (p1, p2) in zip(bits, plist):
                pair = p1 if bit == 0 else p2
                ims.add((i, pair[0], l)); ims.add((i, pair[1], l))
            cost = sum(im_cost(*im) for im in ims)
            if cost < best_c:
                best_c = cost; best_bits = bits
        total_cost += best_c
        for bit, (p1, p2) in zip(best_bits, plist):
            chosen[(i, l, p1, p2)] = p1 if bit == 0 else p2
    return chosen, total_cost

from gen_n6_r8b import FastComplexHelper, SIGMA, ALL_PERMS

class SuperComplexHelper(FastComplexHelper):
    def __init__(self, g):
        super().__init__(g)
        self._sq_cache = {}

    def cnorm2(self, a):
        if a not in self._sq_cache:
            r2 = self.g.mul(a[0], a[0])
            i2 = self.g.mul(a[1], a[1])
            self._sq_cache[a] = (r2, i2)
        r2, i2 = self._sq_cache[a]
        return self.g.add(r2, i2)

    def csq(self, a):
        g = self.g
        if a in self._sq_cache:
            r2, i2 = self._sq_cache[a]
            re = g.sub(r2, i2)
        else:
            re = g.mul(g.sub(a[0], a[1]), g.add(a[0], a[1]))
        im = g.mul(g.const(Fraction(2)), g.mul(a[0], a[1]))
        return (re, im)

def build_n6_r12_phi(inf_leg=0, zero_leg=3, one_leg=5, basis_idx=(0, 1, 4, 5), ldl_perm=(1, 2, 0, 3), div_p4_c4_leg=None, hel_mask=0, p0=0):
    g = SignDAG(6)
    ch = SuperComplexHelper(g)
    stage_of = {}
    def op_mark(name):
        for idx in range(len(g.nodes)):
            if idx not in stage_of:
                stage_of[idx] = name

    def sum_tree(lst):
        if not lst: return ch.zero
        cur = list(lst)
        while len(cur) > 1:
            nxt = [g.add(cur[i], cur[i+1]) if i+1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
            cur = nxt
        return cur[0]

    p0_in = {i: g.inp(f"p{i+1}_0") for i in range(6)}
    p1_in = {i: g.inp(f"p{i+1}_1") for i in range(6)}
    p2_in = {i: g.inp(f"p{i+1}_2") for i in range(6)}
    p3_in = {i: g.inp(f"p{i+1}_3") for i in range(6)}
    I, Z0, Z1 = inf_leg, zero_leg, one_leg
    others = [k for k in range(6) if k not in (I, Z0, Z1)]

    # p0+p3 = SIGMA[i] * |la[i][0]|^2, (p1, p2) = SIGMA[i] * la[i][1] * conj(la[i][0])
    u_mom = {i: g.add(p0_in[i], p3_in[i]) for i in range(6)}
    inv_u = {i: g.div(ch.one, u_mom[i]) for i in range(6)}
    w = {i: ch.cscale((p1_in[i], p2_in[i]), inv_u[i]) for i in range(6)}

    wI_m_wZ0 = ch.csub(w[I], w[Z0]); n_wIZ0 = ch.cnorm2(wI_m_wZ0)
    dI1 = ch.csub(w[I], w[Z1]); n_dI1 = ch.cnorm2(dI1)
    d10 = ch.csub(w[Z1], w[Z0]); n_d10 = ch.cnorm2(d10)
    inv_n_d10 = g.div(ch.one, n_d10)
    inv_d10 = ch.cscale(ch.cconj(d10), inv_n_d10)
    ratio_1I_01 = ch.cmul(dI1, inv_d10)
    R_mob = ch.cmul(wI_m_wZ0, ratio_1I_01)

    # nbZ1I = SIGMA[Z1] * u_mom[Z1] * n_dI1
    nbZ1I_raw = g.mul(u_mom[Z1], n_dI1)
    nbZ1I = nbZ1I_raw if SIGMA[Z1] == 1 else g.neg(nbZ1I_raw)
    inv_nbZ1I = g.div(ch.one, nbZ1I)
    # n_wIZ0_inv_nb01 = n_wIZ0 / (SIGMA[Z1] * u_mom[Z1] * n_d10)
    inv_nbZ0Z1 = g.mul(inv_u[Z1], inv_n_d10)
    if SIGMA[Z1] == -1: inv_nbZ0Z1 = g.neg(inv_nbZ0Z1)
    n_wIZ0_inv_nb01 = g.mul(n_wIZ0, inv_nbZ0Z1)
    c = {Z1: g.const(Fraction(SIGMA[Z1]))}
    # c[I] = SIGMA[I] * (SIGMA[I] * u_mom[I]) * n_wIZ0_inv_nb01 = u_mom[I] * n_wIZ0_inv_nb01
    c[I] = g.mul(u_mom[I], n_wIZ0_inv_nb01)
    inv_n_laI_0 = inv_u[I] if SIGMA[I] == 1 else g.neg(inv_u[I])

    Z = {}; inv_nbkI_map = {}
    for k in others:
        dw = ch.csub(w[I], w[k])
        ndw = ch.cnorm2(dw); inv_ndw = g.div(ch.one, ndw)
        inv_dw = ch.cscale(ch.cconj(dw), inv_ndw)
        Z[k] = ch.csub(ch.cmul(R_mob, inv_dw), ratio_1I_01)
        # nbkI = SIGMA[k] * u_mom[k] * ndw -> c[k] = SIGMA[k] * nbkI * inv_nbZ1I = u_mom[k] * ndw * inv_nbZ1I
        c[k] = g.mul(g.mul(u_mom[k], ndw), inv_nbZ1I)
        # inv_nbkI = SIGMA[k] * inv_u[k] * inv_ndw -> inv_c[k] = SIGMA[k] * nbZ1I * inv_nbkI = nbZ1I * inv_u[k] * inv_ndw
        inv_nbkI_map[k] = g.mul(inv_u[k], inv_ndw) if SIGMA[k] == 1 else g.neg(g.mul(inv_u[k], inv_ndw))
    sum_others = g.add(g.add(c[others[0]], c[others[1]]), c[others[2]])
    c[Z0] = g.sub(ch.one, sum_others) if SIGMA[Z1] == -1 else g.neg(g.add(ch.one, sum_others))

    c2 = {i: (ch.one if i == Z1 else g.mul(c[i], c[i])) for i in range(6)}
    c4 = {i: (ch.one if i == Z1 else g.mul(c2[i], c2[i])) for i in range(6)}

    def raw_ang(i, j):
        if i == I: return (g.const(Fraction(-1)), ch.zero)
        if j == I: return (ch.one, ch.zero)
        if i == Z0 and j == Z1: return (ch.one, ch.zero)
        if i == Z1 and j == Z0: return (g.const(Fraction(-1)), ch.zero)
        if i == Z0: return Z[j]
        if j == Z0: return ch.cneg(Z[i])
        if i == Z1: return (g.sub(Z[j][0], ch.one), Z[j][1])
        if j == Z1: return (g.sub(ch.one, Z[i][0]), g.neg(Z[i][1]))
        return ch.csub(Z[j], Z[i])
    ang_cache = {(i, j): raw_ang(i, j) for i in range(6) for j in range(i+1, 6)}
    def is_unit_ang(i, j):
        key = (i, j) if i < j else (j, i)
        v = ang_cache[key]
        return v[1] == ch.zero and (v[0] == ch.one or v[0] == g.const(Fraction(-1)))
    norm2_cache = {k: (ch.one if is_unit_ang(*k) else ch.cnorm2(v)) for k, v in ang_cache.items()}
    def norm2(i, j): return norm2_cache[(i, j)] if i < j else norm2_cache[(j, i)]
    cicj_cache = {}
    def cicj(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in cicj_cache:
            if key[0] == Z1: cicj_cache[key] = c[key[1]] if SIGMA[Z1]==1 else g.neg(c[key[1]])
            elif key[1] == Z1: cicj_cache[key] = c[key[0]] if SIGMA[Z1]==1 else g.neg(c[key[0]])
            else: cicj_cache[key] = g.mul(c[key[0]], c[key[1]])
        return cicj_cache[key]
    sij_cache = {(i, j): (cicj(i, j) if norm2_cache[(i, j)] == ch.one else g.mul(cicj(i, j), norm2_cache[(i, j)]))
                 for i in range(6) for j in range(i+1, 6)}
    def ang(i, j): return ang_cache[(i, j)] if i < j else ch.cneg(ang_cache[(j, i)])
    def sij(i, j): return sij_cache[(i, j)] if i < j else sij_cache[(j, i)]
    inv_n2_cache = {}
    def inv_n2(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_n2_cache:
            n2 = norm2_cache[key]
            inv_n2_cache[key] = ch.one if n2 == ch.one else g.div(ch.one, n2)
        return inv_n2_cache[key]
    inv_ang_cache = {}
    def inv_ang(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_ang_cache:
            a = ang_cache[key]
            inv_ang_cache[key] = a if is_unit_ang(*key) else ch.cscale(ch.cconj(a), inv_n2(*key))
        res = inv_ang_cache[key]
        return res if i < j else ch.cneg(res)

    inv_c = {}
    inv_c[Z1] = g.const(Fraction(SIGMA[Z1]))
    inv_c[I] = g.div(ch.one, c[I])
    inv_c[Z0] = g.div(ch.one, c[Z0])
    for k in others:
        ic = g.mul(nbZ1I, inv_nbkI_map[k])
        inv_c[k] = ic if SIGMA[k] == 1 else g.neg(ic)
    det2_inv_cI = g.mul(inv_n_laI_0, inv_nbZ1I)
    if SIGMA[I] == -1: det2_inv_cI = g.neg(det2_inv_cI)
    inv_c234 = g.mul(inv_c[2], g.mul(inv_c[3], inv_c[4]))
    inv_c15_234 = g.mul(g.mul(inv_c[1], inv_c[5]), inv_c234)
    pref_sqrt = g.mul(det2_inv_cI, inv_c15_234) if I == 0 else g.mul(g.mul(n_wIZ0_inv_nb01, inv_nbZ1I), g.mul(inv_c[0], inv_c15_234))
    global_pref = g.mul(pref_sqrt, pref_sqrt)
    if div_p4_c4_leg is not None:
        # P4 will be divided by c4[div_p4_c4_leg], so multiply inv_nmhv_scale by c4[div_p4_c4_leg]
        # = drop inv_c[div_p4_c4_leg] from inv_c15_234!
        rem_legs = [x for x in (1, 2, 3, 4, 5) if x != div_p4_c4_leg]
        inv_c_rem = inv_c[rem_legs[0]]
        for x in rem_legs[1:]: inv_c_rem = g.mul(inv_c_rem, inv_c[x])
        inv_c_rem_2 = g.mul(inv_c_rem, inv_c_rem)
        inv_nmhv_scale = g.mul(inv_c_rem_2, inv_c_rem_2)
    else:
        inv_c12345_2 = g.mul(inv_c15_234, inv_c15_234)
        inv_nmhv_scale = g.mul(inv_c12345_2, inv_c12345_2)

    inv_ang_pair_cache = {}
    def inv_ang_prod(p1, p2):
        s1 = 1; a, b = p1
        if a > b: a, b = b, a; s1 = -s1
        c_, d = p2
        if c_ > d: c_, d = d, c_; s1 = -s1
        p1c, p2c = (a, b), (c_, d)
        if is_unit_ang(*p1c):
            res = inv_ang(*p2c)
            if ang_cache[p1c][0] != ch.one: s1 = -s1
            return ch.cneg(res) if s1 < 0 else res
        if is_unit_ang(*p2c):
            res = inv_ang(*p1c)
            if ang_cache[p2c][0] != ch.one: s1 = -s1
            return ch.cneg(res) if s1 < 0 else res
        key = (p1c, p2c) if p1c <= p2c else (p2c, p1c)
        if key not in inv_ang_pair_cache:
            inv_ang_pair_cache[key] = ch.cmul(inv_ang(*key[0]), inv_ang(*key[1]))
        res = inv_ang_pair_cache[key]
        return ch.cneg(res) if s1 < 0 else res
    def inv_ang_chain(i, j, k): return inv_ang_prod((i, j), (j, k))

    ang_p4_cache = {}
    def ang4(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in ang_p4_cache:
            ang_p4_cache[key] = (ch.one, ch.zero) if is_unit_ang(*key) else ch.cpow4(ang_cache[key])
        return ang_p4_cache[key]

    s3_cache = {}; inv_s3_cache = {}
    def s3_key(i, j, k):
        s = frozenset((i, j, k))
        return s if 0 in s else frozenset(range(6)) - s
    def s3(i, j, k):
        s = s3_key(i, j, k)
        if s not in s3_cache:
            a, b, c_ = sorted(s)
            s3_cache[s] = g.add(g.add(sij(a, b), sij(a, c_)), sij(b, c_))
        return s3_cache[s]
    def inv_s3(i, j, k):
        s = s3_key(i, j, k)
        if s not in inv_s3_cache: inv_s3_cache[s] = g.div(ch.one, s3(i, j, k))
        return inv_s3_cache[s]

    sand_opt_map, _ = optimize_sand_flips_joint(I, Z0, Z1, basis_idx, hel_mask=hel_mask)
    def sand_canon(i, j, k, l):
        do_conj = False
        if i > l: i, l = l, i; do_conj = True
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        key4 = (i, l, min(p1, p2), max(p1, p2))
        chosen = sand_opt_map[key4]
        flipped = (chosen != p1)
        return (i, chosen[0], chosen[1], l), flipped, do_conj

    im_ml_cache = {}
    def im_ml(i, m, l):
        do_conj = False
        if i > l: i, l = l, i; do_conj = True
        key = (i, m, l)
        if key not in im_ml_cache:
            im_ml_cache[key] = ch.cscale(ch.cmul(ang(i, m), ch.cconj(ang(m, l))), c[m])
        res = im_ml_cache[key]
        return ch.cconj(res) if do_conj else res

    sand_raw_cache = {}
    def sand_raw(i, m1, m2, l):
        key = (i, m1, m2, l)
        if key not in sand_raw_cache: sand_raw_cache[key] = ch.cadd(im_ml(i, m1, l), im_ml(i, m2, l))
        return sand_raw_cache[key]

    def sand_val(i, j, k, l):
        key, flipped, do_conj = sand_canon(i, j, k, l)
        res = sand_raw(*key)
        if flipped: res = ch.cneg(res)
        if do_conj: res = ch.cconj(res)
        return res

    inv_sand_raw_cache = {}
    def inv_sand_raw(i, j, k, l):
        key, flipped, do_conj = sand_canon(i, j, k, l)
        if key not in inv_sand_raw_cache: inv_sand_raw_cache[key] = ch.cinv(sand_raw(*key))
        res = inv_sand_raw_cache[key]
        if flipped: res = ch.cneg(res)
        if do_conj: res = ch.cconj(res)
        return res

    sand4_raw_cache = {}
    def sand4_raw(i, j, k, l):
        key, _, do_conj = sand_canon(i, j, k, l)
        if key not in sand4_raw_cache: sand4_raw_cache[key] = ch.cpow4(sand_raw(*key))
        res = sand4_raw_cache[key]
        return ch.cconj(res) if do_conj else res

    c4_pair_cache = {}
    def c4_pair(k, l):
        key = (k, l) if k < l else (l, k)
        if key not in c4_pair_cache:
            if key[0] == Z1: c4_pair_cache[key] = c4[key[1]]
            elif key[1] == Z1: c4_pair_cache[key] = c4[key[0]]
            else: c4_pair_cache[key] = g.mul(c4[key[0]], c4[key[1]])
        return c4_pair_cache[key]

    op_mark("kinematics_base")

    # Stage 2: MHV (Lagrange super-collapse!)
    L_mhv = [Z0, Z1, others[0], others[1], others[2], I]
    def mhv_inv_n2(a, b): return inv_n2(L_mhv[a], L_mhv[b])
    def mhv_inv_ang(a, b): return inv_ang(L_mhv[a], L_mhv[b])
    def mhv_inv_prod(p1, p2): return inv_ang_prod((L_mhv[p1[0]], L_mhv[p1[1]]), (L_mhv[p2[0]], L_mhv[p2[1]]))

    r0_rv = {}
    def get_r0_rv(a, b, v):
        key = (a, b, v)
        if key not in r0_rv: r0_rv[key] = g.mul(mhv_inv_n2(0, a), mhv_inv_n2(b, v))
        return r0_rv[key]
    cyc60_terms = []
    for v in range(1, 6):
        rem = [x for x in range(1, 6) if x != v]
        parts = [((rem[0], rem[1]), (rem[2], rem[3])), ((rem[0], rem[2]), (rem[1], rem[3])), ((rem[0], rem[3]), (rem[1], rem[2]))]
        for (a, b), (c_, d) in parts:
            p1 = g.mul(mhv_inv_n2(a, b), g.add(get_r0_rv(a, b, v), get_r0_rv(b, a, v)))
            p2 = g.mul(mhv_inv_n2(c_, d), g.add(get_r0_rv(c_, d, v), get_r0_rv(d, c_, v)))
            cyc60_terms.append(g.mul(p1, p2))
    val_T1 = sum_tree(cyc60_terms)

    # 100% PURE-REAL, ZERO-CMUL, ZERO-inv_ang ULTRA-COLLAPSE OF BOTH val_G_match AND val_P_swap!
    # Law of cosines on Schouten triangle 1/M1 - 1/M2 + 1/M3 = 0 eliminates M1, M2, M3 completely!
    Z2 = Z[others[0]]; Z3 = Z[others[1]]; Z4 = Z[others[2]]
    n2_z = norm2(L_mhv[0], L_mhv[2]); n3_z = norm2(L_mhv[0], L_mhv[3]); n4_z = norm2(L_mhv[0], L_mhv[4])
    n34 = g.mul(n3_z, n4_z); n24 = g.mul(n2_z, n4_z); n23 = g.mul(n2_z, n3_z)
    r2r3 = g.mul(Z2[0], Z3[0]); i2i3 = g.mul(Z2[1], Z3[1])
    r2i3 = g.mul(Z2[0], Z3[1]); i2r3 = g.mul(Z2[1], Z3[0])
    p_r = g.sub(r2r3, i2i3); p_i = g.add(r2i3, i2r3)
    q_r = g.add(r2r3, i2i3); q_i = g.sub(i2r3, r2i3)
    qr_r4 = g.mul(q_r, Z4[0]); qi_i4 = g.mul(q_i, Z4[1])
    re_23_4 = g.add(g.mul(p_r, Z4[0]), g.mul(p_i, Z4[1]))
    re_24_3 = g.sub(qr_r4, qi_i4)
    re_34_2 = g.add(qr_r4, qi_i4)
    two = g.const(Fraction(2))
    q_34_2 = g.mul(re_34_2, g.sub(g.add(n34, n2_z), g.mul(two, re_34_2)))
    q_24_3 = g.mul(re_24_3, g.sub(g.add(n24, n3_z), g.mul(two, re_24_3)))
    q_23_4 = g.mul(re_23_4, g.sub(g.add(n23, n4_z), g.mul(two, re_23_4)))
    n12_m = norm2(L_mhv[1], L_mhv[2]); n34_m = norm2(L_mhv[3], L_mhv[4])
    n13_m = norm2(L_mhv[1], L_mhv[3]); n24_m = norm2(L_mhv[2], L_mhv[4])
    n14_m = norm2(L_mhv[1], L_mhv[4]); n23_m = norm2(L_mhv[2], L_mhv[3])
    N1_m = g.mul(n12_m, n34_m); N2_m = g.mul(n13_m, n24_m); N3_m = g.mul(n14_m, n23_m)
    num_gm = g.add(g.add(g.mul(q_34_2, N1_m), g.mul(q_24_3, N2_m)), g.mul(q_23_4, N3_m))
    # Law-of-cosines val_P_swap (sharing inv_all = inv_M123 * inv_z234 and q_r = Re(Z2*conj(Z3))!)
    re_34 = ch.cre_dot(Z3, Z4)
    re_24 = ch.cre_dot(Z2, Z4)
    ps1 = g.add(g.mul(n12_m, g.mul(n34, Z2[0])), g.mul(n34_m, g.mul(n2_z, re_34)))
    ps2 = g.add(g.mul(n13_m, g.mul(n24, Z3[0])), g.mul(n24_m, g.mul(n3_z, re_24)))
    ps3 = g.add(g.mul(n14_m, g.mul(n23, Z4[0])), g.mul(n23_m, g.mul(n4_z, q_r)))
    c_1 = g.sub(g.add(N2_m, N3_m), N1_m)
    c_2 = g.sub(g.add(N1_m, N3_m), N2_m)
    c_3 = g.sub(g.add(N1_m, N2_m), N3_m)
    num_ps = g.add(g.add(g.mul(c_1, ps1), g.mul(c_2, ps2)), g.mul(c_3, ps3))
    denom_G = g.mul(g.mul(N1_m, g.mul(N2_m, N3_m)), g.mul(n2_z, n34))
    val_G = g.mul(g.const(Fraction(8, 3)), g.div(g.sub(num_ps, num_gm), denom_G))
    mhv_C = g.add(val_T1, val_G)
    s4_terms = [c4_pair(i, j) if is_unit_ang(i, j) else (lambda s2: g.mul(s2, s2))(g.mul(sij(i, j), sij(i, j)))
                for i in range(6) for j in range(i+1, 6)]
    sum_s4 = sum_tree(s4_terms)
    S_mhv = g.mul(g.const(Fraction(2592)), g.mul(sum_s4, mhv_C))
    op_mark("after_MHV")

    # Stage 3: NMHV with factored dABC!
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    other_idx = [i for i in range(6) if i not in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})
    cnt_a = {a_: sum(1 for p in basis_perms if p[0] == a_) for a_ in used_a}
    cnt_c = {c_: sum(1 for p in basis_perms if p[2] == c_) for c_ in used_c}

    a0, b0, c0 = basis_perms[p0]
    # 1 / dA_pref = s3(5,0,1) * inv_c234^2 * conj(ang(5,0) * ang(0,1))
    # Note: inv_c234 is already computed in kinematics_base!
    # Check sign of dA_pref in original:
    #   inv_501_conj = -conj(inv_ang(5,0)*inv_ang(0,1))
    #   dA_pref = -inv_s3(5,0,1) * c234_2 * inv_501_conj = +inv_s3(5,0,1) * c234_2 * conj(inv_ang(5,0)*inv_ang(0,1))
    #Wait: inv_ang(i,j) = conj(ang(i,j)) / |ang(i,j)|^2, so 1/inv_ang(i,j) = ang(i,j)!
    # Therefore 1 / conj(inv_ang(5,0)*inv_ang(0,1)) = conj(ang(5,0)*ang(0,1))!
    def ang_prod(p1, p2):
        u1 = is_unit_ang(*p1); u2 = is_unit_ang(*p2)
        v1 = ang(*p1); v2 = ang(*p2)
        if u1 and u2: return (ch.one if v1[0] == v2[0] else g.const(Fraction(-1)), ch.zero)
        if u1: return v2 if v1[0] == ch.one else ch.cneg(v2)
        if u2: return v1 if v2[0] == ch.one else ch.cneg(v1)
        return ch.cmul(v1, v2)

    inv_c234_2 = g.mul(inv_c234, inv_c234)
    ang_501_conj = ch.cconj(ang_prod((5, 0), (0, 1)))
    inv_dA_pref_real = g.mul(s3(5, 0, 1), inv_c234_2)
    # ang(a0, b0) * ang(b0, c0)
    ang_a0b0c0 = ang_prod((a0, b0), (b0, c0))
    # Combine inv_dA_pref * ang(a0,b0) * ang(b0,c0)
    if ang_501_conj[1] == ch.zero:
        base_phi_c = ang_a0b0c0 if ang_501_conj[0] == ch.one else ch.cneg(ang_a0b0c0)
    else:
        base_phi_c = ch.cmul(ang_501_conj, ang_a0b0c0)
    base_phi = ch.cscale(base_phi_c, inv_dA_pref_real)

    # Note: sand_val(c0,5,0,1) and sand_val(a0,0,1,5)
    s_c0_501 = sand_val(c0, 5, 0, 1)
    s_a0_015 = sand_val(a0, 0, 1, 5)
    phi_no_c0 = ch.cmul(base_phi, s_a0_015)   # = phi / sand_val(c0,5,0,1)
    phi_no_a0 = ch.cmul(base_phi, s_c0_501)   # = phi / sand_val(a0,0,1,5)

    # |dA[p0]|^2 = 1 / (|phi_no_c0|^2 * |s_c0_501|^2) — avoids computing phi_full (-6 ops)!
    # Note: cnorm2(s_c0_501) is cached and reused by sand4_raw(c0,5,0,1) via SuperComplexHelper!
    dA0_norm2 = g.div(ch.one, g.mul(ch.cnorm2(phi_no_c0), ch.cnorm2(s_c0_501)))

    rat_c_cache = {c0: (ch.one, ch.zero)}
    def rat_c(c_):
        if c_ not in rat_c_cache:
            rat_c_cache[c_] = ch.cmul(s_c0_501, inv_sand_raw(c_, 5, 0, 1))
        return rat_c_cache[c_]
    rat_a_cache = {a0: (ch.one, ch.zero)}
    def rat_a(a_):
        if a_ not in rat_a_cache:
            rat_a_cache[a_] = ch.cmul(s_a0_015, inv_sand_raw(a_, 0, 1, 5))
        return rat_a_cache[a_]

    def cmul_u(u, v):
        if u[1] == ch.zero and u[0] == ch.one: return v
        if u[1] == ch.zero and u[0] == g.const(Fraction(-1)): return ch.cneg(v)
        if v[1] == ch.zero and v[0] == ch.one: return u
        if v[1] == ch.zero and v[0] == g.const(Fraction(-1)): return ch.cneg(u)
        return ch.cmul(u, v)

    c02_c52 = g.mul(c2[0], c2[5])
    c02_c12 = g.mul(c2[0], c2[1])
    inv_50_neg = ch.cneg(inv_ang(5, 0))
    dB_base_c = {}
    for c_ in used_c:
        fac = g.neg(g.mul(g.mul(inv_s3(c_, 5, 0), c02_c52), c2[c_]))
        ia = cmul_u(inv_ang(c_, 5), inv_50_neg)
        if c_ == c0:
            base = cmul_u(phi_no_c0, ia)
        else:
            # phi_full * inv_sand_raw(c_,5,0,1) = phi_no_c0 * rat_c(c_) !!
            base = cmul_u(phi_no_c0, cmul_u(rat_c(c_), ia))
        dB_base_c[c_] = ch.cscale(base, fac)
    inv_01 = inv_ang(0, 1)
    dC_base_a = {}
    for a_ in used_a:
        fac = g.mul(g.mul(inv_s3(0, 1, a_), c02_c12), c2[a_])
        ia = cmul_u(inv_ang(1, a_), inv_01)
        if a_ == a0:
            base = cmul_u(ia, phi_no_a0)
        else:
            # phi_full * inv_sand_raw(a_,0,1,5) = phi_no_a0 * rat_a(a_) !!
            base = cmul_u(ia, cmul_u(rat_a(a_), phi_no_a0))
        dC_base_a[a_] = ch.cscale(base, fac)

    tB_shared_c = {}
    for c_ in used_c:
        if cnt_c[c_] == 2:
            x, y = [k for k in (2, 3, 4) if k != c_]
            tB_shared_c[c_] = cmul_u(dB_base_c[c_], ch.cconj(inv_ang(x, y)))
    tC_shared_a = {}
    for a_ in used_a:
        if cnt_a[a_] == 2:
            x, y = [k for k in (2, 3, 4) if k != a_]
            tC_shared_a[a_] = cmul_u(dC_base_a[a_], ch.cconj(inv_ang(x, y)))

    dA_list = []; dB_list = []; dC_list = []
    for idx_p, (a, b, c_) in enumerate(basis_perms):
        if idx_p == p0:
            dA = (ch.one, ch.zero)
        else:
            # Compute ang(a0,b0)*ang(b0,c0) * inv_ang(a,b)*inv_ang(b,c_) with cancellations!
            # Check shared edge between {(a0,b0),(b0,c0)} and {(a,b),(b,c_)}
            e_num = [(a0, b0), (b0, c0)]
            e_den = [(a, b), (b, c_)]
            sgn_e = 1
            rem_num = []; used_den = [False, False]
            for u, v in e_num:
                matched = False
                for j, (x, y) in enumerate(e_den):
                    if not used_den[j] and {u, v} == {x, y}:
                        used_den[j] = True
                        if (u, v) != (x, y): sgn_e = -sgn_e
                        matched = True; break
                if not matched: rem_num.append((u, v))
            rem_den = [e_den[j] for j in range(2) if not used_den[j]]
            # Canonicalize single num/den pair for CSE across rows!
            ang_rat = (ch.one, ch.zero)
            if len(rem_num) == 1 and len(rem_den) == 1:
                u, v = rem_num[0]; x, y = rem_den[0]
                if u > v: u, v = v, u; sgn_e = -sgn_e
                if x > y: x, y = y, x; sgn_e = -sgn_e
                ang_rat = cmul_u(ang(u, v), inv_ang(x, y))
            else:
                for u, v in rem_num:
                    ang_rat = cmul_u(ang_rat, ang(u, v))
                for u, v in rem_den:
                    ang_rat = cmul_u(ang_rat, inv_ang(u, v))
            if sgn_e < 0: ang_rat = ch.cneg(ang_rat)
            dA = ang_rat
            if c_ != c0: dA = ch.cmul(dA, rat_c(c_))
            if a != a0: dA = ch.cmul(dA, rat_a(a))
        dA_list.append(dA)

        if c_ in tB_shared_c:
            tb = tB_shared_c[c_] if a < b else ch.cneg(tB_shared_c[c_])
            dB = ch.cmul(tb, ch.cmul(ch.cconj(inv_ang(1, a)), inv_sand_raw(0, c_, 5, b)))
        else:
            dB = ch.cmul(dB_base_c[c_], ch.cmul(ch.cconj(inv_ang_chain(1, a, b)), inv_sand_raw(0, c_, 5, b)))
        dB_list.append((c_, dB))

        if a in tC_shared_a:
            tc = tC_shared_a[a] if b < c_ else ch.cneg(tC_shared_a[a])
            dC = ch.cmul(tc, ch.cmul(ch.cconj(inv_ang(c_, 5)), inv_sand_raw(0, 1, a, b)))
        else:
            dC = ch.cmul(dC_base_a[a], ch.cmul(ch.cconj(inv_ang_chain(b, c_, 5)), inv_sand_raw(0, 1, a, b)))
        dC_list.append((a, dC))

    dA_s = [None if idx_p == p0 else g.add(d[0], d[1]) for idx_p, d in enumerate(dA_list)]
    dB_s = [g.add(d[1][0], d[1][1]) for d in dB_list]
    dC_s = [g.add(d[1][0], d[1][1]) for d in dC_list]
    op_mark("after_dABC")

    nmhv_hels = []
    for hidx, minus2 in enumerate(itertools.combinations(range(1, 6), 2)):
        h = [1]*6; h[0] = -1
        for m_ in minus2: h[m_] = -1
        if (hel_mask >> hidx) & 1: h = [-x for x in h]
        nmhv_hels.append(tuple(h))

    sqr4_cache = {}
    def sqr4(k, l):
        key = (k, l) if k < l else (l, k)
        if key not in sqr4_cache: sqr4_cache[key] = ch.cscale(ch.cconj(ang4(*key)), c4_pair(*key))
        return sqr4_cache[key]
    ang4_sqr4_cache = {}
    def ang4_sqr4(i, j, k, l):
        k1 = (i, j) if i < j else (j, i); k2 = (k, l) if k < l else (l, k)
        key = (k1, k2)
        if key not in ang4_sqr4_cache:
            a1 = ang4(*k1); a2_raw = ang4(*k2)
            if a1[0] == ch.one and a1[1] == ch.zero: ang4_sqr4_cache[key] = sqr4(*k2)
            elif a2_raw[0] == ch.one and a2_raw[1] == ch.zero: ang4_sqr4_cache[key] = ch.cscale(a1, c4_pair(*k2))
            else: ang4_sqr4_cache[key] = ch.cmul(a1, sqr4(*k2))
        return ang4_sqr4_cache[key]
    sand4_scaled_cache = {}
    def sand4(i, j, k, l):
        key, _, do_conj = sand_canon(i, j, k, l)
        skey = (key, do_conj, l)
        if skey not in sand4_scaled_cache:
            raw = sand4_raw(i, j, k, l)
            sand4_scaled_cache[skey] = raw if l == Z1 else ch.cscale(raw, c4[l])
        return sand4_scaled_cache[skey]

    u_sum_cache = {}
    def get_u_sum(u):
        if u not in u_sum_cache: u_sum_cache[u] = g.add(u[0], u[1])
        return u_sum_cache[u]
    def summed_karatsuba(pairs):
        if not pairs: return (ch.zero, ch.zero)
        if len(pairs) == 1: d, _, u = pairs[0]; return ch.cmul(d, u)
        pr = sum_tree([g.mul(d[0], u[0]) for d, _, u in pairs])
        pi = sum_tree([g.mul(d[1], u[1]) for d, _, u in pairs])
        ps = sum_tree([g.mul(ds, get_u_sum(u)) for _, ds, u in pairs])
        return (g.sub(pr, pi), g.sub(g.sub(ps, pr), pi))

    inv_c4_div = None
    if div_p4_c4_leg is not None:
        ic2 = g.mul(inv_c[div_p4_c4_leg], inv_c[div_p4_c4_leg])
        inv_c4_div = g.mul(ic2, ic2)

    s3_4_cache = {}
    def get_s3_4(i, j, k):
        sk = s3_key(i, j, k)
        if sk not in s3_4_cache:
            sv = s3(i, j, k); s2 = g.mul(sv, sv); s3_4_cache[sk] = g.mul(s2, s2)
        return s3_4_cache[sk]
    inv_c4_0 = ch.one if Z1 == 0 else (lambda x: g.mul(x, x))(g.mul(inv_c[0], inv_c[0])) if hel_mask != 0 else None
    P4_terms = [[[] for _ in range(4)] for _ in range(4)]
    for hel in nmhv_hels:
        M_set = {i for i in range(6) if hel[i] == -1}
        P_set = {i for i in range(6) if hel[i] == 1}
        if 0 in M_set:
            m_other = sorted(M_set - {0})
            if div_p4_c4_leg is None:
                w_hel = c4_pair(m_other[0], m_other[1])
            else:
                if div_p4_c4_leg in m_other:
                    other_m = m_other[0] if m_other[1] == div_p4_c4_leg else m_other[1]
                    w_hel = ch.one if other_m == Z1 else c4[other_m]
                else:
                    w_hel = g.mul(c4_pair(m_other[0], m_other[1]), inv_c4_div)
        else:
            ms = sorted(M_set)
            w_hel = c4_pair(ms[0], ms[1]) if ms[2] == Z1 else g.mul(c4_pair(ms[0], ms[1]), c4[ms[2]])
            if inv_c4_0 != ch.one:
                w_hel = g.mul(w_hel, inv_c4_0)

        u0_is_real = False; u0 = None
        mA = sorted(M_set & {2,3,4}); pA = sorted(P_set & {5,0,1})
        if len(mA)==1 and len(pA)==1:
            ms = [x for x in (5,0,1) if x != pA[0]]; u0 = sand4(mA[0], ms[0], ms[1], pA[0])
        elif len(mA)==2 and len(pA)==2: u0 = ang4_sqr4(mA[0], mA[1], pA[0], pA[1])
        elif len(mA)==0 and len(pA)==0: u0 = get_s3_4(5, 0, 1); u0_is_real = True
        uB = {}
        for c_ in used_c:
            ab = [x for x in (2,3,4) if x != c_]
            mB = sorted(M_set & {c_,5,0}); pB = sorted(P_set & {1,ab[0],ab[1]})
            if len(mB)==1 and len(pB)==1:
                ps = [x for x in (c_,5,0) if x != mB[0]]; uB[c_] = sand4(mB[0], ps[0], ps[1], pB[0])
            elif len(mB)==2 and len(pB)==2: uB[c_] = ang4_sqr4(mB[0], mB[1], pB[0], pB[1])
            elif len(mB)==0 and len(pB)==0: uB[c_] = (get_s3_4(c_, 5, 0), ch.zero)
        uC = {}
        for a in used_a:
            bc = [x for x in (2,3,4) if x != a]
            mC = sorted(M_set & {0,1,a}); pC = sorted(P_set & {bc[0],bc[1],5})
            if len(mC)==1 and len(pC)==1:
                ps = [x for x in (0,1,a) if x != mC[0]]; uC[a] = sand4(mC[0], ps[0], ps[1], pC[0])
            elif len(mC)==2 and len(pC)==2: uC[a] = ang4_sqr4(mC[0], mC[1], pC[0], pC[1])
            elif len(mC)==0 and len(pC)==0: uC[a] = (get_s3_4(0, 1, a), ch.zero)
        op_mark("nmhv_u")
        A = []
        for idx in range(4):
            cpairs = []; real_terms = []
            if u0 is not None:
                if idx == p0:
                    if u0_is_real: real_terms.append((u0, ch.zero))
                    else: real_terms.append(u0)
                else:
                    if u0_is_real: real_terms.append(ch.cscale(dA_list[idx], u0))
                    elif u0[1] == ch.zero: real_terms.append(ch.cscale(dA_list[idx], u0[0]))
                    else: cpairs.append((dA_list[idx], dA_s[idx], u0))
            c_, dB = dB_list[idx]
            if c_ in uB:
                ubv = uB[c_]
                if ubv[1] == ch.zero: real_terms.append(ch.cscale(dB, ubv[0]))
                else: cpairs.append((dB, dB_s[idx], ubv))
            a, dC = dC_list[idx]
            if a in uC:
                ucv = uC[a]
                if ucv[1] == ch.zero: real_terms.append(ch.cscale(dC, ucv[0]))
                else: cpairs.append((dC, dC_s[idx], ucv))
            res = summed_karatsuba(cpairs) if cpairs else None
            for rt in real_terms: res = rt if res is None else ((g.add(res[0], rt[0]), res[1]) if rt[1] == ch.zero else ch.cadd(res, rt))
            A.append(res)
        op_mark("nmhv_A")
        if w_hel == ch.one:
            for a in range(4):
                for b in range(a, 4): P4_terms[a][b].append(ch.cnorm2(A[a]) if a == b else ch.cre_dot(A[a], A[b]))
        else:
            wA = [ch.cscale(A[k], w_hel) for k in range(3)]
            for a in range(3):
                for b in range(a, 4): P4_terms[a][b].append(ch.cre_dot(wA[a], A[b]))
            P4_terms[3][3].append(g.mul(w_hel, ch.cnorm2(A[3])))
        op_mark("nmhv_P4")

    P4 = [[None]*4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4): P4[a][b] = sum_tree(P4_terms[a][b]); P4[b][a] = P4[a][b]
    op_mark("nmhv_P4")

    pi = ldl_perm; inv_pi = [0]*4
    for pos, orig in enumerate(pi): inv_pi[orig] = pos
    LP = [[ch.zero]*4 for _ in range(4)]; DP = [None]*4; VP = [[ch.zero]*4 for _ in range(4)]
    for j in range(4):
        LP[j][j] = ch.one; s = P4[pi[j]][pi[j]]
        for k in range(j): s = g.sub(s, g.mul(LP[j][k], VP[j][k]))
        DP[j] = s; inv_Dj = g.div(ch.one, DP[j]) if j < 3 else None
        for i in range(j+1, 4):
            s = P4[pi[i]][pi[j]]
            for k in range(j): s = g.sub(s, g.mul(LP[i][k], VP[j][k]))
            VP[i][j] = s
            LP[i][j] = g.mul(s, inv_Dj)
    op_mark("after_LDL_P4")

    v_klt = []
    for a, b, c_ in ALL_PERMS:
        inner = sand_val(0, 1, a, b)
        v = ch.cmul(ch.cconj(ang(1, a)), inner)
        if not is_unit_ang(c_, 5): v = ch.cmul(v, ch.cconj(ang(c_, 5)))
        elif ang(c_, 5)[0] != ch.one: v = ch.cneg(v)
        v_klt.append(v)
    r = [x[0] for x in v_klt]; m = [x[1] for x in v_klt]
    o0, o1 = other_idx[0], other_idx[1]
    det_klt = g.sub(g.mul(r[o0], m[o1]), g.mul(r[o1], m[o0]))
    inv_det_klt = g.div(ch.one, det_klt)
    mo1_s = g.mul(m[o1], inv_det_klt); ro1_s = g.mul(r[o1], inv_det_klt)
    mo0_s = g.mul(m[o0], inv_det_klt); ro0_s = g.mul(r[o0], inv_det_klt)
    M64_o0 = [g.sub(g.mul(ro1_s, m[k]), g.mul(mo1_s, r[k])) for k in basis_idx]
    M64_o1 = [g.sub(g.mul(mo0_s, r[k]), g.mul(ro0_s, m[k])) for k in basis_idx]
    B_rows = {}
    for orig_i, bi in enumerate(basis_idx):
        pos = inv_pi[orig_i]
        B_rows[(0, 1) + ALL_PERMS[bi] + (5,)] = {k: LP[pos][k] for k in range(pos + 1)}
    def row_mul_LP(row4):
        return {k: sum_tree([row4[pi[k]]] + [g.mul(row4[pi[pos]], LP[pos][k]) for pos in range(k+1, 4)]) for k in range(4)}
    B_rows[(0, 1) + ALL_PERMS[o0] + (5,)] = row_mul_LP(M64_o0)
    B_rows[(0, 1) + ALL_PERMS[o1] + (5,)] = row_mul_LP(M64_o1)
    op_mark("after_M64_LP")

    def lincomb_rows(terms):
        acc = {}
        for w, rd in terms:
            for col, val in rd.items():
                prod = g.mul(w, val)
                acc[col] = g.add(acc[col], prod) if col in acc else prod
        return acc
    if I == 0:
        cx_inv_c0 = {x: (g.neg(inv_c[0]) if (x == Z1 and SIGMA[Z1]==-1) else (inv_c[0] if x == Z1 else g.mul(c[x], inv_c[0])))
                     for x in (1, 2, 3, 4, 5)}
        for c_ in (2, 3, 4):
            rem = [x for x in (2, 3, 4) if x != c_]
            r_c1 = g.mul(cx_inv_c0[1], norm2(c_, 1))
            w1 = g.neg(g.add(ch.one, r_c1))
            w3 = g.mul(cx_inv_c0[5], norm2(c_, 5))
            for a, b in ((rem[0], rem[1]), (rem[1], rem[0])):
                w2 = g.sub(w1, g.mul(cx_inv_c0[a], norm2(c_, a)))
                B_rows[(0, c_, 1, a, b, 5)] = lincomb_rows([
                    (w1, B_rows[(0, 1, c_, a, b, 5)]),
                    (w2, B_rows[(0, 1, a, c_, b, 5)]),
                    (w3, B_rows[(0, 1, a, b, c_, 5)]),
                ])
    def get_inv_s5(x):
        if x == Z1: ic = inv_c[5] if SIGMA[Z1] == 1 else g.neg(inv_c[5])
        elif 5 == Z1: ic = inv_c[x] if SIGMA[Z1] == 1 else g.neg(inv_c[x])
        else: ic = g.mul(inv_c[x], inv_c[5])
        in2 = inv_n2(x, 5)
        return ic if in2 == ch.one else g.mul(ic, in2)
    inv_s5 = {x: get_inv_s5(x) for x in (2, 3, 4)}
    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.add(ch.one, g.mul(sij(a, c_), inv_s5[a]))
        wb1_s = g.add(ch.one, g.mul(sij(b, c_), inv_s5[b]))
        r1 = lincomb_rows([(wa1_s, B_rows[(0, b, 1, a, c_, 5)]), (ch.one, B_rows[(0, b, 1, c_, a, 5)])])
        r2 = lincomb_rows([(wb1_s, B_rows[(0, a, 1, b, c_, 5)]), (ch.one, B_rows[(0, a, 1, c_, b, 5)])])
        det = g.neg(g.mul(sij(a, b), g.add(sa0_ab, sij(b, 0)))); inv_det = g.div(ch.one, det)
        inv_det_a = g.mul(sij(a, 5), inv_det); inv_det_b = g.mul(sij(b, 5), inv_det)
        x1 = g.mul(sij(b, 0), inv_det_a); x2 = g.neg(g.mul(sa0_ab, inv_det_b))
        y1 = g.neg(g.mul(sb0_ab, inv_det_a)); y2 = g.mul(sij(a, 0), inv_det_b)
        B_rows[(0, a, b, 1, c_, 5)] = lincomb_rows([(x1, r1), (x2, r2)])
        B_rows[(0, b, a, 1, c_, 5)] = lincomb_rows([(y1, r1), (y2, r2)])
    # s_{1x} / s_{15} = (c[x] * norm2(1, x)) / (c[5] * norm2(1, 5)) -> c[1] CANCELS & ZERO DIVISIONS!
    inv_c5_n15 = inv_c[5] if is_unit_ang(1, 5) else (inv_n2(1, 5) if 5 == Z1 and SIGMA[Z1] == 1 else (g.neg(inv_n2(1, 5)) if 5 == Z1 else g.mul(inv_c[5], inv_n2(1, 5))))
    w0_s3 = g.mul(c[0], inv_c5_n15) if is_unit_ang(1, 0) else g.mul(g.mul(c[0], norm2(1, 0)), inv_c5_n15)
    s1x_s3 = {x: (g.mul(c[x], inv_c5_n15) if is_unit_ang(1, x) else g.mul(g.mul(c[x], norm2(1, x)), inv_c5_n15)) for x in (2, 3, 4)}
    w1_a = {a: g.add(w0_s3, s1x_s3[a]) for a in (2, 3, 4)}
    w2_c = {c_: g.neg(g.add(ch.one, s1x_s3[c_])) for c_ in (2, 3, 4)}
    for a, b, c_ in ALL_PERMS:
        B_rows[(0, a, b, c_, 1, 5)] = lincomb_rows([
            (w0_s3, B_rows[(0, 1, a, b, c_, 5)]),
            (w1_a[a], B_rows[(0, a, 1, b, c_, 5)]),
            (w2_c[c_], B_rows[(0, a, b, 1, c_, 5)]),
        ])
    op_mark("after_B4")

    cosets, z2_pairs, D_blocks = build_v4_z2_transform()
    z2_pairs = [list(p) for p in z2_pairs]
    z2_pairs[2][1], z2_pairs[2][2] = z2_pairs[2][2], z2_pairs[2][1]
    perm24 = list(range(24)); perm24[13], perm24[14] = 14, 13; perm24[16], perm24[17] = 17, 16
    D_blocks = D_blocks[np.ix_(perm24, perm24)]
    P6 = np.array([[1,1,1,0,0,0],[0,0,0,1,-1,1],[1,-1,0,0,0,0],[0,0,0,1,1,0],[1,1,-2,0,0,0],[0,0,0,1,-1,-2]], dtype=int)
    norms = [3,3,2,2,6,6]
    B0_frac = [[Fraction(int(D_blocks[i,j])) for j in range(6)] for i in range(6)]
    D_new_frac = [[Fraction(int(D_blocks[i,j])) for j in range(24)] for i in range(24)]
    for i in range(6):
        for j in range(6):
            s = Fraction(0)
            for a in range(6):
                if P6[i,a]==0: continue
                for b in range(6):
                    if P6[j,b]==0: continue
                    s += Fraction(int(P6[i,a])) * B0_frac[a][b] * Fraction(int(P6[j,b]))
            D_new_frac[i][j] = s / Fraction(norms[i]*norms[j])
    L_mat = [[Fraction(0)]*24 for _ in range(24)]; d_diag = [Fraction(0)]*24
    for j in range(24):
        L_mat[j][j] = Fraction(1); s = D_new_frac[j][j]
        for k in range(j): s -= L_mat[j][k]*L_mat[j][k]*d_diag[k]
        d_diag[j] = s
        for i in range(j+1, 24):
            s = D_new_frac[i][j]
            for k in range(j): s -= L_mat[i][k]*L_mat[j][k]*d_diag[k]
            L_mat[i][j] = s / d_diag[j]
    LT_rows = [[(i, L_mat[i][k]) for i in range(k+1, 24) if L_mat[i][k] != 0] for k in range(24)]
    def apply_P6(vec):
        x0,x1,x2,x3,x4,x5 = vec[:6]
        s01 = g.add(x0, x1); d01 = g.sub(x0, x1)
        e0 = g.add(s01, x2); e2 = d01; e4 = g.sub(s01, g.mul(g.const(Fraction(2)), x2))
        d34 = g.sub(x3, x4); s34 = g.add(x3, x4)
        e1 = g.add(d34, x5); e3 = s34; e5 = g.sub(d34, g.mul(g.const(Fraction(2)), x5))
        return [e0, e1, e2, e3, e4, e5] + vec[6:]
    orders = vp.ddm_orderings(6)
    B4_cols = [[B_rows[ord_].get(k, ch.zero) for ord_ in orders] for k in range(4)]
    U4_cols = [apply_LT(g, apply_P6(apply_Q_butterfly(g, B4_cols[k], cosets, z2_pairs)), LT_rows) for k in range(4)]
    op_mark("after_U4")

    d_scale = Fraction(5); d_norm = [d / d_scale for d in d_diag]
    diag_norms = []
    for k in range(4):
        by_d = {}
        for i in range(24): by_d.setdefault(d_norm[i], []).append(g.mul(U4_cols[k][i], U4_cols[k][i]))
        diag_norms.append(sum_tree([g.mul(g.const(dv), sum_tree(lst)) for dv, lst in by_d.items()]))
    S_nmhv_inner = sum_tree([g.mul(DP[k], diag_norms[k]) for k in range(4)])
    S_nmhv = g.mul(g.const(Fraction(432) * d_scale / Fraction(4)), g.mul(g.mul(inv_nmhv_scale, dA0_norm2), S_nmhv_inner))
    op_mark("after_diag_norms")

    g.ret_id = g.mul(global_pref, g.add(S_mhv, S_nmhv))
    live = set(); stack = [g.ret_id]
    while stack:
        u = stack.pop()
        if u in live: continue
        live.add(u); nd = g.nodes[u]
        if nd.op not in ("inp", "const"):
            if nd.a is not None: stack.append(nd.a)
            if nd.b is not None: stack.append(nd.b)
    counts = {}
    for u in live:
        if g.nodes[u].op in ("inp", "const"): continue
        st = stage_of.get(u, "final"); counts[st] = counts.get(st, 0) + 1
    return g, counts

