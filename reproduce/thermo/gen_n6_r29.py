#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 28 Native (0, 1, 5) Mobius-Gauge Real Spin-2 Sym^4 NMHV Engine!
Replaces R19's 1,743-op NMHV core with:
  - Native (0, 1, 5) split L = (0, 1, 5), R = (2, 3, 4) (100% Stage 1/MHV/Stage 4+5 sharing!)
  - Pole A = (2,3,4)|(5,0,1) vanishes identically (all 4 shared-pole dens/inv_d eliminated!)
  - Exact al-cancellation between pole numerators (al^4, al^3*be, al^2*be^2) and dens (al * den') (-30 ops!)
  - Exact shared base_B(4), base_C(2), base_C(3), raw_W(a,b) -> V_idx sharing into Stage 4 v_klt!
  - Zero-division 15-monomial real 3-vector m_h = (q_h*a, q_h*b, q_h*z) fourth-moment T_R with
    closed-form 2-op (uh, vh) in (0, 1, 5) gauge + shared U_abs = c[r1]*c[r2]*sij(r1,r2)!
  - Direct zero-division H_4 = R @ T_R @ R^T (or LDL^T(T_R) when degree_bound < 2^64) -> R19 LDL^T(H_4) -> Stage 4+5!
"""
import itertools, os, sys
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
import verify_p42 as vp
import gen_n6_r17 as r17
import semantic_cse as sc
from gen_n6_v4 import build_v4_z2_transform, apply_Q_butterfly
from gen_n6_r3a import SignDAG
from gen_n6_r8b import FastComplexHelper, SIGMA, ALL_PERMS

def apply_LT_clean(g, y, LT_rows):
    u = [None] * 24
    for i in range(24):
        by_abs = {}
        for j, c in LT_rows[i]:
            if y[j] is None: continue
            ac = abs(c); sgn = 1 if c > 0 else -1
            by_abs.setdefault(ac, []).append((sgn, y[j]))
        acc = y[i]
        for ac, items in by_abs.items():
            pos = [node for sgn, node in items if sgn == 1]
            neg = [node for sgn, node in items if sgn == -1]
            if pos and not neg:
                sub_acc = pos[0]
                for node in pos[1:]: sub_acc = g.add(sub_acc, node)
                term = g.mul(g.const(ac), sub_acc) if ac != 1 else sub_acc
                acc = term if acc is None else g.add(acc, term)
            elif neg and not pos:
                sub_acc = neg[0]
                for node in neg[1:]: sub_acc = g.add(sub_acc, node)
                term = g.mul(g.const(ac), sub_acc) if ac != 1 else sub_acc
                acc = g.neg(term) if acc is None else g.sub(acc, term)
            else:
                sub_acc = pos[0]
                for node in pos[1:]: sub_acc = g.add(sub_acc, node)
                for node in neg: sub_acc = g.sub(sub_acc, node)
                term = g.mul(g.const(ac), sub_acc) if ac != 1 else sub_acc
                acc = term if acc is None else g.add(acc, term)
        u[i] = acc
    return u

class SuperComplexHelper(FastComplexHelper):
    def __init__(self, g):
        super().__init__(g)
        self._sq_cache = {}
        self._csq_cache = {}

    def cnorm2(self, a):
        if a not in self._sq_cache:
            r2 = self.g.mul(a[0], a[0])
            i2 = self.g.mul(a[1], a[1])
            self._sq_cache[a] = (r2, i2)
        r2, i2 = self._sq_cache[a]
        return self.g.add(r2, i2)

    def csq(self, a):
        if a in self._csq_cache:
            return self._csq_cache[a]
        g = self.g
        if a in self._sq_cache:
            r2, i2 = self._sq_cache[a]
            re = g.sub(r2, i2)
        else:
            re = g.mul(g.sub(a[0], a[1]), g.add(a[0], a[1]))
        im = g.mul(g.const(Fraction(2)), g.mul(a[0], a[1]))
        res = (re, im)
        self._csq_cache[a] = res
        return res

def optimize_sand_flips_r28(basis_idx):
    """Exact global sand_canon flip optimizer for the sandwiches actually used in R28."""
    I, Z0, Z1 = 0, 1, 5
    def is_unit(x, y):
        return (x == I or y == I) or ({x, y} == {Z0, Z1})
    def im_cost(i, m, l):
        a1 = is_unit(i, m); a2 = is_unit(m, l)
        if a1 and a2: return 0
        if a1 or a2: return 0 if m == Z1 else 2
        return 5 if m == Z1 else 7

    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    sands = set()
    def add_s(i, j, k, l):
        if i > l: i, l = l, i
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        sands.add((i, l, min(p1, p2), max(p1, p2)))

    # v_klt sandwiches (all 6 perms)
    for a, b, c_ in ALL_PERMS:
        add_s(0, 1, a, b)
    # Pole B (c, 5, 0, 1) and Pole C (a, 0, 1, 5) + T_R (m2, 5, 0, 1)
    for m in (2, 3, 4):
        add_s(m, 5, 0, 1)
        add_s(m, 0, 1, 5)

    by_il = {}
    for (i, l, p1, p2) in sands:
        by_il.setdefault((i, l), []).append((p1, p2))
    chosen = {}
    for (i, l), plist in sorted(by_il.items()):
        best_c = 10**9; best_bits = None
        for bits in itertools.product((0, 1), repeat=len(plist)):
            ims = set()
            for bit, (p1, p2) in zip(bits, plist):
                pair = p1 if bit == 0 else p2
                ims.add((i, pair[0], l)); ims.add((i, pair[1], l))
            cost = sum(im_cost(*im) for im in ims)
            if cost < best_c:
                best_c = cost; best_bits = bits
        for bit, (p1, p2) in zip(best_bits, plist):
            chosen[(i, l, p1, p2)] = p1 if bit == 0 else p2
    return chosen

def build_n6_r29(basis_idx=(0, 1, 4, 5), ldl_perm=(3, 1, 2, 0), k_elim=4, route='I', trans_perm=(2, 3, 4), t4_perm=(0, 1, 2, 3)):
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

    def cmul_u(u, v):
        if u[1] == ch.zero and u[0] == ch.one: return v
        if u[1] == ch.zero and u[0] == g.const(Fraction(-1)): return ch.cneg(v)
        if v[1] == ch.zero and v[0] == ch.one: return u
        if v[1] == ch.zero and v[0] == g.const(Fraction(-1)): return ch.cneg(u)
        return ch.cmul(u, v)

    p0_in = {i: g.inp(f"p{i+1}_0") for i in range(6)}
    p1_in = {i: g.inp(f"p{i+1}_1") for i in range(6)}
    p2_in = {i: g.inp(f"p{i+1}_2") for i in range(6)}
    p3_in = {i: g.inp(f"p{i+1}_3") for i in range(6)}
    I, Z0, Z1 = 0, 1, 5
    others = [2, 3, 4]

    # =====================================================================
    # Stage 1: Kinematics in native (0, 1, 5) Mobius gauge (k_elim = 4)
    # =====================================================================
    keep_others = [k for k in others if k != k_elim]
    ka, kb = keep_others[0], keep_others[1]
    used_legs = [i for i in range(6) if i != k_elim]
    u_mom = {i: g.add(p0_in[i], p3_in[i]) for i in used_legs}
    w = {i: (g.div(p1_in[i], u_mom[i]), g.div(p2_in[i], u_mom[i])) for i in used_legs}

    wI_m_wZ0 = ch.csub(w[I], w[Z0]); n_wIZ0 = ch.cnorm2(wI_m_wZ0)
    dI1 = ch.csub(w[I], w[Z1]); n_dI1 = ch.cnorm2(dI1)
    d10 = ch.csub(w[Z1], w[Z0]); n_d10 = ch.cnorm2(d10)
    inv_d10 = (g.div(d10[0], n_d10), g.div(g.neg(d10[1]), n_d10))
    ratio_1I_01 = ch.cmul(dI1, inv_d10)
    R_mob = ch.cmul(wI_m_wZ0, ratio_1I_01)

    nbZ1I = g.mul(u_mom[Z1], n_dI1) # SIGMA[5] == 1
    nbZ0Z1 = g.mul(u_mom[Z1], n_d10)
    n_wIZ0_inv_nb01 = g.div(n_wIZ0, nbZ0Z1)
    c = {Z1: ch.one}
    c[I] = g.mul(u_mom[I], n_wIZ0_inv_nb01)
    c[Z0] = g.div(g.mul(u_mom[Z0], n_wIZ0), nbZ1I)

    Z = {}
    for k in keep_others:
        dw = ch.csub(w[I], w[k])
        ndw = ch.cnorm2(dw)
        inv_dw = (g.div(dw[0], ndw), g.div(g.neg(dw[1]), ndw))
        Z[k] = ch.csub(ch.cmul(R_mob, inv_dw), ratio_1I_01)
        uk_ndw = g.mul(u_mom[k], ndw)
        c[k] = g.div(uk_ndw, nbZ1I)

    # (2,2) mom-cons: c[k_elim] = -(1 + c[Z0] + c[ka] + c[kb])
    c_Z0_ka = g.add(c[Z0], c[ka])
    c_sum3 = g.add(c_Z0_ka, c[kb])
    c[k_elim] = g.neg(g.add(ch.one, c_sum3))

    # (1,2) mom-cons: c[k_elim]*Z[k_elim] = -(1 + c[ka]*Z[ka] + c[kb]*Z[kb])
    cZ = {}
    cZ[ka] = ch.cscale(Z[ka], c[ka])
    cZ[kb] = ch.cscale(Z[kb], c[kb])
    cZ_ab = ch.cadd(cZ[ka], cZ[kb])
    cZ_elim_re = g.neg(g.add(ch.one, cZ_ab[0]))
    cZ_elim_im = g.neg(cZ_ab[1])
    cZ[k_elim] = (cZ_elim_re, cZ_elim_im)
    Z[k_elim] = (g.div(cZ_elim_re, c[k_elim]), g.div(cZ_elim_im, c[k_elim]))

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
            if key[0] == Z1: cicj_cache[key] = c[key[1]]
            elif key[1] == Z1: cicj_cache[key] = c[key[0]]
            else: cicj_cache[key] = g.mul(c[key[0]], c[key[1]])
        return cicj_cache[key]
    cn1_cache = {}
    sij_cache = {}
    for i in range(6):
        for j in range(i+1, 6):
            if norm2_cache[(i, j)] == ch.one:
                sij_cache[(i, j)] = cicj(i, j)
            elif i == 1 and j in (2, 3, 4):
                cn1_cache[j] = g.mul(c[j], norm2_cache[(1, j)])
                sij_cache[(1, j)] = g.mul(c[1], cn1_cache[j])
            else:
                sij_cache[(i, j)] = g.mul(cicj(i, j), norm2_cache[(i, j)])
    def ang(i, j): return ang_cache[(i, j)] if i < j else ch.cneg(ang_cache[(j, i)])
    def sij(i, j): return sij_cache[(i, j)] if i < j else sij_cache[(j, i)]
    inv_n2_cache = {}
    def inv_n2(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_n2_cache:
            n2 = norm2_cache[key]
            inv_n2_cache[key] = ch.one if n2 == ch.one else g.div(ch.one, n2)
        return inv_n2_cache[key]

    c234 = g.mul(c[2], g.mul(c[3], c[4]))
    c1234 = g.mul(c[1], c234)
    c1234_2 = g.mul(c1234, c1234)
    c1234_4 = g.mul(c1234_2, c1234_2)
    pref_denom_sqrt = g.mul(c1234, g.mul(u_mom[I], nbZ1I))
    pref_denom = g.mul(pref_denom_sqrt, pref_denom_sqrt)

    s3_cache = {}
    def s3_key(i, j, k):
        s = frozenset((i, j, k))
        return s if 0 in s else frozenset(range(6)) - s
    def s3(i, j, k):
        s = s3_key(i, j, k)
        if s not in s3_cache:
            a, b, c_ = sorted(s)
            s3_cache[s] = g.add(g.add(sij(a, b), sij(a, c_)), sij(b, c_))
        return s3_cache[s]

    sand_opt_map = optimize_sand_flips_r28(basis_idx)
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
            if i == I and l == Z0 and m in cZ:
                im_ml_cache[key] = ch.cconj(cZ[m])
            elif i == I and l == Z1 and m in cZ:
                im_ml_cache[key] = (g.sub(cZ[m][0], c[m]), g.neg(cZ[m][1]))
            else:
                im_ml_cache[key] = ch.cscale(ch.cmul(ang(i, m), ch.cconj(ang(m, l))), c[m])
        res = im_ml_cache[key]
        return ch.cconj(res) if do_conj else res

    sand_raw_cache = {}
    def sand_raw(i, m1, m2, l):
        key = (i, m1, m2, l)
        if key not in sand_raw_cache:
            if i == I and l == Z0 and {m1, m2} == {ka, kb}:
                sand_raw_cache[key] = ch.cconj(cZ_ab)
            elif i == I and l == Z1 and {m1, m2} == {Z0, ka}:
                sand_raw_cache[key] = (g.sub(cZ[ka][0], c_Z0_ka), g.neg(cZ[ka][1]))
            else:
                sand_raw_cache[key] = ch.cadd(im_ml(i, m1, l), im_ml(i, m2, l))
        return sand_raw_cache[key]

    def sand_val(i, j, k, l):
        key, flipped, do_conj = sand_canon(i, j, k, l)
        res = sand_raw(*key)
        if flipped: res = ch.cneg(res)
        if do_conj: res = ch.cconj(res)
        return res

    c4_pair_cache = {}
    def c4_pair(k, l):
        key = (k, l) if k < l else (l, k)
        if key not in c4_pair_cache:
            if key[0] == Z1: c4_pair_cache[key] = c4[key[1]]
            elif key[1] == Z1: c4_pair_cache[key] = c4[key[0]]
            else: c4_pair_cache[key] = g.mul(c4[key[0]], c4[key[1]])
        return c4_pair_cache[key]

    op_mark("kinematics_base")

    # =====================================================================
    # Stage 2: MHV (211 ops pure-real law-of-cosines super-collapse!)
    # =====================================================================
    L_mhv = [Z0, Z1, others[0], others[1], others[2], I]
    def mhv_inv_n2(a, b): return inv_n2(L_mhv[a], L_mhv[b])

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

    # =====================================================================
    # Stage 3: Native (0, 1, 5) Real Spin-2 Sym^4 NMHV Engine!
    #   Split L = (0, 1, 5), R = (2, 3, 4). Pole A = (2,3,4)|(5,0,1) vanishes!
    #   Only Pole B = (c, 5, 0)|(1, a, b) and Pole C = (0, 1, a)|(b, c, 5) remain!
    # =====================================================================
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    other_idx = [i for i in range(6) if i not in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})

    # Precompute V_basis_map (shared 100% with Stage 4 v_klt!) and pull inv_V[oi] out of BOTH Pole B and Pole C!
    V_basis_map = {}
    inv_V_list = []
    for a, b, c_ in basis_perms:
        s01ab = sand_val(0, 1, a, b)
        v_b = cmul_u(cmul_u(ch.cconj(ang(1, a)), s01ab), ch.cconj(ang(c_, 5)))
        V_basis_map[(a, b, c_)] = v_b
        inv_V_list.append(ch.cinv(v_b))
    op_mark("nmhv_V_invV")

    cyclic234 = {(2, 3, 4), (3, 4, 2), (4, 2, 3)}
    sqr_234 = {}
    def get_sqr_234(x, y):
        sgn = 1
        if x > y: x, y = y, x; sgn = -1
        if (x, y) not in sqr_234:
            sqr_234[(x, y)] = ch.cscale(ch.cconj(ang(x, y)), cicj(x, y))
        return sqr_234[(x, y)] if sgn == 1 else ch.cneg(sqr_234[(x, y)])

    # Shared inv_be(x, y) = ang(x, y) / sij(x, y) = 1 / sqr(x, y) for the 3 pairs in {2, 3, 4}!
    inv_be_cache = {}
    def get_inv_be(x, y):
        sgn = 1
        if x > y: x, y = y, x; sgn = -1
        if (x, y) not in inv_be_cache:
            inv_s = g.div(ch.one, sij(x, y))
            inv_be_cache[(x, y)] = ch.cscale(ang(x, y), inv_s)
        return inv_be_cache[(x, y)] if sgn == 1 else ch.cneg(inv_be_cache[(x, y)])

    # =====================================================================
    # Stage 3a: Shared (2,3,4) Kinematics + Ultra-Compact 4-Col R' (Col 4 Deleted!)
    #   - Absorb four_s01 = 4*s01 into r_B, r_C and 1/four_s01 into inv_4s01_s234 (saves 8 muls in Rmat4!)
    #   - w_B = conj(1 - Z[c_]) * (Z[c_] - (c0+1)) in 4 ops, w_C = -(c0*conj(Z[a]) + c1*norm2(1,a)) in 4 ops!
    # =====================================================================
    s01 = sij(0, 1)
    four = g.const(Fraction(4))
    four_s01 = g.mul(four, s01)
    four_s01_2 = g.mul(four_s01, four_s01)
    neg_four_s01_c1 = g.neg(g.mul(four_s01, c[1]))
    one_p_c1 = g.add(ch.one, c[1])
    c0_p_1 = g.add(c[0], ch.one)
    c0_p_2 = g.add(c0_p_1, ch.one)

    cyc_pair = {}
    AZ = {}
    sv_map = {}
    u0_map = {}
    ang_sv_neg = {}   # -(ang(r1,r2) * sv) = (c0+1)*ang(r1,r2) - AZ[r]
    ang_u0c = {}      # (c[0]*ang(r1,r2) + c[1]*AZ[r]) = -ang(r1,r2)*al_C
    inv_4s01_s234 = {}
    for r in (2, 3, 4):
        rem = [x for x in (2, 3, 4) if x != r]
        r1, r2 = (rem[0], rem[1]) if (r, rem[0], rem[1]) in cyclic234 else (rem[1], rem[0])
        cyc_pair[r] = (r1, r2)
        ang_r = ang(r1, r2)
        AZ[r] = ch.cmul(ang_r, Z[r])
        sv_map[r] = (g.sub(Z[r][0], c0_p_1), Z[r][1])
        u0_map[r] = (g.add(c[0], g.mul(c[1], Z[r][0])), g.neg(g.mul(c[1], Z[r][1])))
        ang_sv_neg[r] = (g.sub(g.mul(c0_p_1, ang_r[0]), AZ[r][0]),
                         g.sub(g.mul(c0_p_1, ang_r[1]), AZ[r][1]))
        ang_u0c[r] = (g.add(g.mul(c[0], ang_r[0]), g.mul(c[1], AZ[r][0])),
                      g.add(g.mul(c[0], ang_r[1]), g.mul(c[1], AZ[r][1])))
        inv_4s01_s234[r] = g.div(ch.one, g.mul(four_s01, sij(r1, r2)))

    # Pole B (unique c_ in used_c): q1_s = 4*s01*q1, z1_s = z1/(4*s01), q0 = -q1_s * z1_s!
    Q_B = {}
    z1_cache = {}
    for c_ in used_c:
        a0, b0 = cyc_pair[c_]
        w_B = (g.sub(g.sub(g.mul(c0_p_2, Z[c_][0]), c0_p_1), norm2(1, c_)),
               g.neg(g.mul(c[0], Z[c_][1])))
        w_B2 = ch.csq(w_B)
        denom_r = g.mul(g.mul(s3(c_, 5, 0), cicj(a0, b0)), norm2(c_, 5))
        r_B = g.div(neg_four_s01_c1, denom_r)
        q1 = ch.cscale(w_B2, r_B)
        z1 = ch.cscale(ang_sv_neg[c_], g.mul(c[1], inv_4s01_s234[c_]))
        z1_cache[c_] = z1
        q0 = ch.cneg(ch.cmul(q1, z1))
        Q_B[c_] = (q0, q1)

    # Pole C (unique a in used_a): q1_s = 4*s01*q1, z3_neg_s = z3_neg/(4*s01), q0 = q1_s * z3_neg_s!
    Q_C = {}
    z3_cache = {}
    for a in used_a:
        b0, c0 = cyc_pair[a]
        w_C = (g.add(g.mul(c[0], Z[a][0]), g.mul(c[1], norm2(1, a))),
               g.neg(g.mul(c[0], Z[a][1])))
        w_C2 = ch.csq(w_C)
        denom_r = g.mul(g.mul(s3(0, 1, a), cicj(b0, c0)), norm2(1, a))
        r_C = g.div(four_s01, denom_r)
        q1 = ch.cscale(w_C2, r_C)
        z3_neg = ch.cscale(ang_u0c[a], inv_4s01_s234[a])
        z3_cache[a] = ch.cneg(z3_neg)
        q0 = ch.cmul(q1, z3_neg)
        Q_C[a] = (q0, q1)

    Rmat4 = [[None]*4 for _ in range(4)]
    for oi, (a, b, c_) in enumerate(basis_perms):
        q0B, q1B = Q_B[c_]
        q0C, q1C = Q_C[a]
        if (c_, a, b) not in cyclic234:
            q0B, q1B = ch.cneg(q0B), ch.cneg(q1B)
        if (a, b, c_) not in cyclic234:
            q0C, q1C = ch.cneg(q0C), ch.cneg(q1C)
        S0 = ch.cadd(q0B, q0C)
        S1 = ch.cadd(q1B, q1C)
        iV = inv_V_list[oi]
        c0 = ch.cmul(S0, iV)
        c1 = ch.cmul(S1, iV)
        Rmat4[oi] = [c0[0], c0[1], c1[0], c1[1]]
    op_mark("nmhv_Rmat4")

    # =====================================================================
    # Stage 3b: Ultra-Compact Zero-Division, Zero-Gamma, D_s-Absorbed T_R!
    # =====================================================================
    sL = s3(0, 1, 5)
    sL_2 = g.mul(sL, sL)
    sL_4 = g.mul(sL_2, sL_2)
    sL_8 = g.mul(sL_4, sL_4)

    M400 = M040 = M004 = M220 = M202 = M022 = None
    M310 = M130 = M301 = M031 = M103 = M013 = None
    M211 = M121 = M112 = None
    def add_acc(acc, val): return val if acc is None else g.add(acc, val)

    M004 = sL_8
    ab_m1_map = {}
    for m1, m2 in itertools.combinations(range(5), 2):
        if (m1, m2) == (0, 1): continue
        if m1 == 0:
            r = m2; r1, r2 = cyc_pair[r]
            a_h, b_h = ang_sv_neg[r]
            z = g.sub(g.mul(c[0], sij(r1, r2)), g.mul(g.mul(c[1], c[r]), ch.cnorm2(sv_map[r])))
        elif m1 == 1:
            r = m2; r1, r2 = cyc_pair[r]
            w1_r = (g.sub(ch.one, g.mul(one_p_c1, Z[r][0])), g.neg(g.mul(one_p_c1, Z[r][1])))
            ang_r = ang(r1, r2)
            a_h = g.sub(g.mul(one_p_c1, AZ[r][0]), ang_r[0])
            b_h = g.sub(g.mul(one_p_c1, AZ[r][1]), ang_r[1])
            ab_m1_map[r] = (a_h, b_h)
            z = g.sub(g.mul(c[1], sij(r1, r2)), g.mul(g.mul(c[0], c[r]), ch.cnorm2(w1_r)))
        else:
            r0 = [x for x in (2, 3, 4) if x not in (m1, m2)][0]
            r1, r2 = cyc_pair[r0]
            a_h, b_h = ang_u0c[r0]
            z = g.sub(g.mul(c[r0], ch.cnorm2(u0_map[r0])), g.mul(s01, sij(r1, r2)))

        aa = g.mul(a_h, a_h); bb = g.mul(b_h, b_h); zz = g.mul(z, z)
        ab = g.mul(a_h, b_h); az = g.mul(a_h, z); bz = g.mul(b_h, z)
        M400 = add_acc(M400, g.mul(aa, aa)); M220 = add_acc(M220, g.mul(aa, bb)); M202 = add_acc(M202, g.mul(aa, zz))
        M310 = add_acc(M310, g.mul(aa, ab)); M301 = add_acc(M301, g.mul(aa, az)); M211 = add_acc(M211, g.mul(aa, bz))
        M040 = add_acc(M040, g.mul(bb, bb)); M022 = add_acc(M022, g.mul(bb, zz))
        M130 = add_acc(M130, g.mul(bb, ab)); M121 = add_acc(M121, g.mul(bb, az)); M031 = add_acc(M031, g.mul(bb, bz))
        M004 = add_acc(M004, g.mul(zz, zz))
        M112 = add_acc(M112, g.mul(zz, ab)); M103 = add_acc(M103, g.mul(zz, az)); M013 = add_acc(M013, g.mul(zz, bz))

    gam_bar = g.mul(c234, s01)
    g2 = g.mul(two, gam_bar)
    g4 = g.mul(two, g2)
    g2_4 = g.mul(g2, g2)
    A2B2_z2 = g.add(M202, M022)
    A4_B4 = g.add(M400, M040)
    A4_m_B4 = g.sub(M400, M040)
    AB_sum = g.add(M310, M130)
    AB_dif = g.sub(M310, M130)
    two_M220 = g.mul(two, M220)
    t00_base = g.add(M004, g.mul(g4, A2B2_z2))
    m301_121 = g.add(M301, M121)
    m031_211 = g.add(M031, M211)
    g4_AB_sum = g.mul(g4, AB_sum)

    TR = [[None]*5 for _ in range(5)]
    TR[0][0] = g.add(t00_base, g.mul(g2_4, g.sub(A4_B4, two_M220)))
    TR[1][1] = g.add(t00_base, g.mul(g.const(Fraction(4)), g.mul(g2_4, M220)))
    TR[0][1] = g.mul(two, g.mul(g2_4, AB_dif))
    TR[0][2] = g.add(g.add(M103, g.mul(g2, m301_121)), g.mul(g4, M121))
    TR[0][3] = g.neg(g.add(g.add(M013, g.mul(g2, m031_211)), g.mul(g4, M211)))
    TR[0][4] = g.add(g.sub(M202, M022), g.mul(g2, A4_m_B4))
    TR[1][2] = g.add(M013, g.mul(g4, M031))
    TR[1][3] = g.add(M103, g.mul(g4, M301))
    TR[1][4] = g.add(g.mul(two, M112), g4_AB_sum)
    TR[2][2] = g.add(A2B2_z2, g.mul(g4, g.add(M040, M220)))
    TR[3][3] = g.add(A2B2_z2, g.mul(g4, g.add(M400, M220)))
    TR[2][3] = g.neg(g4_AB_sum)
    TR[2][4] = m301_121
    TR[3][4] = m031_211
    TR[4][4] = g.add(A4_B4, two_M220)
    for a in range(5):
        for b in range(a+1, 5): TR[b][a] = TR[a][b]
    op_mark("nmhv_TR")

    # =====================================================================
    # Stage 3c: Ultra-Compact Vieta Transversal Null Vector e_tilde_s
    #   With z_i_s = z_i / four_s01:
    #     inv_k2_k0 = (-3/8) / k2_im_r  (pure constant!)
    #     inv_k2_h1 = (-3/2) / (four_s01 * k2_im_r) = 4 * inv_k2_k0 / four_s01 -> or 1 div: inv_k2 = 1 / k2_im_r!
    # =====================================================================
    r0_t, r1_t, r2_t = trans_perm
    r1_0, r2_0 = cyc_pair[r0_t]
    r1_1, r2_1 = cyc_pair[r1_t]
    r1_2, r2_2 = cyc_pair[r2_t]
    u1 = ch.cconj(ang(r1_0, r2_0))
    u2 = ch.cneg(ch.cconj(ang(r1_1, r2_1)))
    u3 = ch.cneg(ch.cconj(ang(r1_2, r2_2)))
    K0 = ch.cmul(ch.cmul(u1, u2), u3)
    z1 = z1_cache[r0_t] if r0_t in z1_cache else ch.cscale(ang_sv_neg[r0_t], g.mul(c[1], inv_4s01_s234[r0_t]))
    z2 = ch.cscale(ab_m1_map[r1_t], g.mul(c[0], inv_4s01_s234[r1_t]))
    z3 = z3_cache[r2_t] if r2_t in z3_cache else ch.cneg(ch.cscale(ang_u0c[r2_t], inv_4s01_s234[r2_t]))
    z1_p_z2 = ch.cadd(z1, z2)
    z12 = ch.cmul(z1, z2)
    e1_s = ch.cadd(z1_p_z2, z3)
    e2_s = ch.cadd(z12, ch.cmul(z1_p_z2, z3))
    e3_s = ch.cmul(z12, z3)
    k1_r = ch.cmul(K0, e1_s)
    k2_im_r = g.add(g.mul(K0[0], e2_s[1]), g.mul(K0[1], e2_s[0]))
    k3_r = ch.cmul(K0, e3_s)
    # h1_r = s01 * k1_r + (c234 * four_s01^2) * conj(k3_r)  (scaled by 1/four_s01 relative to unscaled h1_r!)
    h1_r = ch.cadd(ch.cscale(k1_r, s01), ch.cscale(ch.cconj(k3_r), g.mul(c234, four_s01_2)))
    # inv_k2_k0 = -3 / (8 * k2_im_r);  inv_k2_h1 = (-3 / (2 * four_s01 * k2_im_r)) -> 1 div:
    # Actually: inv_k2_h1 = (-3/2) / (four_s01 * k2_im_r), inv_k2_k0 = (1/4) * four_s01 * inv_k2_h1 = s01 * inv_k2_h1!
    inv_k2_h1 = g.div(g.const(Fraction(-3, 2)), g.mul(four_s01, k2_im_r))
    inv_k2_k0 = g.mul(s01, inv_k2_h1)
    e_tilde = [g.mul(K0[1], inv_k2_k0), g.mul(K0[0], inv_k2_k0),
               g.mul(h1_r[1], inv_k2_h1), g.mul(h1_r[0], inv_k2_h1)]
    op_mark("nmhv_null_e")

    # T_4 = T' + e_tilde @ g^T + g @ e_tilde^T, g = t_4 + (1/2) T_{44} e_tilde
    half_T44 = g.mul(g.const(Fraction(1, 2)), TR[4][4])
    g_vec = [g.add(TR[i][4], g.mul(half_T44, e_tilde[i])) for i in range(4)]
    T4 = [[None]*4 for _ in range(4)]
    for i in range(4):
        T4[i][i] = g.add(TR[i][i], g.mul(two, g.mul(e_tilde[i], g_vec[i])))
        for j in range(i+1, 4):
            val = g.add(TR[i][j], g.add(g.mul(e_tilde[i], g_vec[j]), g.mul(g_vec[i], e_tilde[j])))
            T4[i][j] = T4[j][i] = val
    op_mark("nmhv_T4")

    # Stage 3d + Stage 4a: H_4 Bypass (Route I: dense Y = R' @ L_T, or Route II: unit-lower LP = L_R @ L_2)
    pi = ldl_perm; inv_pi = [0]*4
    for pos, orig in enumerate(pi): inv_pi[orig] = pos

    def ldl_4x4(M, perm=(0, 1, 2, 3)):
        L = [[ch.zero]*4 for _ in range(4)]; D = [None]*4; V = [[ch.zero]*4 for _ in range(4)]
        for j in range(4):
            L[j][j] = ch.one; s = M[perm[j]][perm[j]]
            for k in range(j): s = g.sub(s, g.mul(L[j][k], V[j][k]))
            D[j] = s; inv_Dj = g.div(ch.one, D[j]) if j < 3 else None
            for i in range(j+1, 4):
                s = M[perm[i]][perm[j]]
                for k in range(j): s = g.sub(s, g.mul(L[i][k], V[j][k]))
                V[i][j] = s
                L[i][j] = g.mul(s, inv_Dj)
        return L, D

    if route == "I":
        # Dense Y = R' @ L_T -> directly into Stage 4!
        LT4, DP = ldl_4x4(T4, t4_perm)
        # Reorder columns of Rmat4 by t4_perm so Rmat4_p @ LT4 matches LT4 @ DP @ LT4^T!
        Y = [[None]*4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                acc = Rmat4[i][t4_perm[j]]
                for k in range(j+1, 4):
                    acc = g.add(acc, g.mul(Rmat4[i][t4_perm[k]], LT4[k][j]))
                Y[i][j] = acc
        op_mark("nmhv_H4_bypass")
        LP = None
    else:
        # Route II: Rmat4[pi] = L_R @ U_R (unit lower x upper) -> M4 = U_R @ T4 @ U_R^T -> LDL(M4) = L2 @ D @ L2^T -> LP = L_R @ L2!
        # 4x4 LU of Rp[pos][j] = Rmat4[pi[pos]][j]
        LR = [[ch.zero]*4 for _ in range(4)]
        UR = [[ch.zero]*4 for _ in range(4)]
        for i in range(4):
            LR[i][i] = ch.one
            for j in range(i, 4):
                s = Rmat4[pi[i]][j]
                for k in range(i):
                    s = g.sub(s, g.mul(LR[i][k], UR[k][j]))
                UR[i][j] = s
            if i < 3:
                inv_Uii = g.div(ch.one, UR[i][i])
                for j in range(i+1, 4):
                    s = Rmat4[pi[j]][i]
                    for k in range(i):
                        s = g.sub(s, g.mul(LR[j][k], UR[k][i]))
                    LR[j][i] = g.mul(s, inv_Uii)
        M4 = [[None]*4 for _ in range(4)]
        if route == "II_direct":
            # W = UR @ T4 (UR is upper-triangular: row i sums k=i..3)
            W = [[sum_tree([g.mul(UR[i][k], T4[k][j]) for k in range(i, 4)]) for j in range(4)] for i in range(4)]
            for i in range(4):
                for j in range(i, 4):
                    M4[i][j] = M4[j][i] = sum_tree([g.mul(W[i][k], UR[j][k]) for k in range(j, 4)])
        else:
            # II_ldl: LDL(T4) = LT4 @ DT4 @ LT4^T, Z = UR @ LT4, M4 = Z @ DT4 @ Z^T
            LT4, DT4 = ldl_4x4(T4, (0, 1, 2, 3))
            Z_m = [[None]*4 for _ in range(4)]
            DZ_m = [[None]*4 for _ in range(4)]
            for i in range(4):
                for j in range(4):
                    # sum_{k=max(i,j)}^3 UR[i][k] * LT4[k][j]
                    terms = []
                    if i <= j:
                        terms.append(UR[i][j]) # LT4[j][j] = 1
                        for k in range(j+1, 4):
                            terms.append(g.mul(UR[i][k], LT4[k][j]))
                    else:
                        for k in range(i, 4):
                            terms.append(g.mul(UR[i][k], LT4[k][j]))
                    Z_m[i][j] = sum_tree(terms)
                    DZ_m[i][j] = g.mul(DT4[j], Z_m[i][j])
            for i in range(4):
                for j in range(i, 4):
                    M4[i][j] = M4[j][i] = sum_tree([g.mul(Z_m[i][k], DZ_m[j][k]) for k in range(4)])
        L2, DP = ldl_4x4(M4, (0, 1, 2, 3))
        # LP = LR @ L2 (unit lower x unit lower = 8 ops!)
        LP = [[ch.zero]*4 for _ in range(4)]
        for i in range(4):
            LP[i][i] = ch.one
            for j in range(i):
                acc = g.add(LR[i][j], L2[i][j])
                for k in range(j+1, i):
                    acc = g.add(acc, g.mul(LR[i][k], L2[k][j]))
                LP[i][j] = acc
        op_mark("nmhv_H4_bypass")

    v_klt = []
    for a, b, c_ in ALL_PERMS:
        if (a, b, c_) in V_basis_map:
            v = V_basis_map[(a, b, c_)]
        else:
            inner = sand_val(0, 1, a, b)
            v = cmul_u(ch.cconj(ang(1, a)), inner)
            v = cmul_u(v, ch.cconj(ang(c_, 5)))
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
    if route == "I":
        for orig_i, bi in enumerate(basis_idx):
            B_rows[(0, 1) + ALL_PERMS[bi] + (5,)] = {k: Y[orig_i][k] for k in range(4)}
        def row_mul_Y(row4):
            return {k: sum_tree([g.mul(row4[j], Y[j][k]) for j in range(4)]) for k in range(4)}
        B_rows[(0, 1) + ALL_PERMS[o0] + (5,)] = row_mul_Y(M64_o0)
        B_rows[(0, 1) + ALL_PERMS[o1] + (5,)] = row_mul_Y(M64_o1)
    else:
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
    for c_ in (2, 3, 4):
        rem = [x for x in (2, 3, 4) if x != c_]
        s0c = sij(0, c_)
        r_c1 = g.div(sij(1, c_), s0c)
        w1 = g.neg(g.add(ch.one, r_c1))
        w3 = g.div(sij(5, c_), s0c)
        for a, b in ((rem[0], rem[1]), (rem[1], rem[0])):
            w2 = g.sub(w1, g.div(sij(a, c_), s0c))
            B_rows[(0, c_, 1, a, b, 5)] = lincomb_rows([
                (w1, B_rows[(0, 1, c_, a, b, 5)]),
                (w2, B_rows[(0, 1, a, c_, b, 5)]),
                (w3, B_rows[(0, 1, a, b, c_, 5)]),
            ])
    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.add(ch.one, g.div(sij(a, c_), sij(a, 5)))
        wb1_s = g.add(ch.one, g.div(sij(b, c_), sij(b, 5)))
        r1 = lincomb_rows([(wa1_s, B_rows[(0, b, 1, a, c_, 5)]), (ch.one, B_rows[(0, b, 1, c_, a, 5)])])
        r2 = lincomb_rows([(wb1_s, B_rows[(0, a, 1, b, c_, 5)]), (ch.one, B_rows[(0, a, 1, c_, b, 5)])])
        det = g.neg(g.mul(sij(a, b), g.add(sa0_ab, sij(b, 0)))); inv_det = g.div(ch.one, det)
        inv_det_a = g.mul(sij(a, 5), inv_det); inv_det_b = g.mul(sij(b, 5), inv_det)
        x1 = g.mul(sij(b, 0), inv_det_a); x2 = g.neg(g.mul(sa0_ab, inv_det_b))
        y1 = g.neg(g.mul(sb0_ab, inv_det_a)); y2 = g.mul(sij(a, 0), inv_det_b)
        B_rows[(0, a, b, 1, c_, 5)] = lincomb_rows([(x1, r1), (x2, r2)])
        B_rows[(0, b, a, 1, c_, 5)] = lincomb_rows([(y1, r1), (y2, r2)])
    w0_s3 = c[0]
    s1x_s3 = {x: cn1_cache[x] for x in (2, 3, 4)}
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
    U4_cols = [apply_LT_clean(g, apply_P6(apply_Q_butterfly(g, B4_cols[k], cosets, z2_pairs)), LT_rows) for k in range(4)]
    op_mark("after_U4")

    d_scale = Fraction(5); d_norm = [d / d_scale for d in d_diag]
    diag_norms = []
    for k in range(4):
        by_d = {}
        for i in range(24): by_d.setdefault(d_norm[i], []).append(g.mul(U4_cols[k][i], U4_cols[k][i]))
        diag_norms.append(sum_tree([g.mul(g.const(dv), sum_tree(lst)) for dv, lst in by_d.items()]))
    S_nmhv_inner = sum_tree([g.mul(DP[k], diag_norms[k]) for k in range(4)])
    c234_2 = g.mul(c234, c234); c234_4 = g.mul(c234_2, c234_2)
    S_nmhv = g.div(g.mul(g.mul(g.const(Fraction(432) * d_scale / Fraction(4)), c234_4), S_nmhv_inner), sL_8)
    op_mark("after_diag_norms")

    g.ret_id = g.div(g.add(S_mhv, S_nmhv), pref_denom)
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


if __name__ == "__main__":
    import thermo_superopt as ts
    import thermo_mitm as tm
    dag, counts = build_n6_r29(basis_idx=(1, 3, 4, 5), ldl_perm=(3, 0, 2, 1), k_elim=4,
                               route="II_direct", trans_perm=(2, 3, 4), t4_perm=(0, 1, 2, 3))
    raw_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r29_raw.slp')
    info = dag.optimize().emit(raw_p, header="Team Thermo n=6 R29 native (0,1,5) Sym4 + Universal Null-Vector H4 Bypass")
    print(f"raw_live={sum(counts.values())}, dag_opt={info['ops']}")
    print("  stages:", counts)
    hdr, ops, ret = sc.parse_slp(raw_p)
    hdr, opt_ops, opt_ret = r17.full_opt_r17(hdr, ops, ret, verbose=False)
    r17_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r29_r17.slp')
    sha_r17 = sc.write_slp(r17_p, hdr, opt_ops, opt_ret)
    print(f"  post_r17={len(opt_ops)} ops, sha256={sha_r17}")
    sopt_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r29_sopt.slp')
    mitm_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r29_mitm.slp')
    out_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r29.slp')
    ts.run_superopt(r17_p, sopt_p)
    tm.run_mitm(sopt_p, mitm_p)
    ts.run_superopt(mitm_p, out_p)
