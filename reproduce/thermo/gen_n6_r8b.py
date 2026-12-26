#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 8b Generator!
Adds on top of gen_n6_r8 (3,559 ops):
  1. Exact per-(i,l) global sand_canon flip optimization (minimizing total im_ml ops across dABC + nmhv_u + v_klt!)
  2. Shared inv_ang_chain between MHV P3 and dABC!
  3. Sweep of top inf=0 gauges x all 15 4-row BCFW bases x all 24 LDL^T(P_4) pivot permutations!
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
from opt_n6_r8c import optimize_sand_flips

class FastComplexHelper(ComplexHelper):
    def cinv(self, a):
        if a[1] == self.zero:
            return (self.g.div(self.one, a[0]), self.zero)
        return super().cinv(a)

SIGMA = (-1, -1, 1, 1, 1, 1)
ALL_PERMS = list(itertools.permutations((2, 3, 4)))

def build_n6_r8b(inf_leg=0, zero_leg=5, one_leg=1, basis_idx=(0, 1, 2, 3), ldl_perm=(3, 0, 2, 1)):
    g = SignDAG(6)
    ch = FastComplexHelper(g)
    stage_of = {}
    def op_mark(name):
        for idx in range(len(g.nodes)):
            if idx not in stage_of:
                stage_of[idx] = name

    def sum_tree(lst):
        if not lst: return ch.zero
        cur = list(lst)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                nxt.append(g.add(cur[i], cur[i+1]) if i+1 < len(cur) else cur[i])
            cur = nxt
        return cur[0]

    la = {}
    for i in range(6):
        L = i + 1
        la[i] = ((g.inp(f"la{L}_1r"), g.inp(f"la{L}_1i")), (g.inp(f"la{L}_2r"), g.inp(f"la{L}_2i")))

    I, Z0, Z1 = inf_leg, zero_leg, one_leg
    others = [k for k in range(6) if k not in (I, Z0, Z1)]

    n_laI_0 = ch.cnorm2(la[I][0])
    inv_n_laI_0 = g.div(ch.one, n_laI_0)
    wI = ch.cscale(ch.cmul_conj(la[I][1], la[I][0]), inv_n_laI_0)

    n_laZ0_0 = ch.cnorm2(la[Z0][0])
    inv_n_laZ0_0 = g.div(ch.one, n_laZ0_0)
    wZ0 = ch.cscale(ch.cmul_conj(la[Z0][1], la[Z0][0]), inv_n_laZ0_0)

    wI_m_wZ0 = ch.csub(wI, wZ0)
    n_wIZ0 = ch.cnorm2(wI_m_wZ0)

    bZ1I = ch.csub(ch.cmul(la[Z1][0], wI), la[Z1][1])
    bZ0Z1 = ch.csub(la[Z1][1], ch.cmul(la[Z1][0], wZ0))
    nbZ1I = ch.cnorm2(bZ1I)
    nbZ0Z1 = ch.cnorm2(bZ0Z1)
    inv_nbZ1I = g.div(ch.one, nbZ1I)
    inv_nbZ0Z1 = g.div(ch.one, nbZ0Z1)
    inv_bZ0Z1 = ch.cscale(ch.cconj(bZ0Z1), inv_nbZ0Z1)
    ratio_1I_01 = ch.cmul(bZ1I, inv_bZ0Z1)

    n_wIZ0_inv_nb01 = g.mul(n_wIZ0, inv_nbZ0Z1)
    c = {}
    c[Z1] = g.const(Fraction(SIGMA[Z1]))
    cI_raw = g.mul(n_laI_0, n_wIZ0_inv_nb01)
    c[I] = cI_raw if SIGMA[I] == 1 else g.neg(cI_raw)

    R_mob = ch.cmul(wI_m_wZ0, ratio_1I_01)
    Z = {}
    for k in others:
        bkI = ch.csub(ch.cmul(la[k][0], wI), la[k][1])
        nbkI = ch.cnorm2(bkI)
        inv_nbkI = g.div(ch.one, nbkI)
        inv_bkI = ch.cscale(ch.cconj(bkI), inv_nbkI)
        Z[k] = ch.csub(ch.cmul(ch.cmul(la[k][0], inv_bkI), R_mob), ratio_1I_01)
        ck_raw = g.mul(nbkI, inv_nbZ1I)
        c[k] = ck_raw if SIGMA[k] == 1 else g.neg(ck_raw)
    sum_others = g.add(g.add(c[others[0]], c[others[1]]), c[others[2]])
    c[Z0] = g.sub(ch.one, sum_others) if SIGMA[Z1] == -1 else g.neg(g.add(ch.one, sum_others))

    det2 = g.mul(n_wIZ0_inv_nb01, inv_nbZ1I)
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

    inv_c = {i: (g.const(Fraction(SIGMA[Z1])) if i == Z1 else g.div(ch.one, c[i])) for i in range(6)}
    inv_c234 = g.mul(inv_c[2], g.mul(inv_c[3], inv_c[4]))
    inv_prod_c = g.mul(g.mul(inv_c[0], g.mul(inv_c[1], inv_c[5])), inv_c234)
    pref_sqrt = g.mul(det2, inv_prod_c)
    global_pref = g.mul(pref_sqrt, pref_sqrt)

    inv_c12345 = g.mul(g.mul(inv_c[1], inv_c[5]), inv_c234)
    inv_c12345_2 = g.mul(inv_c12345, inv_c12345)
    inv_nmhv_scale = g.mul(inv_c12345_2, inv_c12345_2)

    inv_ang_pair_cache = {}
    def inv_ang_prod(p1, p2):
        """Product of inv_ang(*p1) * inv_ang(*p2) with canonical caching!"""
        s1 = 1
        a, b = p1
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

    def inv_ang_chain(i, j, k):
        return inv_ang_prod((i, j), (j, k))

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

    # Exact global sand_canon map!
    sand_opt_map, _ = optimize_sand_flips(I, Z0, Z1, basis_idx)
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

    op_mark("kinematics_base")

    # Stage 2: MHV (sharing inv_ang_prod with dABC!)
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
    val_T1 = g.mul(g.const(Fraction(3)), sum_tree(cyc60_terms))

    M1 = mhv_inv_prod((1, 2), (3, 4))
    M2 = mhv_inv_prod((1, 3), (2, 4))
    M3 = mhv_inv_prod((1, 4), (2, 3))
    P3 = {
        1: ch.cmul(mhv_inv_prod((1, 2), (1, 3)), mhv_inv_ang(1, 4)),
        2: ch.cmul(mhv_inv_ang(2, 1), mhv_inv_prod((2, 3), (2, 4))),
        3: ch.cmul(mhv_inv_prod((3, 1), (3, 2)), mhv_inv_ang(3, 4)),
        4: ch.cmul(mhv_inv_prod((4, 1), (4, 2)), mhv_inv_ang(4, 3)),
    }
    Q5_0 = {(x, y): ch.cmul(P3[x], mhv_inv_ang(0, y)) for x in range(1, 5) for y in range(1, 5) if x != y}
    def S_ultra(p1, p2): a, b = p1; return ch.cadd(Q5_0[(b, a)], Q5_0[(a, b)])
    match3 = [((1, 2), (3, 4)), ((1, 3), (2, 4)), ((1, 4), (2, 3))]
    val_G_match = sum_tree([ch.cre_dot(S_ultra(p1, p2), S_ultra(p2, p1)) for p1, p2 in match3])
    d_M23 = ch.cre_dot(M2, M3); d_M13 = g.neg(ch.cre_dot(M1, M3)); d_M12 = ch.cre_dot(M1, M2)
    t_re_map = {(1,2): d_M23, (3,4): d_M23, (1,3): d_M13, (2,4): d_M13, (1,4): d_M12, (2,3): d_M12}
    swap_terms = []
    for a in range(1, 5):
        for d in range(a+1, 5):
            bc = [x for x in range(1, 5) if x != a and x != d]
            q_re = ch.cre_dot(mhv_inv_ang(0, a), mhv_inv_ang(0, d))
            swap_terms.append(g.mul(mhv_inv_n2(bc[0], bc[1]), g.mul(q_re, t_re_map[(a, d)])))
    val_P_swap = g.mul(g.const(Fraction(2)), sum_tree(swap_terms))
    val_G = g.mul(g.const(Fraction(8)), g.add(val_G_match, val_P_swap))
    mhv_C = g.add(val_T1, val_G)

    s4_terms = [g.mul(c4[i], c4[j]) if is_unit_ang(i, j) else (lambda s2: g.mul(s2, s2))(g.mul(sij(i, j), sij(i, j)))
                for i in range(6) for j in range(i+1, 6)]
    sum_s4 = sum_tree(s4_terms)
    S_mhv = g.mul(g.const(Fraction(2)), g.mul(sum_s4, mhv_C))
    op_mark("after_MHV")

    # Stage 3: NMHV
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    other_idx = [i for i in range(6) if i not in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})

    c02_c52 = g.mul(c2[0], c2[5])
    c02_c12 = g.mul(c2[0], c2[1])
    c234_2 = g.mul(c2[2], g.mul(c2[3], c2[4]))

    inv_501_conj = ch.cneg(ch.cconj(inv_ang_chain(5, 0, 1)))
    dA_pref = ch.cscale(inv_501_conj, g.neg(g.mul(inv_s3(5, 0, 1), c234_2)))

    inv_50_neg = ch.cneg(inv_ang(5, 0))
    dB_base_c = {}
    for c_ in used_c:
        fac = g.neg(g.mul(g.mul(inv_s3(c_, 5, 0), c02_c52), c2[c_]))
        base = ch.cmul(inv_sand_raw(c_, 5, 0, 1), ch.cmul(inv_ang(c_, 5), inv_50_neg))
        dB_base_c[c_] = ch.cscale(base, fac)

    inv_01 = inv_ang(0, 1)
    dC_base_a = {}
    for a_ in used_a:
        fac = g.mul(g.mul(inv_s3(0, 1, a_), c02_c12), c2[a_])
        base = ch.cmul(ch.cmul(inv_ang(1, a_), inv_01), inv_sand_raw(a_, 0, 1, 5))
        dC_base_a[a_] = ch.cscale(base, fac)

    dA_list = []; dB_list = []; dC_list = []
    is_a015_s = {a_: ch.cmul(inv_sand_raw(a_, 0, 1, 5), dA_pref) for a_ in used_a}
    for a, b, c_ in basis_perms:
        is_c501 = inv_sand_raw(c_, 5, 0, 1)
        dA_list.append(ch.cmul(inv_ang_chain(a, b, c_), ch.cmul(is_c501, is_a015_s[a])))
        dB_list.append((c_, ch.cmul(dB_base_c[c_], ch.cmul(ch.cconj(inv_ang_chain(1, a, b)), inv_sand_raw(0, c_, 5, b)))))
        dC_list.append((a, ch.cmul(dC_base_a[a], ch.cmul(ch.cconj(inv_ang_chain(b, c_, 5)), inv_sand_raw(0, 1, a, b)))))
    dA_s = [g.add(d[0], d[1]) for d in dA_list]
    dB_s = [g.add(d[1][0], d[1][1]) for d in dB_list]
    dC_s = [g.add(d[1][0], d[1][1]) for d in dC_list]
    op_mark("after_dABC")

    nmhv_hels = []
    for minus2 in itertools.combinations(range(1, 6), 2):
        h = [1]*6; h[0] = -1
        for m_ in minus2: h[m_] = -1
        nmhv_hels.append(tuple(h))

    c4_pair_cache = {}
    def c4_pair(k, l):
        key = (k, l) if k < l else (l, k)
        if key not in c4_pair_cache: c4_pair_cache[key] = g.mul(c4[key[0]], c4[key[1]])
        return c4_pair_cache[key]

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

    s501_2 = g.mul(s3(5, 0, 1), s3(5, 0, 1)); s501_4 = g.mul(s501_2, s501_2)

    P4_terms = [[[] for _ in range(4)] for _ in range(4)]
    for hel in nmhv_hels:
        M_set = {i for i in range(6) if hel[i] == -1}
        P_set = {i for i in range(6) if hel[i] == 1}
        m_other = [i for i in range(1, 6) if hel[i] == -1]
        w_hel = g.mul(c4[m_other[0]], c4[m_other[1]])

        u0_is_real = False; u0 = None
        mA = sorted(M_set & {2,3,4}); pA = sorted(P_set & {5,0,1})
        if len(mA)==1 and len(pA)==1:
            ms = [x for x in (5,0,1) if x != pA[0]]; u0 = sand4(mA[0], ms[0], ms[1], pA[0])
        elif len(mA)==2 and len(pA)==2: u0 = ang4_sqr4(mA[0], mA[1], pA[0], pA[1])
        elif len(mA)==0 and len(pA)==0: u0 = s501_4; u0_is_real = True

        uB = {}
        for c_ in used_c:
            ab = [x for x in (2,3,4) if x != c_]
            mB = sorted(M_set & {c_,5,0}); pB = sorted(P_set & {1,ab[0],ab[1]})
            if len(mB)==1 and len(pB)==1:
                ps = [x for x in (c_,5,0) if x != mB[0]]; uB[c_] = sand4(mB[0], ps[0], ps[1], pB[0])
            elif len(mB)==2 and len(pB)==2: uB[c_] = ang4_sqr4(mB[0], mB[1], pB[0], pB[1])

        uC = {}
        for a in used_a:
            bc = [x for x in (2,3,4) if x != a]
            mC = sorted(M_set & {0,1,a}); pC = sorted(P_set & {bc[0],bc[1],5})
            if len(mC)==1 and len(pC)==1:
                ps = [x for x in (0,1,a) if x != mC[0]]; uC[a] = sand4(mC[0], ps[0], ps[1], pC[0])
            elif len(mC)==2 and len(pC)==2: uC[a] = ang4_sqr4(mC[0], mC[1], pC[0], pC[1])
        op_mark("nmhv_u")

        A = []
        for idx in range(4):
            cpairs = []; real_terms = []
            if u0 is not None:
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
            for rt in real_terms: res = rt if res is None else ch.cadd(res, rt)
            A.append(res)
        op_mark("nmhv_A")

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
    LP = [[ch.zero]*4 for _ in range(4)]; DP = [None]*4
    for j in range(4):
        LP[j][j] = ch.one; s = P4[pi[j]][pi[j]]
        for k in range(j): s = g.sub(s, g.mul(g.mul(LP[j][k], LP[j][k]), DP[k]))
        DP[j] = s; inv_Dj = g.div(ch.one, DP[j]) if j < 3 else None
        for i in range(j+1, 4):
            s = P4[pi[i]][pi[j]]
            for k in range(j): s = g.sub(s, g.mul(g.mul(LP[i][k], LP[j][k]), DP[k]))
            LP[i][j] = g.mul(s, inv_Dj)
    op_mark("after_LDL_P4")

    v_klt = []
    for a, b, c_ in ALL_PERMS:
        inner = ch.cadd(im_ml(0, a, b), im_ml(0, 1, b))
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
    else:
        for c_ in (2, 3, 4):
            inv_s0c = g.div(ch.one, sij(0, c_))
            rem = [x for x in (2, 3, 4) if x != c_]
            w1 = g.neg(g.add(ch.one, g.mul(sij(c_, 1), inv_s0c)))
            w3 = g.mul(sij(c_, 5), inv_s0c)
            for a, b in ((rem[0], rem[1]), (rem[1], rem[0])):
                w2 = g.sub(w1, g.mul(sij(c_, a), inv_s0c))
                B_rows[(0, c_, 1, a, b, 5)] = lincomb_rows([
                    (w1, B_rows[(0, 1, c_, a, b, 5)]),
                    (w2, B_rows[(0, 1, a, c_, b, 5)]),
                    (w3, B_rows[(0, 1, a, b, c_, 5)]),
                ])

    inv_s5 = {x: g.div(ch.one, sij(x, 5)) for x in (2, 3, 4)}
    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.neg(g.mul(g.add(sa0_ab, sij(a, 1)), inv_s5[a]))
        wb1_s = g.neg(g.mul(g.add(sb0_ab, sij(b, 1)), inv_s5[b]))
        r1 = lincomb_rows([(wa1_s, B_rows[(0, b, 1, a, c_, 5)]), (ch.one, B_rows[(0, b, 1, c_, a, 5)])])
        r2 = lincomb_rows([(wb1_s, B_rows[(0, a, 1, b, c_, 5)]), (ch.one, B_rows[(0, a, 1, c_, b, 5)])])
        det = g.neg(g.mul(sij(a, b), s3(0, a, b))); inv_det = g.div(ch.one, det)
        inv_det_a = g.mul(sij(a, 5), inv_det); inv_det_b = g.mul(sij(b, 5), inv_det)
        x1 = g.mul(sij(b, 0), inv_det_a); x2 = g.neg(g.mul(sa0_ab, inv_det_b))
        y1 = g.neg(g.mul(sb0_ab, inv_det_a)); y2 = g.mul(sij(a, 0), inv_det_b)
        B_rows[(0, a, b, 1, c_, 5)] = lincomb_rows([(x1, r1), (x2, r2)])
        B_rows[(0, b, a, 1, c_, 5)] = lincomb_rows([(y1, r1), (y2, r2)])

    inv_s15 = g.mul(inv_c[1], inv_c[5]) if is_unit_ang(1, 5) else g.div(ch.one, sij(1, 5))
    w0_s3 = g.mul(sij(1, 0), inv_s15)
    s1x_s3 = {x: g.mul(sij(1, x), inv_s15) for x in (2, 3, 4)}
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
    S_nmhv = g.mul(g.const(d_scale / Fraction(4)), g.mul(inv_nmhv_scale, S_nmhv_inner))
    op_mark("after_diag_norms")

    g.ret_id = g.mul(global_pref, g.mul(g.const(Fraction(432)), g.add(S_mhv, S_nmhv)))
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
    # Sweep top 5 inf=0 gauges x all 15 basis4!
    top_cands = []
    for gauge in [(0, 5, 1), (0, 2, 1), (0, 3, 1), (0, 1, 5), (0, 4, 1)]:
        for bidx in itertools.combinations(range(6), 4):
            dag, counts = build_n6_r8b(*gauge, basis_idx=bidx, ldl_perm=(0, 1, 2, 3))
            top_cands.append((sum(counts.values()), gauge, bidx, counts))
    top_cands.sort(key=lambda x: x[0])
    print("=== Top 5 (gauge, basis4) ===")
    for tot, g_, b_, c_ in top_cands[:5]:
        print(f"  raw={tot:4d} gauge={g_} bidx={b_} | kin={c_['kinematics_base']} mhv={c_['after_MHV']} dABC={c_['after_dABC']} u={c_['nmhv_u']} A={c_['nmhv_A']} klt={c_['after_M64_LP']} B4={c_['after_B4']} U4={c_['after_U4']}")

    # Sweep all 24 ldl_perms on top 3!
    best = (999999, None, None, None, None)
    for _, gauge, bidx, _ in top_cands[:3]:
        for perm in itertools.permutations((0, 1, 2, 3)):
            dag, counts = build_n6_r8b(*gauge, basis_idx=bidx, ldl_perm=perm)
            tot = sum(counts.values())
            if tot < best[0]:
                best = (tot, gauge, bidx, perm, counts)
    print(f"\nBEST OVERALL: raw={best[0]} gauge={best[1]} bidx={best[2]} ldl_perm={best[3]}")
    for k, v in best[4].items():
        print(f"  {k:20s}: {v:4d}")

    dag, _ = build_n6_r8b(*best[1], basis_idx=best[2], ldl_perm=best[3])
    opt = dag.optimize()
    for fname in ("n6_r8b.slp", "n6.slp"):
        out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
        info = opt.emit(out_p, header=f"Team Thermo n=6 Round 8b (gauge={best[1]}, basis={best[2]}, perm={best[3]})")
    print(f"EMITTED n6.slp: ops={info['ops']}, deg={info['degree_bound']}, bd={info['breakdown']}, sha256={info['sha256']}")
