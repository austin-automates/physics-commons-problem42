#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
import itertools, os, sys
from fractions import Fraction
import numpy as np
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
import verify_p42 as vp
import gen_n6_r29 as r29
import gen_n6_r17 as r17
import semantic_cse as sc
from gen_n6_r3a import SignDAG
from gen_n6_r8b import ALL_PERMS

# Precompute C24 and V4 orbits once for g4_diag
_ORDERS = vp.ddm_orderings(6)
_IDX_OF = {o: i for i, o in enumerate(_ORDERS)}
_C24 = vp.colour_matrix(6, nc=3)
_BCJ_ORDERS = [(0, 1) + p + (5,) for p in ALL_PERMS]
_V4 = [{1:1,2:2,3:3,4:4}, {1:2,2:1,3:4,4:3}, {1:3,2:4,3:1,4:2}, {1:4,2:3,3:2,4:1}]
def _apply_v4(o, perm): return (0, perm[o[1]], perm[o[2]], perm[o[3]], perm[o[4]], 5)
_ORBITS = [[_apply_v4(o, v) for v in _V4] for o in _BCJ_ORDERS]
_ORBIT_IDX = [[_IDX_OF[o] for o in orb] for orb in _ORBITS]
_CHARS = [(1,1,1,1), (1,1,-1,-1), (1,-1,1,-1), (1,-1,-1,1)]
_M_BLOCKS = [[[sum(ch_v[a]*ch_v[b]*(int(_C24[_ORBIT_IDX[i][a]][_ORBIT_IDX[j][b]])//432) for a in range(4) for b in range(4))//4 for j in range(6)] for i in range(6)] for ch_v in _CHARS]
_CH123_INFO = []
for _ch_idx in (1, 2, 3):
    _M_b = _M_BLOCKS[_ch_idx]
    _pair2 = [r for r in range(6) if sum(1 for c_ in range(6) if _M_b[r][c_] != 0) == 2]
    _quad4 = [r for r in range(6) if r not in _pair2]
    _a2, _b2 = _pair2
    _d19 = [r for r in _quad4 if _M_b[r][r] == 19]; _d21 = [r for r in _quad4 if _M_b[r][r] == 21]
    _r0, _r2 = _d19; _r1, _r3 = _d21
    if _M_b[_r0][_r1] != _M_b[_r2][_r3]: _r1, _r3 = _r3, _r1
    _CH123_INFO.append((_ch_idx, _a2, _b2, _r0, _r2, _r1, _r3))

def build_n6_r31(basis_idx=(1, 3, 4, 5), ldl_perm=(3, 0, 2, 1), k_elim=4,
                 trans_perm=(2, 3, 4), col_perm=(0, 1, 2, 3)):
    g = SignDAG(6)
    ch = r29.SuperComplexHelper(g)
    stage_of = {}
    def op_mark(name):
        for idx in range(len(g.nodes)):
            if idx not in stage_of: stage_of[idx] = name
    def sum_tree(lst):
        if not lst: return ch.zero
        cur = list(lst)
        while len(cur) > 1:
            cur = [g.add(cur[i], cur[i+1]) if i+1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        return cur[0]

    p0_in = {i: g.inp(f'p{i+1}_0') for i in range(6)}
    p1_in = {i: g.inp(f'p{i+1}_1') for i in range(6)}
    p2_in = {i: g.inp(f'p{i+1}_2') for i in range(6)}
    p3_in = {i: g.inp(f'p{i+1}_3') for i in range(6)}
    I, Z0, Z1 = 0, 1, 5
    others = [2, 3, 4]

    # Stage 1: Kinematics in native (0, 1, 5) Mobius gauge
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

    nbZ1I = g.mul(u_mom[Z1], n_dI1)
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

    c_Z0_ka = g.add(c[Z0], c[ka])
    c_sum3 = g.add(c_Z0_ka, c[kb])
    c[k_elim] = g.neg(g.add(ch.one, c_sum3))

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
    Z_sq = {}
    norm2_cache = {}
    for k, v in ang_cache.items():
        if is_unit_ang(*k): norm2_cache[k] = ch.one
        elif k[0] == Z0 and k[1] in (2, 3, 4):
            xr2 = g.mul(v[0], v[0]); yi2 = g.mul(v[1], v[1])
            Z_sq[k[1]] = (xr2, yi2)
            norm2_cache[k] = g.add(xr2, yi2)
        else: norm2_cache[k] = ch.cnorm2(v)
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
            if norm2_cache[(i, j)] == ch.one: sij_cache[(i, j)] = cicj(i, j)
            elif i == 1 and j in (2, 3, 4):
                cn1_cache[j] = g.mul(c[j], norm2_cache[(1, j)])
                sij_cache[(1, j)] = g.mul(c[1], cn1_cache[j])
            else: sij_cache[(i, j)] = g.mul(cicj(i, j), norm2_cache[(i, j)])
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

    sand_opt_map = r29.optimize_sand_flips_r28(basis_idx)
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
            if i == I and l == Z0 and m in cZ: im_ml_cache[key] = ch.cconj(cZ[m])
            elif i == I and l == Z1 and m in cZ: im_ml_cache[key] = (g.sub(cZ[m][0], c[m]), g.neg(cZ[m][1]))
            else: im_ml_cache[key] = ch.cscale(ch.cmul(ang(i, m), ch.cconj(ang(m, l))), c[m])
        res = im_ml_cache[key]
        return ch.cconj(res) if do_conj else res

    sand_raw_cache = {}
    def sand_raw(i, m1, m2, l):
        key = (i, m1, m2, l)
        if key not in sand_raw_cache:
            if i == I and l == Z0 and {m1, m2} == {ka, kb}: sand_raw_cache[key] = ch.cconj(cZ_ab)
            elif i == I and l == Z1 and {m1, m2} == {Z0, ka}: sand_raw_cache[key] = (g.sub(cZ[ka][0], c_Z0_ka), g.neg(cZ[ka][1]))
            else: sand_raw_cache[key] = ch.cadd(im_ml(i, m1, l), im_ml(i, m2, l))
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
    op_mark('kinematics_base')

    # Stage 2: MHV (inf-anchored at I=0 + single-square |T|^2/prod9 + Z_sq reuse)
    two = g.const(Fraction(2))
    lc60_terms = []
    fin_verts = [1, 2, 3, 4, 5]
    for v in fin_verts:
        rem = [x for x in fin_verts if x != v]
        p2 = {}
        for ia in range(4):
            for ib in range(ia + 1, 4):
                a, b = rem[ia], rem[ib]
                p2[(a, b)] = g.mul(inv_n2(a, b), g.add(inv_n2(v, a), inv_n2(v, b)))
        o0, o1, o2, o3 = rem
        for (a, b), (c_, d) in [((o0, o1), (o2, o3)), ((o0, o2), (o1, o3)), ((o0, o3), (o1, o2))]:
            lc60_terms.append(g.mul(p2[(a, b)], p2[(c_, d)]))
    val_T1 = sum_tree(lc60_terms)

    Z2 = Z[2]; Z3 = Z[3]; Z4 = Z[4]
    Zprod = {(2, 3): ch.cmul(Z2, Z3), (2, 4): ch.cmul(Z2, Z4), (3, 4): ch.cmul(Z3, Z4)}
    Zprod[(3, 2)] = Zprod[(2, 3)]; Zprod[(4, 2)] = Zprod[(2, 4)]; Zprod[(4, 3)] = Zprod[(3, 4)]

    def p_z_fast(k):
        xr, yi = Z[k]
        xr2, yi2 = Z_sq[k]
        xm1 = ang(Z1, k)[0]
        return (g.sub(g.sub(xr2, yi2), xr), g.mul(yi, g.add(xr, xm1)))

    y2, y3, y4 = Z2[1], Z3[1], Z4[1]
    y34, y24, y23 = g.mul(y3, y4), g.mul(y2, y4), g.mul(y2, y3)
    p_z2 = p_z_fast(2); p_z3 = p_z_fast(3); p_z4 = p_z_fast(4)
    t_slc = ch.cadd(
        ch.cmul(p_z2, ch.cscale(ang(4, 3), y34)),
        ch.cadd(ch.cmul(p_z3, ch.cscale(ang(2, 4), y24)),
                ch.cmul(p_z4, ch.cscale(ang(3, 2), y23)))
    )
    inv_prod9 = inv_n2(1, 2)
    for ij in [(1,3),(1,4),(2,5),(3,5),(4,5),(2,3),(2,4),(3,4)]:
        inv_prod9 = g.mul(inv_prod9, inv_n2(*ij))
    val_G = g.mul(g.const(Fraction(64, 3)), g.mul(ch.cnorm2(t_slc), inv_prod9))
    mhv_C = g.add(val_T1, val_G)
    s4_terms = [c4_pair(i, j) if is_unit_ang(i, j) else (lambda s2: g.mul(s2, s2))(g.mul(sij(i, j), sij(i, j)))
                for i in range(6) for j in range(i+1, 6)]
    sum_s4 = sum_tree(s4_terms)
    S_mhv = g.mul(g.const(Fraction(2592)), g.mul(sum_s4, mhv_C))
    op_mark('after_MHV')

    # Stage 3: V_invV
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    other_idx = [i for i in range(6) if i not in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})
    V_basis_map = {}; inv_V_list = []
    for a, b, c_ in basis_perms:
        s01ab = sand_val(0, 1, a, b)
        za_zc5 = ch.cconj(ch.csub(Z[a], Zprod[(a, c_)]))
        v_b = ch.cmul(za_zc5, s01ab)
        V_basis_map[(a, b, c_)] = v_b
        inv_V_list.append(ch.cinv(v_b))
    op_mark('nmhv_V_invV')

    # Stage 3a: Rmat4
    cyclic234 = {(2, 3, 4), (3, 4, 2), (4, 2, 3)}
    s01 = sij(0, 1); four = g.const(Fraction(4))
    four_s01 = g.mul(four, s01); neg_four_s01 = g.neg(four_s01)
    one_p_c1 = g.add(ch.one, c[1]); c0_p_1 = g.add(c[0], ch.one); c0_p_2 = g.add(c0_p_1, ch.one)
    cyc_pair = {}; AZ = {}; sv_map = {}; ang_sv_neg = {}; ang_u0c = {}; inv_4s01_s234 = {}
    for r in (2, 3, 4):
        rem = [x for x in (2, 3, 4) if x != r]
        r1, r2 = (rem[0], rem[1]) if (r, rem[0], rem[1]) in cyclic234 else (rem[1], rem[0])
        cyc_pair[r] = (r1, r2); ang_r = ang(r1, r2)
        AZ[r] = ch.csub(Zprod[(r, r2)], Zprod[(r, r1)])
        sv_map[r] = (g.sub(Z[r][0], c0_p_1), Z[r][1])
        if r != 4:
            ang_sv_neg[r] = (g.sub(g.mul(c0_p_1, ang_r[0]), AZ[r][0]), g.sub(g.mul(c0_p_1, ang_r[1]), AZ[r][1]))
            ang_u0c[r] = (g.add(g.mul(c[0], ang_r[0]), g.mul(c[1], AZ[r][0])), g.add(g.mul(c[0], ang_r[1]), g.mul(c[1], AZ[r][1])))
        inv_4s01_s234[r] = g.div(ch.one, g.mul(four_s01, sij(r1, r2)))
    ang_sv_neg[4] = ch.cneg(ch.cadd(ang_sv_neg[2], ang_sv_neg[3]))
    ang_u0c[4] = ch.cneg(ch.cadd(ang_u0c[2], ang_u0c[3]))

    Q_B = {}; z1_cache = {}
    for c_ in used_c:
        w_B = (g.sub(g.sub(g.mul(c0_p_2, Z[c_][0]), c0_p_1), norm2(1, c_)), g.neg(g.mul(c[0], Z[c_][1])))
        w_B2 = ch.csq(w_B)
        r_B = g.div(g.mul(neg_four_s01, cicj(1, c_)), g.mul(s3(c_, 5, 0), norm2(c_, 5)))
        q1 = ch.cscale(w_B2, r_B)
        z1 = ch.cscale(ang_sv_neg[c_], g.mul(c[1], inv_4s01_s234[c_]))
        z1_cache[c_] = z1; q0 = ch.cneg(ch.cmul(q1, z1))
        Q_B[c_] = (q0, q1)
    Q_C = {}; z3_cache = {}
    for a in used_a:
        w_C = (g.add(g.mul(c[0], cZ[a][0]), sij(1, a)), g.neg(g.mul(c[0], cZ[a][1])))
        w_C2 = ch.csq(w_C)
        r_C = g.div(four_s01, g.mul(s3(0, 1, a), cn1_cache[a]))
        q1 = ch.cscale(w_C2, r_C)
        z3_neg = ch.cscale(ang_u0c[a], inv_4s01_s234[a])
        z3_cache[a] = ch.cneg(z3_neg); q0 = ch.cmul(q1, z3_neg)
        Q_C[a] = (q0, q1)
    Rmat4 = [[None]*4 for _ in range(4)]
    for oi, (a, b, c_) in enumerate(basis_perms):
        q0B, q1B = Q_B[c_]; q0C, q1C = Q_C[a]
        if (c_, a, b) not in cyclic234: q0B, q1B = ch.cneg(q0B), ch.cneg(q1B)
        if (a, b, c_) not in cyclic234: q0C, q1C = ch.cneg(q0C), ch.cneg(q1C)
        S0 = ch.cadd(q0B, q0C); S1 = ch.cadd(q1B, q1C); iV = inv_V_list[oi]
        c0 = ch.cmul(S0, iV); c1 = ch.cmul(S1, iV)
        Rmat4[oi] = [c0[0], c0[1], c1[0], c1[1]]
    op_mark('nmhv_Rmat4')

    # Stage 3b: T_R
    sL = s3(0, 1, 5); sL_2 = g.mul(sL, sL); sL_4 = g.mul(sL_2, sL_2); sL_8 = g.mul(sL_4, sL_4)
    M400 = M040 = M004 = M220 = M202 = M022 = None
    M310 = M130 = M301 = M031 = M103 = M013 = None
    M211 = M121 = M112 = None
    def add_acc(acc, val): return val if acc is None else g.add(acc, val)
    two_1pc1 = g.mul(two, one_p_c1); one_p_c1_2 = g.mul(one_p_c1, one_p_c1); two_s01 = g.mul(two, s01)
    M004 = sL_8; ab_m1_map = {}
    for m1, m2 in itertools.combinations(range(5), 2):
        if (m1, m2) == (0, 1): continue
        if m1 == 0:
            r = m2; r1, r2 = cyc_pair[r]; a_h, b_h = ang_sv_neg[r]
            z = g.sub(g.mul(c[0], sij(r1, r2)), g.mul(cicj(1, r), ch.cnorm2(sv_map[r])))
        elif m1 == 1:
            r = m2; r1, r2 = cyc_pair[r]
            if r != 4:
                ang_r = ang(r1, r2)
                a_h = g.sub(g.mul(one_p_c1, AZ[r][0]), ang_r[0]); b_h = g.sub(g.mul(one_p_c1, AZ[r][1]), ang_r[1])
            else: a_h, b_h = ch.cneg(ch.cadd(ab_m1_map[2], ab_m1_map[3]))
            ab_m1_map[r] = (a_h, b_h)
            cr_nw1 = g.add(g.sub(c[r], g.mul(two_1pc1, cZ[r][0])), g.mul(one_p_c1_2, cn1_cache[r]))
            z = g.sub(g.mul(c[1], sij(r1, r2)), g.mul(c[0], cr_nw1))
        else:
            r0 = [x for x in (2, 3, 4) if x not in (m1, m2)][0]; r1, r2 = cyc_pair[r0]; a_h, b_h = ang_u0c[r0]
            cr_nu0 = g.add(g.add(g.mul(c[0], sij(0, r0)), g.mul(two_s01, cZ[r0][0])), g.mul(c2[1], cn1_cache[r0]))
            z = g.sub(cr_nu0, g.mul(s01, sij(r1, r2)))
        aa = g.mul(a_h, a_h); bb = g.mul(b_h, b_h); zz = g.mul(z, z)
        ab = g.mul(a_h, b_h); az = g.mul(a_h, z); bz = g.mul(b_h, z)
        M400 = add_acc(M400, g.mul(aa, aa)); M220 = add_acc(M220, g.mul(aa, bb)); M202 = add_acc(M202, g.mul(aa, zz))
        M310 = add_acc(M310, g.mul(aa, ab)); M301 = add_acc(M301, g.mul(aa, az)); M211 = add_acc(M211, g.mul(aa, bz))
        M040 = add_acc(M040, g.mul(bb, bb)); M022 = add_acc(M022, g.mul(bb, zz))
        M130 = add_acc(M130, g.mul(bb, ab)); M121 = add_acc(M121, g.mul(bb, az)); M031 = add_acc(M031, g.mul(bb, bz))
        M004 = add_acc(M004, g.mul(zz, zz))
        M112 = add_acc(M112, g.mul(zz, ab)); M103 = add_acc(M103, g.mul(zz, az)); M013 = add_acc(M013, g.mul(zz, bz))

    gam_bar = g.mul(c234, s01); g2 = g.mul(two, gam_bar); g4 = g.mul(two, g2); g2_4 = g.mul(g2, g2)
    A2B2_z2 = g.add(M202, M022); A4_B4 = g.add(M400, M040); A4_m_B4 = g.sub(M400, M040)
    AB_sum = g.add(M310, M130); AB_dif = g.sub(M310, M130); two_M220 = g.mul(two, M220)
    t00_base = g.add(M004, g.mul(g4, A2B2_z2)); m301_121 = g.add(M301, M121); m031_211 = g.add(M031, M211)
    g4_AB_sum = g.mul(g4, AB_sum)
    TR = [[None]*5 for _ in range(5)]
    TR[0][0] = g.add(t00_base, g.mul(g2_4, g.sub(A4_B4, two_M220)))
    TR[1][1] = g.add(t00_base, g.mul(four, g.mul(g2_4, M220)))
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
    TR[2][4] = m301_121; TR[3][4] = m031_211; TR[4][4] = g.add(A4_B4, two_M220)
    for a in range(5):
        for b in range(a+1, 5): TR[b][a] = TR[a][b]
    op_mark('nmhv_TR')

    # Stage 3c: null_e
    r0_t, r1_t, r2_t = trans_perm
    r1_0, r2_0 = cyc_pair[r0_t]; r1_1, r2_1 = cyc_pair[r1_t]; r1_2, r2_2 = cyc_pair[r2_t]
    u1 = ch.cconj(ang(r1_0, r2_0)); u2 = ch.cneg(ch.cconj(ang(r1_1, r2_1))); u3 = ch.cneg(ch.cconj(ang(r1_2, r2_2)))
    K0 = ch.cmul(ch.cmul(u1, u2), u3)
    z1 = z1_cache[r0_t] if r0_t in z1_cache else ch.cscale(ang_sv_neg[r0_t], g.mul(c[1], inv_4s01_s234[r0_t]))
    z2 = ch.cscale(ab_m1_map[r1_t], g.mul(c[0], inv_4s01_s234[r1_t]))
    z3 = z3_cache[r2_t] if r2_t in z3_cache else ch.cneg(ch.cscale(ang_u0c[r2_t], inv_4s01_s234[r2_t]))
    z1_p_z2 = ch.cadd(z1, z2); z12 = ch.cmul(z1, z2)
    e1_s = ch.cadd(z1_p_z2, z3); e2_s = ch.cadd(z12, ch.cmul(z1_p_z2, z3)); e3_s = ch.cmul(z12, z3)
    k2_im_r = g.add(g.mul(K0[0], e2_s[1]), g.mul(K0[1], e2_s[0]))
    inv_k2 = g.div(g.const(Fraction(-3, 8)), k2_im_r)
    K0_s = ch.cscale(K0, inv_k2); k1_s = ch.cmul(K0_s, e1_s); k3_s = ch.cmul(K0_s, e3_s)
    g16 = g.mul(four, g4)
    h1_s = ch.cadd(k1_s, ch.cscale(ch.cconj(k3_s), g16))
    e_tilde = [K0_s[1], K0_s[0], h1_s[1], h1_s[0]]
    op_mark('nmhv_null_e')

    # T_4
    half_T44 = g.mul(g.const(Fraction(1, 2)), TR[4][4])
    g_vec = [g.add(TR[i][4], g.mul(half_T44, e_tilde[i])) for i in range(4)]
    T4 = [[None]*4 for _ in range(4)]
    for i in range(4):
        T4[i][i] = g.add(TR[i][i], g.mul(two, g.mul(e_tilde[i], g_vec[i])))
        for j in range(i+1, 4):
            T4[i][j] = T4[j][i] = g.add(TR[i][j], g.add(g.mul(e_tilde[i], g_vec[j]), g.mul(g_vec[i], e_tilde[j])))
    op_mark('nmhv_T4')

    # Stage 3d: H_4 Bypass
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
                V[i][j] = s; L[i][j] = g.mul(s, inv_Dj)
        return L, D
    Rp = [[Rmat4[pi[i]][col_perm[j]] for j in range(4)] for i in range(4)]
    T4p = [[T4[col_perm[i]][col_perm[j]] for j in range(4)] for i in range(4)]
    LR = [[ch.zero]*4 for _ in range(4)]; UR = [[ch.zero]*4 for _ in range(4)]
    for i in range(4):
        LR[i][i] = ch.one
        for j in range(i, 4):
            s = Rp[i][j]
            for k in range(i): s = g.sub(s, g.mul(LR[i][k], UR[k][j]))
            UR[i][j] = s
        if i < 3:
            inv_Uii = g.div(ch.one, UR[i][i])
            for j in range(i+1, 4):
                s = Rp[j][i]
                for k in range(i): s = g.sub(s, g.mul(LR[j][k], UR[k][i]))
                LR[j][i] = g.mul(s, inv_Uii)
    M4 = [[None]*4 for _ in range(4)]; W = [[None]*4 for _ in range(4)]
    for i in range(4):
        for j in range(i, 4): W[i][j] = sum_tree([g.mul(UR[i][k], T4p[k][j]) for k in range(i, 4)])
    for i in range(4):
        for j in range(i, 4): M4[i][j] = M4[j][i] = sum_tree([g.mul(W[i][k], UR[j][k]) for k in range(j, 4)])
    L2, DP = ldl_4x4(M4, (0, 1, 2, 3))
    LP = [[ch.zero]*4 for _ in range(4)]
    for i in range(4):
        LP[i][i] = ch.one
        for j in range(i):
            acc = g.add(LR[i][j], L2[i][j])
            for k in range(j+1, i): acc = g.add(acc, g.mul(LR[i][k], L2[k][j]))
            LP[i][j] = acc
    op_mark('nmhv_H4_bypass')

    # Stage 4: M64 + LP + B4
    v_klt = []
    for a, b, c_ in ALL_PERMS:
        if (a, b, c_) in V_basis_map: v = V_basis_map[(a, b, c_)]
        else:
            s01ab = sand_val(0, 1, a, b)
            za_zc5 = ch.cconj(ch.csub(Z[a], Zprod[(a, c_)]))
            v = ch.cmul(za_zc5, s01ab)
        v_klt.append(v)
    r = [x[0] for x in v_klt]; m = [x[1] for x in v_klt]
    o0, o1 = other_idx[0], other_idx[1]
    det_klt = g.sub(g.mul(r[o0], m[o1]), g.mul(r[o1], m[o0])); inv_det_klt = g.div(ch.one, det_klt)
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
    op_mark('after_M64_LP')

    def lincomb_rows(terms):
        acc = {}
        for w, rd in terms:
            for col, val in rd.items():
                prod = g.mul(w, val)
                acc[col] = g.add(acc[col], prod) if col in acc else prod
        return acc
    for c_ in (2, 3, 4):
        rem = [x for x in (2, 3, 4) if x != c_]
        s0c = sij(0, c_); r_c1 = g.div(sij(1, c_), s0c); w1 = g.neg(g.add(ch.one, r_c1)); w3 = g.div(sij(5, c_), s0c)
        for a, b in ((rem[0], rem[1]), (rem[1], rem[0])):
            w2 = g.sub(w1, g.div(sij(a, c_), s0c))
            B_rows[(0, c_, 1, a, b, 5)] = lincomb_rows([(w1, B_rows[(0, 1, c_, a, b, 5)]), (w2, B_rows[(0, 1, a, c_, b, 5)]), (w3, B_rows[(0, 1, a, b, c_, 5)])])
    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.add(ch.one, g.div(sij(a, c_), sij(a, 5))); wb1_s = g.add(ch.one, g.div(sij(b, c_), sij(b, 5)))
        r1 = lincomb_rows([(wa1_s, B_rows[(0, b, 1, a, c_, 5)]), (ch.one, B_rows[(0, b, 1, c_, a, 5)])])
        r2 = lincomb_rows([(wb1_s, B_rows[(0, a, 1, b, c_, 5)]), (ch.one, B_rows[(0, a, 1, c_, b, 5)])])
        det = g.neg(g.mul(sij(a, b), g.add(sa0_ab, sij(b, 0)))); inv_det = g.div(ch.one, det)
        inv_det_a = g.mul(sij(a, 5), inv_det); inv_det_b = g.mul(sij(b, 5), inv_det)
        x1 = g.mul(sij(b, 0), inv_det_a); x2 = g.neg(g.mul(sa0_ab, inv_det_b))
        y1 = g.neg(g.mul(sb0_ab, inv_det_a)); y2 = g.mul(sij(a, 0), inv_det_b)
        B_rows[(0, a, b, 1, c_, 5)] = lincomb_rows([(x1, r1), (x2, r2)])
        B_rows[(0, b, a, 1, c_, 5)] = lincomb_rows([(y1, r1), (y2, r2)])
    w0_s3 = c[0]; s1x_s3 = {x: cn1_cache[x] for x in (2, 3, 4)}
    w1_a = {a: g.add(w0_s3, s1x_s3[a]) for a in (2, 3, 4)}
    w2_c = {c_: g.neg(g.add(ch.one, s1x_s3[c_])) for c_ in (2, 3, 4)}
    for a, b, c_ in ALL_PERMS:
        B_rows[(0, a, b, c_, 1, 5)] = lincomb_rows([(w0_s3, B_rows[(0, 1, a, b, c_, 5)]), (w1_a[a], B_rows[(0, a, 1, b, c_, 5)]), (w2_c[c_], B_rows[(0, a, b, 1, c_, 5)])])
    op_mark('after_B4')

    # Stage 5: Maverick g4_diag (V4 butterfly + 10 distinct non-1 weights)
    def gscale(fr, x): return g.mul(g.const(fr), x)
    W_v4 = [[[None]*4 for _ in range(6)] for _ in range(4)]
    for i in range(6):
        for k in range(4):
            v0, v1, v2, v3 = [B_rows[_ORBITS[i][a]].get(k, ch.zero) for a in range(4)]
            s01, d01 = g.add(v0, v1), g.sub(v0, v1)
            s23, d23 = g.add(v2, v3), g.sub(v2, v3)
            W_v4[0][i][k] = g.add(s01, s23); W_v4[1][i][k] = g.sub(s01, s23)
            W_v4[2][i][k] = g.add(d01, d23); W_v4[3][i][k] = g.sub(d01, d23)
    rank1_by_w = {}
    def add_r1(w_frac, vec4): rank1_by_w.setdefault(w_frac, []).append(vec4)
    P_v = [[g.add(W_v4[0][r][k], W_v4[0][5-r][k]) for k in range(4)] for r in (0, 2, 1)]
    Q_v = [[g.sub(W_v4[0][r][k], W_v4[0][5-r][k]) for k in range(4)] for r in (0, 2, 1)]
    me_y0 = [g.add(P_v[0][k], g.add(gscale(Fraction(34, 47), P_v[1][k]), gscale(Fraction(44, 47), P_v[2][k]))) for k in range(4)]
    me_y1 = [g.sub(P_v[1][k], gscale(Fraction(2, 7), P_v[2][k])) for k in range(4)]
    add_r1(Fraction(47, 35), me_y0); add_r1(Fraction(65, 47), me_y1); add_r1(Fraction(25, 49), P_v[2])
    mo_y0 = [g.add(Q_v[0][k], g.add(gscale(Fraction(2, 7), Q_v[1][k]), gscale(Fraction(4, 7), Q_v[2][k]))) for k in range(4)]
    mo_y1 = [g.add(Q_v[1][k], gscale(Fraction(2, 43), Q_v[2][k])) for k in range(4)]
    add_r1(Fraction(1), mo_y0); add_r1(Fraction(43, 245), mo_y1); add_r1(Fraction(65, 301), Q_v[2])
    for ch_idx, a2, b2, r0, r2, r1, r3 in _CH123_INFO:
        sp2 = [g.add(W_v4[ch_idx][a2][k], W_v4[ch_idx][b2][k]) for k in range(4)]
        dm2 = [g.sub(W_v4[ch_idx][a2][k], W_v4[ch_idx][b2][k]) for k in range(4)]
        add_r1(Fraction(5, 7), sp2); add_r1(Fraction(1, 7), dm2)
        p0 = [g.add(W_v4[ch_idx][r0][k], W_v4[ch_idx][r2][k]) for k in range(4)]
        p1 = [g.add(W_v4[ch_idx][r1][k], W_v4[ch_idx][r3][k]) for k in range(4)]
        q0 = [g.sub(W_v4[ch_idx][r0][k], W_v4[ch_idx][r2][k]) for k in range(4)]
        q1 = [g.sub(W_v4[ch_idx][r1][k], W_v4[ch_idx][r3][k]) for k in range(4)]
        eu = [g.add(p0[k], gscale(Fraction(4, 7), p1[k])) for k in range(4)]
        ou = [g.sub(q0[k], gscale(Fraction(4, 3), q1[k])) for k in range(4)]
        add_r1(Fraction(1), eu); add_r1(Fraction(5, 49), p1); add_r1(Fraction(3, 35), ou); add_r1(Fraction(13, 21), q1)
    op_mark('after_U4')

    diag_norms = []
    for k in range(4):
        terms_k = []
        for w_fr, vecs in rank1_by_w.items():
            sq_sum = sum_tree([g.mul(v[k], v[k]) for v in vecs])
            terms_k.append(sq_sum if w_fr == 1 else gscale(w_fr, sq_sum))
        diag_norms.append(sum_tree(terms_k))
    S_nmhv_inner = sum_tree([g.mul(DP[k], diag_norms[k]) for k in range(4)])
    c234_2 = g.mul(c234, c234)
    S_nmhv = g.div(g.mul(g.mul(g.const(Fraction(3780)), c234_2), S_nmhv_inner), sL_8)
    op_mark('after_diag_norms')

    g.ret_id = g.div(g.add(S_mhv, S_nmhv), pref_denom)
    live = set(); stack = [g.ret_id]
    while stack:
        u = stack.pop()
        if u in live: continue
        live.add(u); nd = g.nodes[u]
        if nd.op not in ('inp', 'const'):
            if nd.a is not None: stack.append(nd.a)
            if nd.b is not None: stack.append(nd.b)
    counts = {}
    for u in live:
        if g.nodes[u].op in ('inp', 'const'): continue
        st = stage_of.get(u, 'final'); counts[st] = counts.get(st, 0) + 1
    return g, counts

if __name__ == '__main__':
    dag, counts = build_n6_r31()
    p = _p42_os.path.join(_P42_REPRO, 'thermo', '_tmp_r31_base.slp')
    info = dag.optimize().emit(p)
    print(f'R31 base raw_live={sum(counts.values())}, dag_opt={info["ops"]}')
    for k, v in counts.items(): print(f'  {k:20s}: {v}')
    res = vp.verify_file(p, n=6, points=5, primes=1, seed=42, crosscheck=False)
    print('verify:', res['valid'], 'ops:', res.get('op_count'))
    # Sweep basis_idx (with |used_c|==2) and ldl_perm and k_elim!
    best = (sum(counts.values()), (1,3,4,5), (3,0,2,1), 4, (2,3,4))
    for bidx in itertools.combinations(range(6), 4):
        bp = [ALL_PERMS[i] for i in bidx]
        uc = {p[2] for p in bp}; ua = {p[0] for p in bp}
        if len(uc) != 2: continue
        tp = next(perm for perm in itertools.permutations((2,3,4)) if perm[0] in uc and perm[2] in ua)
        for lp in itertools.permutations(range(4)):
            d, c = build_n6_r31(basis_idx=bidx, ldl_perm=lp, k_elim=4, trans_perm=tp)
            tot = sum(c.values())
            if tot < best[0]: best = (tot, bidx, lp, 4, tp)
    print('Best (bidx, ldl_perm, k_elim, trans_perm):', best)
