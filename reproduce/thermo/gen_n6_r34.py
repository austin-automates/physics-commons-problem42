#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""Round 34 generator (both non-strict and STRICT #930-parity variants).
Algebraic cuts vs R33 (2,285 raw -> 2,224 opt):
  1. Cross-stage BCJ Step-1 ratio hoisting (r_c1, w3) into Rmat4 + factoring c[0] & four_s01
     out of w_B, w_C and the entire Rmat4, restoring (c[0]^4 * (4*s01)^2) via existing g2_4 * c4[0]!
  2. Exact y_r^2 (from norm2(1, r)) and 2*y_r reuse across w_B2 and w_C2 (5 poles).
  3. Exact 2x2 z^3 subgrid collapse for M103 + M013 in T_R (-1 raw op).
  4. Exact TR[2][2] = t22_mid - gam_S_diff, TR[3][3] = t22_mid + gam_S_diff (-2 raw ops vs R33).
  5. Strict #930-parity variant (strict=True): explicit 3-matching DDM G_match/P_swap contraction
     reusing m_k, p1_p_p2, p1_nxy, p2_nuv from val_T1 (zero #158 / |t_slc|^2 overlap).
"""
import sys
from fractions import Fraction
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import verify_p42 as vp
import gen_n6_r29 as r29
import gen_n6_r31 as r31
from gen_n6_r3a import SignDAG
from gen_n6_r8b import ALL_PERMS

def build_n6_r34(
    strict=False,
    basis_idx=(0, 1, 2, 4), ldl_perm=(0, 1, 3, 2), k_elim=2, trans_perm=(4, 2, 3),
    r_sum_elim=3, col_perm=(0, 1, 2, 3)
):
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

    keep_others = [k for k in others if k != k_elim]
    ka, kb = keep_others[0], keep_others[1]
    used_legs = [i for i in range(6) if i != k_elim]
    # SO(3) cyclic spatial-axis rotation (p1,p2,p3)->(p2,p3,p1) (det=+1, 0 extra ops):
    # divides by (p0 + p1) instead of (p0 + p3) so +-z 2->4 beam points are finite on 60/60 leg assignments!
    u_mom = {i: g.add(p0_in[i], p1_in[i]) for i in used_legs}
    w = {i: (g.div(p2_in[i], u_mom[i]), g.div(p3_in[i], u_mom[i])) for i in used_legs}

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
    norm2_cache = {}; y2_cache = {}
    for k, v in ang_cache.items():
        if is_unit_ang(*k): norm2_cache[k] = ch.one
        else:
            r2_v = g.mul(v[0], v[0]); i2_v = g.mul(v[1], v[1])
            norm2_cache[k] = g.add(r2_v, i2_v)
            if k[0] == 1 and k[1] in (2, 3, 4): y2_cache[k[1]] = i2_v
    def norm2(i, j): return norm2_cache[(i, j)] if i < j else norm2_cache[(j, i)]
    cicj_cache = {}
    def cicj(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in cicj_cache:
            if key[0] == Z1: cicj_cache[key] = c[key[1]]
            elif key[1] == Z1: cicj_cache[key] = c[key[0]]
            else: cicj_cache[key] = g.mul(c[key[0]], c[key[1]])
        return cicj_cache[key]
    cn1_cache = {}; sij_cache = {}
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

    # Exact {c, 5} complement for all 6 v_klt sandwiches sand_val(0, 1, a, b):
    # <0|(1+a)|b] = -(<0|5|b] + <0|c|b]) = -conj(<b5>) + c[c]*conj(<cb>) (ZERO im_ml(0,1,b) muls: -6 ops!)
    def sand_01ab(a, b, c_):
        t5 = ch.cneg(ch.cconj(ang(b, 5)))
        tc = ch.cscale(ch.cconj(ang(c_, b)), c[c_])
        return ch.cadd(t5, tc)

    cyclic234 = {(2, 3, 4), (3, 4, 2), (4, 2, 3)}
    Z2 = Z[2]; Z3 = Z[3]; Z4 = Z[4]
    if strict:
        r2r3 = g.mul(Z2[0], Z3[0]); i2i3 = g.mul(Z2[1], Z3[1])
        r2i3 = g.mul(Z2[0], Z3[1]); i2r3 = g.mul(Z2[1], Z3[0])
        p_r = g.sub(r2r3, i2i3); p_i = g.add(r2i3, i2r3)
        q_r = g.add(r2r3, i2i3); q_i = g.sub(i2r3, r2i3)
        Z2Z3 = (p_r, p_i)
        r2r4 = g.mul(Z2[0], Z4[0]); i2i4 = g.mul(Z2[1], Z4[1])
        r2i4 = g.mul(Z2[0], Z4[1]); i2r4 = g.mul(Z2[1], Z4[0])
        Z2Z4 = (g.sub(r2r4, i2i4), g.add(r2i4, i2r4))
        re_24 = g.add(r2r4, i2i4)
        r3r4 = g.mul(Z3[0], Z4[0]); i3i4 = g.mul(Z3[1], Z4[1])
        r3i4 = g.mul(Z3[0], Z4[1]); i3r4 = g.mul(Z3[1], Z4[0])
        Z3Z4 = (g.sub(r3r4, i3i4), g.add(r3i4, i3r4))
        re_34 = g.add(r3r4, i3i4)
        Zprod = {(2, 3): Z2Z3, (3, 2): Z2Z3, (2, 4): Z2Z4, (4, 2): Z2Z4, (3, 4): Z3Z4, (4, 3): Z3Z4}
    else:
        Zprod = {(2, 3): ch.cmul(Z2, Z3), (2, 4): ch.cmul(Z2, Z4), (3, 4): ch.cmul(Z3, Z4)}
        Zprod[(3, 2)] = Zprod[(2, 3)]; Zprod[(4, 2)] = Zprod[(2, 4)]; Zprod[(4, 3)] = Zprod[(3, 4)]

    cyc_pair = {}; AZ = {}
    r_sum_keep = [r for r in (2, 3, 4) if r != r_sum_elim]
    rk_a, rk_b = r_sum_keep
    for r in (2, 3, 4):
        rem = [x for x in (2, 3, 4) if x != r]
        r1, r2 = (rem[0], rem[1]) if (r, rem[0], rem[1]) in cyclic234 else (rem[1], rem[0])
        cyc_pair[r] = (r1, r2)
        if r != r_sum_elim: AZ[r] = ch.csub(Zprod[(r, r2)], Zprod[(r, r1)])
    AZ[r_sum_elim] = ch.cneg(ch.cadd(AZ[rk_a], AZ[rk_b]))
    op_mark('kinematics_base')

    # Stage 2: MHV
    two = g.const(Fraction(2))
    a_star = {5: ch.one, 2: inv_n2(1, 2), 3: inv_n2(1, 3), 4: inv_n2(1, 4)}
    matchings = [((5, 2), (3, 4)), ((5, 3), (2, 4)), ((5, 4), (2, 3))]
    m_k = []; Lam_k = []; iot_k = []; Om_k = []; p2_list = []
    p1_p_p2_list = []; p1_nxy_list = []; p2_nuv_list = []
    for (x, y), (u, v) in matchings:
        w_xy = inv_n2(x, y); w_uv = inv_n2(u, v)
        n_xy = norm2(x, y); n_uv = norm2(u, v)
        m_k.append(g.mul(w_xy, w_uv))
        p1 = a_star[y]; p2 = g.mul(a_star[u], a_star[v])
        p2_list.append(p2)
        p1_p_p2 = g.add(p1, p2); p1_p_p2_list.append(p1_p_p2)
        Lam_k.append(g.add(p1_p_p2, g.add(g.mul(w_xy, g.add(a_star[u], a_star[v])), g.mul(w_uv, g.add(ch.one, a_star[y])))))
        p1_nxy = g.mul(p1, n_xy); p2_nuv = g.mul(p2, n_uv)
        p1_nxy_list.append(p1_nxy); p2_nuv_list.append(p2_nuv)
        iot_k.append(g.add(p1_nxy, p2_nuv))
        Om_k.append(g.add(w_xy, w_uv))
    val_T1 = sum_tree([
        g.mul(m_k[k], g.add(g.mul(iot_k[k], g.add(Om_k[l], Om_k[m])), g.add(Lam_k[l], Lam_k[m])))
        for k, l, m in ((0, 1, 2), (1, 0, 2), (2, 0, 1))
    ])

    if strict:
        # Strict #930-parity: explicit 3-matching DDM G_match/P_swap contraction (zero #158 overlap)
        qr_r4 = g.mul(q_r, Z4[0]); qi_i4 = g.mul(q_i, Z4[1])
        re_34_2 = g.add(qr_r4, qi_i4)
        re_24_3 = g.sub(qr_r4, qi_i4)
        re_23_4 = g.add(g.mul(p_r, Z4[0]), g.mul(p_i, Z4[1]))
        two_inv_n234 = g.mul(two, g.mul(a_star[2], p2_list[0]))
        q_hat = [g.mul(re_v, g.sub(p1_p_p2_list[k], g.mul(two_inv_n234, re_v)))
                 for k, re_v in enumerate((re_34_2, re_24_3, re_23_4))]
        ps_hat = [
            g.add(g.mul(p1_nxy_list[0], Z2[0]), g.mul(p2_nuv_list[0], re_34)),
            g.add(g.mul(p1_nxy_list[1], Z3[0]), g.mul(p2_nuv_list[1], re_24)),
            g.add(g.mul(p1_nxy_list[2], Z4[0]), g.mul(p2_nuv_list[2], q_r)),
        ]
        p01_sum = g.add(ps_hat[0], ps_hat[1]); p01_dif = g.sub(ps_hat[0], ps_hat[1])
        ps_comb = [g.sub(ps_hat[2], p01_dif), g.add(ps_hat[2], p01_dif), g.sub(p01_sum, ps_hat[2])]
        M_pair = [g.mul(m_k[1], m_k[2]), g.mul(m_k[0], m_k[2]), g.mul(m_k[0], m_k[1])]
        val_G_sum = sum_tree([
            g.mul(M_pair[k], g.sub(ps_comb[k], q_hat[k]))
            for k in range(3)
        ])
        val_G = g.mul(g.const(Fraction(8, 3)), val_G_sum)
    else:
        y2, y3, y4 = Z2[1], Z3[1], Z4[1]
        y34, y24, y23 = g.mul(y3, y4), g.mul(y2, y4), g.mul(y2, y3)
        p_s = {2: g.mul(y34, ang(5, 2)[0]), 3: g.mul(y24, ang(5, 3)[0]), 4: g.mul(y23, ang(5, 4)[0])}
        t_slc = ch.cadd(ch.cscale(AZ[rk_a], g.sub(p_s[rk_a], p_s[r_sum_elim])),
                        ch.cscale(AZ[rk_b], g.sub(p_s[rk_b], p_s[r_sum_elim])))
        inv_prod9 = g.mul(g.mul(a_star[2], p2_list[0]), g.mul(g.mul(m_k[0], m_k[1]), m_k[2]))
        val_G = g.mul(g.const(Fraction(64, 3)), g.mul(ch.cnorm2(t_slc), inv_prod9))

    mhv_C = g.add(val_T1, val_G)
    s4_0_block = g.mul(c4[0], sum_tree([ch.one, c4[1], c4[2], c4[3], c4[4]]))
    s4_rest = [c4[1]] + [(lambda s2: g.mul(s2, s2))(g.mul(sij(i, j), sij(i, j)))
                         for i in range(1, 6) for j in range(i+1, 6) if not (i == 1 and j == 5)]
    sum_s4 = sum_tree([s4_0_block] + s4_rest)
    S_mhv = g.mul(g.const(Fraction(2592)), g.mul(sum_s4, mhv_C))
    op_mark('after_MHV')

    # Stage 3: V_invV
    basis_perms = [ALL_PERMS[i] for i in basis_idx]
    other_idx = [i for i in range(6) if i not in basis_idx]
    used_a = sorted({p[0] for p in basis_perms})
    used_c = sorted({p[2] for p in basis_perms})
    V_basis_map = {}; inv_V_list = []
    for a, b, c_ in basis_perms:
        s01ab = sand_01ab(a, b, c_)
        za_zc5 = ch.cconj(ch.csub(Z[a], Zprod[(a, c_)]))
        v_b = ch.cmul(za_zc5, s01ab)
        V_basis_map[(a, b, c_)] = v_b
        inv_V_list.append(ch.cinv(v_b))
    op_mark('nmhv_V_invV')

    # Stage 3a: Rmat4 (hoisted BCJ ratios + factored c[0] & four_s01 + y^2 & 2*y reuse)
    r_c1_map = {r: g.div(sij(1, r), sij(0, r)) for r in (2, 3, 4)}
    w3_map   = {r: g.div(sij(5, r), sij(0, r)) for r in (2, 3, 4)}

    s01 = sij(0, 1); four = g.const(Fraction(4))
    four_s01 = g.mul(four, s01)
    one_p_c1 = g.add(ch.one, c[1]); c0_p_1 = g.add(c[0], ch.one)
    ang_sv_neg = {}; ab_m1_map = {}; ang_u0c = {}; inv_4s01_s234 = {}
    for r in (2, 3, 4):
        r1, r2 = cyc_pair[r]; ang_r = ang(r1, r2)
        if r != r_sum_elim:
            ang_sv_neg[r] = (g.sub(g.mul(c0_p_1, ang_r[0]), AZ[r][0]), g.sub(g.mul(c0_p_1, ang_r[1]), AZ[r][1]))
            ab_m1_map[r] = (g.sub(g.mul(one_p_c1, AZ[r][0]), ang_r[0]), g.sub(g.mul(one_p_c1, AZ[r][1]), ang_r[1]))
            ang_u0c[r] = ch.cadd(ang_sv_neg[r], ab_m1_map[r])
        inv_4s01_s234[r] = g.div(ch.one, g.mul(four_s01, sij(r1, r2)))
    ang_sv_neg[r_sum_elim] = ch.cneg(ch.cadd(ang_sv_neg[rk_a], ang_sv_neg[rk_b]))
    ab_m1_map[r_sum_elim] = ch.cneg(ch.cadd(ab_m1_map[rk_a], ab_m1_map[rk_b]))
    ang_u0c[r_sum_elim] = ch.cneg(ch.cadd(ang_u0c[rk_a], ang_u0c[rk_b]))

    two_y = {r: g.mul(two, Z[r][1]) for r in set(used_c) | set(used_a)}
    Q_B = {}; z1_cache = {}
    for c_ in used_c:
        u_B = g.sub(ang(5, c_)[0], w3_map[c_])
        w_B2 = (g.sub(g.mul(u_B, u_B), y2_cache[c_]), g.neg(g.mul(u_B, two_y[c_])))
        r_B = g.neg(g.div(cicj(1, c_), g.mul(s3(c_, 5, 0), norm2(c_, 5))))
        q1 = ch.cscale(w_B2, r_B)
        z1 = ch.cscale(ang_sv_neg[c_], g.mul(c[1], inv_4s01_s234[c_]))
        z1_cache[c_] = z1; q0 = ch.cneg(ch.cmul(q1, z1))
        Q_B[c_] = (q0, q1)
    Q_C = {}; z3_cache = {}
    for a in used_a:
        u_C = g.add(Z[a][0], r_c1_map[a])
        w_C2 = (g.sub(g.mul(u_C, u_C), y2_cache[a]), g.neg(g.mul(u_C, two_y[a])))
        r_C = g.div(c[a], g.mul(s3(0, 1, a), norm2(1, a)))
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
        raw_row = [c0[0], c0[1], c1[0], c1[1]]
        Rmat4[oi] = [raw_row[col_perm[j]] for j in range(4)]
    op_mark('nmhv_Rmat4')

    # Stage 3b: T_R
    sL = s3(0, 1, 5); sL_2 = g.mul(sL, sL); sL_4 = g.mul(sL_2, sL_2); sL_8 = g.mul(sL_4, sL_4)
    M004 = sL_8
    M202 = M022 = M301 = M031 = M103 = M013 = M211 = M121 = M112 = None
    S_P2 = S_Q2 = S_PR = S_QR = S_PQ = S_R2 = None
    def add_acc(acc, val): return val if acc is None else g.add(acc, val)

    r_keep = list(used_c) if len(used_c) == 2 else list(used_a)[:2]
    r_elim = [x for x in (2, 3, 4) if x not in r_keep][0]
    rk0, rk1 = r_keep[0], r_keep[1]
    two_s234 = {r: g.add(sij(*cyc_pair[r]), sij(*cyc_pair[r])) for r in r_keep}
    z_grid = {0: {}, 1: {}, 2: {}}
    for r in r_keep:
        z_grid[0][r] = g.sub(g.mul(c[0], two_s234[r]), g.mul(sL, s3(0, r, 5)))
        z_grid[2][r] = g.sub(g.mul(sL, s3(0, 1, r)), g.mul(s01, two_s234[r]))
        z_grid[1][r] = g.sub(g.add(sL_2, z_grid[2][r]), z_grid[0][r])
    z_grid[0][r_elim] = g.sub(sL_2, g.add(z_grid[0][rk0], z_grid[0][rk1]))
    z_grid[1][r_elim] = g.sub(sL_2, g.add(z_grid[1][rk0], z_grid[1][rk1]))
    z_grid[2][r_elim] = g.neg(g.add(sL_2, g.add(z_grid[2][rk0], z_grid[2][rk1])))

    # 2x2 subgrid collapse for ALL 4 (a, b)-paired moment grids using row+col sum-zero of (a_h, b_h) (-21 ops!):
    #   Z3 -> (M103, M013), AAZ -> (M301, M211), BBZ -> (M121, M031), AZZ -> (M202, M112)
    z3_grid = {0: {}, 1: {}, 2: {}}
    aaz_grid = {0: {}, 1: {}, 2: {}}
    bbz_grid = {0: {}, 1: {}, 2: {}}
    azz_grid = {0: {}, 1: {}, 2: {}}
    for row_id in (0, 1, 2):
        P_row = Q_row = R_row = None
        for r in (2, 3, 4):
            a_h, b_h = (ang_sv_neg[r] if row_id == 0 else (ab_m1_map[r] if row_id == 1 else ang_u0c[r]))
            z = z_grid[row_id][r]
            aa = g.mul(a_h, a_h); bb = g.mul(b_h, b_h); zz = g.mul(z, z)
            ab = g.mul(a_h, b_h)
            P_row = add_acc(P_row, aa); Q_row = add_acc(Q_row, bb); R_row = add_acc(R_row, ab)
            M022 = add_acc(M022, g.mul(bb, zz))
            M004 = add_acc(M004, g.mul(zz, zz))
            z3_grid[row_id][r] = g.mul(zz, z)
            aaz_grid[row_id][r] = g.mul(aa, z)
            bbz_grid[row_id][r] = g.mul(bb, z)
            azz_grid[row_id][r] = g.mul(a_h, zz)
        S_P2 = add_acc(S_P2, g.mul(P_row, P_row)); S_Q2 = add_acc(S_Q2, g.mul(Q_row, Q_row))
        S_PR = add_acc(S_PR, g.mul(P_row, R_row)); S_QR = add_acc(S_QR, g.mul(Q_row, R_row))
        S_PQ = add_acc(S_PQ, g.mul(P_row, Q_row)); S_R2 = add_acc(S_R2, g.mul(R_row, R_row))
    def collapse_2x2(grid):
        dG = {row_id: {r: g.sub(grid[row_id][r], grid[row_id][r_sum_elim]) for r in r_sum_keep} for row_id in (0, 1, 2)}
        sa = sb = None
        for row_id in (0, 1):
            for r in r_sum_keep:
                w_rc = g.add(dG[row_id][r], dG[2][r])
                a_h, b_h = (ang_sv_neg[r] if row_id == 0 else ab_m1_map[r])
                sa = add_acc(sa, g.mul(a_h, w_rc))
                sb = add_acc(sb, g.mul(b_h, w_rc))
        return sa, sb
    M103, M013 = collapse_2x2(z3_grid)
    M301, M211 = collapse_2x2(aaz_grid)
    M121, M031 = collapse_2x2(bbz_grid)
    M202, M112 = collapse_2x2(azz_grid)

    half = g.const(Fraction(1, 2))
    two_M220 = g.mul(g.const(Fraction(1, 3)), g.add(S_PQ, g.mul(two, S_R2)))
    S_P2_p_Q2 = g.add(S_P2, S_Q2); S_P2_m_Q2 = g.sub(S_P2, S_Q2)
    S_PR_p_QR = g.add(S_PR, S_QR); S_PR_m_QR = g.sub(S_PR, S_QR)
    A4_B4 = g.mul(half, S_P2_p_Q2)

    gam_bar = g.mul(c234, s01); g2 = g.mul(two, gam_bar); g4 = g.mul(two, g2); g2_4 = g.mul(g2, g2)
    A2B2_z2 = g.add(M202, M022)
    t00_base = g.add(M004, g.mul(g4, A2B2_z2)); m301_121 = g.add(M301, M121); m031_211 = g.add(M031, M211)
    g4_AB_sum = g.mul(g2, S_PR_p_QR)
    gam_S_diff = g.mul(gam_bar, S_P2_m_Q2)
    TR = [[None]*5 for _ in range(5)]
    TR[4][4] = g.add(A4_B4, two_M220)
    t22_mid = g.add(A2B2_z2, g.mul(g2, TR[4][4]))
    TR[0][0] = g.add(t00_base, g.mul(g2_4, g.sub(A4_B4, two_M220)))
    TR[1][1] = g.add(t00_base, g.mul(two, g.mul(g2_4, two_M220)))
    TR[0][1] = g.mul(g2_4, S_PR_m_QR)
    TR[0][2] = g.add(g.add(M103, g.mul(g2, m301_121)), g.mul(g4, M121))
    TR[0][3] = g.neg(g.add(g.add(M013, g.mul(g2, m031_211)), g.mul(g4, M211)))
    TR[0][4] = g.add(g.sub(M202, M022), gam_S_diff)
    TR[1][2] = g.add(M013, g.mul(g4, M031))
    TR[1][3] = g.add(M103, g.mul(g4, M301))
    TR[1][4] = g.add(g.mul(two, M112), g4_AB_sum)
    TR[2][2] = g.sub(t22_mid, gam_S_diff)
    TR[3][3] = g.add(t22_mid, gam_S_diff)
    TR[2][3] = g.neg(g4_AB_sum)
    TR[2][4] = m301_121; TR[3][4] = m031_211
    for a in range(5):
        for b in range(a+1, 5): TR[b][a] = TR[a][b]
    op_mark('nmhv_TR')

    # Stage 3c: null_e + T4 + H4_bypass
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

    half_T44 = g.mul(g.const(Fraction(1, 2)), TR[4][4])
    g_vec = [g.add(TR[i][4], g.mul(half_T44, e_tilde[i])) for i in range(4)]
    T4_raw = [[None]*4 for _ in range(4)]
    for i in range(4):
        T4_raw[i][i] = g.add(TR[i][i], g.mul(two, g.mul(e_tilde[i], g_vec[i])))
        for j in range(i+1, 4):
            T4_raw[i][j] = T4_raw[j][i] = g.add(TR[i][j], g.add(g.mul(e_tilde[i], g_vec[j]), g.mul(g_vec[i], e_tilde[j])))
    T4 = [[T4_raw[col_perm[i]][col_perm[j]] for j in range(4)] for i in range(4)]
    op_mark('nmhv_T4')

    pi = ldl_perm; inv_pi = [0]*4
    for pos, orig in enumerate(pi): inv_pi[orig] = pos
    def ldl_4x4(M, perm=(0, 1, 2, 3)):
        L = [[ch.zero]*4 for _ in range(4)]; D = [None]*4; V = [[ch.zero]*4 for _ in range(4)]
        for j in range(4):
            L[j][j] = ch.one; s = M[perm[j]][perm[j]]
            for k in range(j): s = g.sub(s, g.mul(L[j][k], V[j][k]))
            D[j] = s
            for i in range(j+1, 4):
                s = M[perm[i]][perm[j]]
                for k in range(j): s = g.sub(s, g.mul(L[i][k], V[j][k]))
                V[i][j] = s; L[i][j] = g.div(s, D[j])
        return L, D
    Rp = [[Rmat4[pi[i]][j] for j in range(4)] for i in range(4)]
    LR = [[ch.zero]*4 for _ in range(4)]; UR = [[ch.zero]*4 for _ in range(4)]
    for i in range(4):
        LR[i][i] = ch.one
        for j in range(i, 4):
            s = Rp[i][j]
            for k in range(i): s = g.sub(s, g.mul(LR[i][k], UR[k][j]))
            UR[i][j] = s
        if i < 3:
            for j in range(i+1, 4):
                s = Rp[j][i]
                for k in range(i): s = g.sub(s, g.mul(LR[j][k], UR[k][i]))
                LR[j][i] = g.div(s, UR[i][i])
    M4 = [[None]*4 for _ in range(4)]; W = [[None]*4 for _ in range(4)]
    t_ik = {}
    for i in range(4):
        for j in range(i+1, 4):
            t0 = g.mul(UR[i][i], T4[i][j])
            t_ik[(i, j)] = t0
            W[i][j] = sum_tree([t0] + [g.mul(UR[i][k], T4[k][j]) for k in range(i+1, 4)])
    for i in range(4):
        u2 = g.mul(UR[i][i], UR[i][i])
        M4[i][i] = sum_tree([g.mul(u2, T4[i][i])] + [g.mul(UR[i][k], g.add(W[i][k], t_ik[(i, k)])) for k in range(i+1, 4)])
        for j in range(i+1, 4):
            M4[i][j] = M4[j][i] = sum_tree([g.mul(W[i][k], UR[j][k]) for k in range(j, 4)])
    L2, DP = ldl_4x4(M4, (0, 1, 2, 3))
    LP = [[ch.zero]*4 for _ in range(4)]
    for i in range(4):
        LP[i][i] = ch.one
        for j in range(i):
            acc = g.add(LR[i][j], L2[i][j])
            for k in range(j+1, i): acc = g.add(acc, g.mul(LR[i][k], L2[k][j]))
            LP[i][j] = acc
    op_mark('nmhv_H4_bypass')

    # Stage 4 + 5
    v_klt = []
    for a, b, c_ in ALL_PERMS:
        if (a, b, c_) in V_basis_map: v = V_basis_map[(a, b, c_)]
        else:
            s01ab = sand_01ab(a, b, c_)
            za_zc5 = ch.cconj(ch.csub(Z[a], Zprod[(a, c_)]))
            v = ch.cmul(za_zc5, s01ab)
        v_klt.append(v)
    r = [x[0] for x in v_klt]; m = [x[1] for x in v_klt]
    o0, o1 = other_idx[0], other_idx[1]
    det_klt = g.sub(g.mul(r[o0], m[o1]), g.mul(r[o1], m[o0]))
    mo1_s = g.div(m[o1], det_klt); ro1_s = g.div(r[o1], det_klt)
    mo0_s = g.div(m[o0], det_klt); ro0_s = g.div(r[o0], det_klt)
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
        a0, b0 = [x for x in (2, 3, 4) if x != c_]
        s0c = sij(0, c_); r_c1 = r_c1_map[c_]; w1 = g.neg(g.add(ch.one, r_c1)); w3 = w3_map[c_]
        r_a0c = g.div(sij(a0, c_), s0c)
        w2_ab = g.sub(w1, r_a0c)
        w2_ba = g.add(w3, r_a0c)
        B_rows[(0, c_, 1, a0, b0, 5)] = lincomb_rows([(w1, B_rows[(0, 1, c_, a0, b0, 5)]), (w2_ab, B_rows[(0, 1, a0, c_, b0, 5)]), (w3, B_rows[(0, 1, a0, b0, c_, 5)])])
        B_rows[(0, c_, 1, b0, a0, 5)] = lincomb_rows([(w1, B_rows[(0, 1, c_, b0, a0, 5)]), (w2_ba, B_rows[(0, 1, b0, c_, a0, 5)]), (w3, B_rows[(0, 1, b0, a0, c_, 5)])])
    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.add(ch.one, g.div(sij(a, c_), sij(a, 5))); wb1_s = g.add(ch.one, g.div(sij(b, c_), sij(b, 5)))
        r1 = lincomb_rows([(wa1_s, B_rows[(0, b, 1, a, c_, 5)]), (ch.one, B_rows[(0, b, 1, c_, a, 5)])])
        r2 = lincomb_rows([(wb1_s, B_rows[(0, a, 1, b, c_, 5)]), (ch.one, B_rows[(0, a, 1, c_, b, 5)])])
        det = g.neg(g.mul(sij(a, b), g.add(sa0_ab, sij(b, 0))))
        inv_det_a = g.div(sij(a, 5), det); inv_det_b = g.div(sij(b, 5), det)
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

    def gscale(fr, x): return g.mul(g.const(fr), x)
    W_v4 = [[[None]*4 for _ in range(6)] for _ in range(4)]
    for i in range(6):
        for k in range(4):
            v0, v1, v2, v3 = [B_rows[r31._ORBITS[i][a]].get(k, ch.zero) for a in range(4)]
            s01_v, d01_v = g.add(v0, v1), g.sub(v0, v1)
            s23_v, d23_v = g.add(v2, v3), g.sub(v2, v3)
            W_v4[0][i][k] = g.add(s01_v, s23_v); W_v4[1][i][k] = g.sub(s01_v, s23_v)
            W_v4[2][i][k] = g.add(d01_v, d23_v); W_v4[3][i][k] = g.sub(d01_v, d23_v)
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
    for ch_idx, a2, b2, r0, r2, r1, r3 in r31._CH123_INFO:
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
    S_nmhv = g.div(g.mul(g.mul(g.const(Fraction(15120)), g.mul(g2_4, c4[0])), S_nmhv_inner), sL_8)
    op_mark('after_diag_norms')

    g.ret_id = g.div(g.add(S_mhv, S_nmhv), pref_denom)
    op_mark('final')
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
        if g.nodes[u].op not in ('inp', 'const'):
            st = stage_of.get(u, '?')
            counts[st] = counts.get(st, 0) + 1
    return g, counts

if __name__ == "__main__":
    dag, counts = build_n6_r34(strict=False)
    raw_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r34_raw.slp')
    info = dag.optimize().emit(raw_p)
    res = vp.verify_file(raw_p, n=6, points=5, primes=1, seed=42, crosscheck=False)
    print(f"R34: raw_live={sum(counts.values())}, dag_opt={info['ops']}, valid={res['valid']}")
    for k, v in counts.items():
        print(f"  {k:20s}: {v}")
