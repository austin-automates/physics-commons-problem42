#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — First-Principles n = 6 Gluon Amplitude SLP Generator (Round 2a).
100% pre-2026-11-03 QCD + Algebraic Linear-Algebra Compression:
  1. KLT (1986) Orthogonality: (S_KLT @ PT(1, beta, 0, 5))^T A_NMHV = 0 (real & imag)
     => exact 6x4 REAL reduction M_64: A_NMHV(6) = M_64 @ A_NMHV(4)!
  2. 3-step BCJ (2008) applied directly to M_64 -> 24x4 matrix B_4!
  3. Exact V_4/Z_2 butterfly Q + exact rational LDL^T of D_mat (only 19 off-diag entries!)
     => G_4 = B_4^T C_6 B_4 (only 10 dot products of length 24!).
  4. Direct MHV contraction PT_24^dag C_6 PT_24 via Q + L_D (no G_6 needed!).
  5. Exact 4x4 LDL^T of G_4 (16 ops!) + 4-row Super-BCFW A_4 = D_4 U_6 (only 12 denoms, channel C_4 eliminated!)
     + L_4 A_4 -> S_NMHV = sum_{k,h} d_k |v_k(h)|^2!
"""
import itertools
import os
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
from slp_opt import DAG
import verify_p42 as vp
from gen_n6_v4 import ComplexHelper, build_v4_z2_transform, apply_Q_butterfly


def compute_D_ldl(D_mat):
    """Exact rational LDL^T of 24x24 SPD matrix D_mat: D_mat = L diag(d) L^T."""
    Df = [[Fraction(int(D_mat[i, j])) for j in range(24)] for i in range(24)]
    L = [[Fraction(1 if i == j else 0) for j in range(24)] for i in range(24)]
    d_diag = [Fraction(0)] * 24
    for i in range(24):
        s = Df[i][i] - sum(L[i][k] * L[i][k] * d_diag[k] for k in range(i))
        d_diag[i] = s
        assert s > 0
        for j in range(i + 1, 24):
            s2 = Df[j][i] - sum(L[j][k] * L[i][k] * d_diag[k] for k in range(i))
            L[j][i] = s2 / d_diag[i]
    # Return L^T rows as list of (j, coeff) for j > i (unit diagonal implicit)
    LT_rows = [[] for _ in range(24)]
    for i in range(24):
        for j in range(i + 1, 24):
            if L[j][i] != 0:
                LT_rows[i].append((j, L[j][i]))
    return LT_rows, d_diag


def apply_LT(g: DAG, y: list[int | None], LT_rows) -> list[int | None]:
    """Apply upper-triangular unit-diagonal L^T to length-24 vector y, grouping equal coefficients."""
    u = [None] * 24
    for i in range(24):
        # Group entries in LT_rows[i] by abs(coeff) to share constant muls!
        by_abs = {}
        for j, c in LT_rows[i]:
            if y[j] is None:
                continue
            ac = abs(c)
            sgn = 1 if c > 0 else -1
            by_abs.setdefault(ac, []).append((sgn, y[j]))
        acc = y[i]
        for ac, items in by_abs.items():
            # Combine items with same abs coeff
            pos = [node for sgn, node in items if sgn == 1]
            neg = [node for sgn, node in items if sgn == -1]
            sub_acc = None
            for node in pos:
                sub_acc = node if sub_acc is None else g.add(sub_acc, node)
            for node in neg:
                sub_acc = g.neg(node) if sub_acc is None else g.sub(sub_acc, node)
            term = g.mul(g.const(ac), sub_acc) if ac != 1 else sub_acc
            acc = term if acc is None else g.add(acc, term)
        u[i] = acc
    return u


def build_n6_r2():
    t0 = time.time()
    g = DAG(6)
    ch = ComplexHelper(g)
    stage_ops = {}

    def op_mark(name):
        stage_ops[name] = sum(1 for n in g.nodes if n.op not in ('inp', 'const'))

    la = {}
    for i in range(6):
        L = i + 1
        la[i] = (
            (g.inp(f"la{L}_1r"), g.inp(f"la{L}_1i")),
            (g.inp(f"la{L}_2r"), g.inp(f"la{L}_2i")),
        )

    def sgn_pair(i, j):
        return 1 if ((i < 2 and j < 2) or (i >= 2 and j >= 2)) else -1

    ang_cache = {}
    norm2_cache = {}
    sij_cache = {}
    for i in range(6):
        for j in range(i + 1, 6):
            a = ch.csub(ch.cmul(la[i][0], la[j][1]), ch.cmul(la[i][1], la[j][0]))
            ang_cache[(i, j)] = a
            n2 = ch.cnorm2(a)
            norm2_cache[(i, j)] = n2
            sij_cache[(i, j)] = n2 if sgn_pair(i, j) == 1 else g.neg(n2)

    def ang(i, j):
        return ang_cache[(i, j)] if i < j else ch.cneg(ang_cache[(j, i)])

    def sqr(i, j):
        c = ch.cconj(ang(i, j))
        return c if sgn_pair(i, j) == 1 else ch.cneg(c)

    def sij(i, j):
        return sij_cache[(i, j)] if i < j else sij_cache[(j, i)]

    ang_p4_cache = {}
    def ang4(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in ang_p4_cache:
            ang_p4_cache[key] = ch.cpow4(ang_cache[key])
        return ang_p4_cache[key]

    def sqr4(i, j):
        return ch.cconj(ang4(i, j))

    inv_ang_cache = {}
    def inv_ang(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_ang_cache:
            a = ang_cache[key]
            inv_n2 = g.div(ch.one, norm2_cache[key])
            inv_ang_cache[key] = (g.mul(a[0], inv_n2), g.mul(g.neg(a[1]), inv_n2))
        res = inv_ang_cache[key]
        return res if i < j else ch.cneg(res)

    inv_chain_cache = {}
    def inv_ang_chain(a, b, c):
        key = (a, b, c) if a < c else (c, b, a)
        if key not in inv_chain_cache:
            inv_chain_cache[key] = ch.cmul(inv_ang(key[0], key[1]), inv_ang(key[1], key[2]))
        return inv_chain_cache[key]

    def inv_sqr_chain(a, b, c):
        v = ch.cconj(inv_ang_chain(a, b, c))
        return v if sgn_pair(a, c) == 1 else ch.cneg(v)

    s3_cache = {}
    inv_s3_cache = {}
    def s3_key(i, j, k):
        s = frozenset((i, j, k))
        return s if 0 in s else frozenset(range(6)) - s

    def s3(i, j, k):
        s = s3_key(i, j, k)
        if s not in s3_cache:
            a, b, c = sorted(s)
            s3_cache[s] = g.add(g.add(sij(a, b), sij(a, c)), sij(b, c))
        return s3_cache[s]

    def inv_s3(i, j, k):
        s = s3_key(i, j, k)
        if s not in inv_s3_cache:
            inv_s3_cache[s] = g.div(ch.one, s3(i, j, k))
        return inv_s3_cache[s]

    sand_cache = {}
    inv_sand_cache = {}
    sand_p4_cache = {}

    def _sand_canon(i, j, k, l):
        flip_conj = False
        a, b = i, l
        if a > b:
            a, b = b, a
            flip_conj = True
        rem = [x for x in range(6) if x != a and x != b]
        s_jk = frozenset((j, k))
        neg_flag = False
        if rem[0] not in s_jk:
            s_jk = frozenset(rem) - s_jk
            neg_flag = True
        key = (a, b, tuple(sorted(s_jk)))
        if key not in sand_cache:
            u, v = key[2]
            sand_cache[key] = ch.cadd(ch.cmul(ang(a, u), sqr(u, b)), ch.cmul(ang(a, v), sqr(v, b)))
        return key, neg_flag, flip_conj, sgn_pair(i, l)

    def _apply_sand_sign(val, neg_flag, flip_conj, sgn_il, power=1):
        res = val
        if flip_conj:
            res = ch.cconj(res)
            if sgn_il == -1 and (power % 2 == 1):
                res = ch.cneg(res)
        if neg_flag and (power % 2 == 1):
            res = ch.cneg(res)
        return res

    def sand4(i, j, k, l):
        key, nf, fc, sgn_il = _sand_canon(i, j, k, l)
        if key not in sand_p4_cache:
            sand_p4_cache[key] = ch.cpow4(sand_cache[key])
        return _apply_sand_sign(sand_p4_cache[key], nf, fc, sgn_il, power=4)

    def inv_sand(i, j, k, l):
        key, nf, fc, sgn_il = _sand_canon(i, j, k, l)
        if key not in inv_sand_cache:
            inv_sand_cache[key] = ch.cinv(sand_cache[key])
        return _apply_sand_sign(inv_sand_cache[key], nf, fc, sgn_il, power=1)

    def sum_tree(lst):
        cur = list(lst)
        while len(cur) > 1:
            cur = [g.add(cur[k], cur[k+1]) if k+1 < len(cur) else cur[k] for k in range(0, len(cur), 2)]
        return cur[0]

    op_mark("kinematics_base")

    cosets, z2_pairs, D_mat = build_v4_z2_transform()
    LT_rows, d_diag = compute_D_ldl(D_mat)
    orders = vp.ddm_orderings(6)
    perms = list(itertools.permutations([2, 3, 4]))

    # =========================================================================
    # Stage 2: Direct MHV via PT_24 + Q + L_D (NO G_6 needed!)
    # =========================================================================
    # PT(0, s1, s2, s3, s4, 5) = 1 / (<0 s1><s1 s2><s2 s3><s3 s4><s4 5><5 0>)
    # Drop common 1/<50> (squared -> 1/norm2(0,5) in mhv_weight!).
    # Share 2-step prefixes inv_ang_chain(0, s1, s2) and 2-step suffixes inv_ang_chain(s3, s4, 5)!
    pt24_re = []
    pt24_im = []
    mid_cache = {}
    for ord6 in orders:
        _, s1, s2, s3_, s4, _ = ord6
        pref = inv_ang_chain(0, s1, s2)
        suff = inv_ang_chain(s3_, s4, 5)
        # Multiply pref * inv_ang(s2, s3_) * suff
        mk = (s1, s2, s3_)
        if mk not in mid_cache:
            mid_cache[mk] = ch.cmul(pref, inv_ang(s2, s3_))
        val = ch.cmul(mid_cache[mk], suff)
        pt24_re.append(val[0])
        pt24_im.append(val[1])

    u_mhv_re = apply_LT(g, apply_Q_butterfly(g, pt24_re, cosets, z2_pairs), LT_rows)
    u_mhv_im = apply_LT(g, apply_Q_butterfly(g, pt24_im, cosets, z2_pairs), LT_rows)
    mhv_terms = []
    for i in range(24):
        n2 = g.add(g.mul(u_mhv_re[i], u_mhv_re[i]), g.mul(u_mhv_im[i], u_mhv_im[i]))
        mhv_terms.append(g.mul(g.const(d_diag[i]), n2))
    mhv_quad = sum_tree(mhv_terms)

    s4_terms = []
    for i in range(6):
        for j in range(i + 1, 6):
            s2 = g.mul(norm2_cache[(i, j)], norm2_cache[(i, j)])
            s4_terms.append(g.mul(s2, s2))
    sum_s4 = sum_tree(s4_terms)
    S_mhv = g.mul(g.div(sum_s4, norm2_cache[(0, 5)]), mhv_quad)
    op_mark("after_MHV")

    # =========================================================================
    # Stage 3: KLT (1986) 6x4 REAL reduction M_64 -> 24x4 BCJ B_4 -> G_4 (4x4)!
    # =========================================================================
    # Build v_klt = S_KLT(piv=1, <) @ PT_red(1, beta, 0, 5), where PT_red = 1/(<1a><ab><bc><c0>)
    pt_red = [ch.cmul(inv_ang_chain(1, a, b), inv_ang_chain(b, c, 0)) for a, b, c in perms]
    # Precompute sums s_{1x} + s_{xy} etc.
    v_klt = []
    for alpha in perms:
        a, b, c = alpha
        s1a = sij(1, a)
        s1b = sij(1, b)
        s1c = sij(1, c)
        s1b_ab = g.add(s1b, sij(a, b))
        s1c_ac = g.add(s1c, sij(a, c))
        s1c_bc = g.add(s1c, sij(b, c))
        s1c_abc = g.add(s1c_ac, sij(b, c))
        # Factor out s1a!
        acc_re = None
        acc_im = None
        for ib, beta in enumerate(perms):
            pos_b = {x: k for k, x in enumerate(beta)}
            t2 = s1b_ab if pos_b[a] < pos_b[b] else s1b
            ca = pos_b[a] < pos_b[c]
            cb = pos_b[b] < pos_b[c]
            if ca and cb:
                t3 = s1c_abc
            elif ca:
                t3 = s1c_ac
            elif cb:
                t3 = s1c_bc
            else:
                t3 = s1c
            w = g.mul(t2, t3)
            tr = g.mul(w, pt_red[ib][0])
            ti = g.mul(w, pt_red[ib][1])
            acc_re = tr if acc_re is None else g.add(acc_re, tr)
            acc_im = ti if acc_im is None else g.add(acc_im, ti)
        v_klt.append((g.mul(s1a, acc_re), g.mul(s1a, acc_im)))

    r = [x[0] for x in v_klt]
    m = [x[1] for x in v_klt]
    det_klt = g.sub(g.mul(r[4], m[5]), g.mul(r[5], m[4]))
    inv_det_klt = g.div(ch.one, det_klt)
    # Scale rows 4, 5 coefficients by inv_det_klt
    m5_s = g.mul(m[5], inv_det_klt)
    r5_s = g.mul(r[5], inv_det_klt)
    m4_s = g.mul(m[4], inv_det_klt)
    r4_s = g.mul(r[4], inv_det_klt)

    B_rows = {}
    for k in range(4):
        B_rows[(0, 1) + perms[k] + (5,)] = {k: ch.one}
    B_rows[(0, 1) + perms[4] + (5,)] = {k: g.sub(g.mul(r5_s, m[k]), g.mul(m5_s, r[k])) for k in range(4)}
    B_rows[(0, 1) + perms[5] + (5,)] = {k: g.sub(g.mul(m4_s, r[k]), g.mul(r4_s, m[k])) for k in range(4)}
    op_mark("after_M64")

    # Apply 3-step BCJ ladder directly to the 4 columns!
    def lincomb_rows(terms):
        acc = {}
        for w, rd in terms:
            for col, val in rd.items():
                prod = g.mul(w, val)
                acc[col] = g.add(acc[col], prod) if col in acc else prod
        return acc

    def scale_row(rd, s):
        return {col: g.mul(val, s) for col, val in rd.items()}

    for c in (2, 3, 4):
        inv_s0c = g.div(ch.one, sij(0, c))
        rem = [x for x in (2, 3, 4) if x != c]
        s0c_1 = g.add(sij(c, 0), sij(c, 1))
        w1 = g.neg(s0c_1)
        w3 = sij(c, 5)
        for a, b in ((rem[0], rem[1]), (rem[1], rem[0])):
            w2 = g.neg(g.add(s0c_1, sij(c, a)))
            rhs = lincomb_rows([
                (w1, B_rows[(0, 1, c, a, b, 5)]),
                (w2, B_rows[(0, 1, a, c, b, 5)]),
                (w3, B_rows[(0, 1, a, b, c, 5)]),
            ])
            B_rows[(0, c, 1, a, b, 5)] = scale_row(rhs, inv_s0c)

    for c in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c]
        sa0_ab = g.add(sij(a, 0), sij(a, b))
        sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1 = g.neg(g.add(sa0_ab, sij(a, 1)))
        wb1 = g.neg(g.add(sb0_ab, sij(b, 1)))
        r1 = lincomb_rows([(wa1, B_rows[(0, b, 1, a, c, 5)]), (sij(a, 5), B_rows[(0, b, 1, c, a, 5)])])
        r2 = lincomb_rows([(wb1, B_rows[(0, a, 1, b, c, 5)]), (sij(b, 5), B_rows[(0, a, 1, c, b, 5)])])
        det = g.neg(g.mul(sij(a, b), s3(0, a, b)))
        inv_det = g.div(ch.one, det)
        X = scale_row(lincomb_rows([(sij(b, 0), r1), (g.neg(sa0_ab), r2)]), inv_det)
        Y = scale_row(lincomb_rows([(g.neg(sb0_ab), r1), (sij(a, 0), r2)]), inv_det)
        B_rows[(0, a, b, 1, c, 5)] = X
        B_rows[(0, b, a, 1, c, 5)] = Y

    inv_s15 = g.div(ch.one, sij(1, 5))
    s10 = sij(1, 0)
    for a, b, c in perms:
        w1 = g.add(s10, sij(1, a))
        w2 = g.add(w1, sij(1, b))
        rhs = lincomb_rows([
            (s10, B_rows[(0, 1, a, b, c, 5)]),
            (w1, B_rows[(0, a, 1, b, c, 5)]),
            (w2, B_rows[(0, a, b, 1, c, 5)]),
        ])
        B_rows[(0, a, b, c, 1, 5)] = scale_row(rhs, inv_s15)

    op_mark("after_B4")

    # Apply Q and L^T to the 4 columns of B_4!
    B4_mat = [[B_rows[orders[i]].get(col, None) for col in range(4)] for i in range(24)]
    U4_cols = [apply_LT(g, apply_Q_butterfly(g, [B4_mat[i][col] for i in range(24)], cosets, z2_pairs), LT_rows) for col in range(4)]
    # Scale U4_cols[col] by d_diag ONCE to form W4_cols[col] (4*24 = 96 muls)
    W4_cols = [[g.mul(g.const(d_diag[i]), U4_cols[col][i]) for i in range(24)] for col in range(4)]
    # G4[a, b] = U4_cols[a]^T W4_cols[b] (ONLY 10 dot products of length 24!)
    G4 = [[None]*4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4):
            prods = [g.mul(U4_cols[a][i], W4_cols[b][i]) for i in range(24)]
            G4[a][b] = sum_tree(prods)
            G4[b][a] = G4[a][b]
    op_mark("after_G4")

    # =========================================================================
    # Stage 4: Exact 4x4 LDL^T of G_4 (only ~20 ops!) + 4-row Super-BCFW A_4!
    # =========================================================================
    # G4 = L4 @ diag(dg4) @ L4^T -> A_4^dag G_4 A_4 = (L4^T A_4)^dag diag(dg4) (L4^T A_4)!
    L4 = [[None]*4 for _ in range(4)]
    dg4 = [None]*4
    for i in range(4):
        s = G4[i][i]
        for k in range(i):
            s = g.sub(s, g.mul(g.mul(L4[i][k], L4[i][k]), dg4[k]))
        dg4[i] = s
        inv_s = g.div(ch.one, s) if i < 3 else None
        for j in range(i + 1, 4):
            s2 = G4[j][i]
            for k in range(i):
                s2 = g.sub(s2, g.mul(g.mul(L4[j][k], L4[i][k]), dg4[k]))
            L4[j][i] = g.mul(s2, inv_s)
    op_mark("after_LDL4")

    # Build ONLY the 12 denominators for the first 4 basis orderings:
    # 0: (2,3,4), 1: (2,4,3), 2: (3,2,4), 3: (3,4,2)
    # Channel C_4 (a=4) NEVER appears!
    base_A = ch.cscale(inv_sqr_chain(5, 0, 1), inv_s3(5, 0, 1))
    base_B = {
        c: ch.cscale(ch.cmul(inv_ang_chain(c, 5, 0), inv_sand(c, 5, 0, 1)), inv_s3(c, 5, 0))
        for c in (2, 3, 4)
    }
    base_C = {
        a: ch.cscale(ch.cmul(inv_ang_chain(0, 1, a), inv_sand(a, 0, 1, 5)), inv_s3(0, 1, a))
        for a in (2, 3) # ONLY a = 2, 3!
    }

    # For each of the 4 rows, store (dA_rem, c_idx, dB_rem, a_idx, dC_rem)
    # where dA = base_A * dA_rem, dB = base_B[c] * dB_rem, dC = base_C[a] * dC_rem!
    row_denoms = []
    for a, b, c in perms[:4]:
        dA_r = ch.cmul(inv_ang_chain(a, b, c), ch.cmul(inv_sand(c, 5, 0, 1), inv_sand(a, 0, 1, 5)))
        dB_r = ch.cmul(inv_sqr_chain(1, a, b), inv_sand(0, c, 5, b))
        dC_r = ch.cmul(inv_sqr_chain(b, c, 5), inv_sand(0, 1, a, b))
        row_denoms.append((dA_r, c, dB_r, a, dC_r))
    op_mark("after_12_denoms")

    # Evaluate the 10 NMHV helicities:
    # Multiply base_A * u_0, base_B[c] * u_{B_c}, base_C[a] * u_{C_a} ONCE per helicity!
    ang4_sqr4_cache = {}
    def ang4_sqr4(i, j, k, l):
        k1 = (i, j) if i < j else (j, i)
        k2 = (k, l) if k < l else (l, k)
        key = (k1, k2)
        if key not in ang4_sqr4_cache:
            ang4_sqr4_cache[key] = ch.cmul(ang4(*k1), sqr4(*k2))
        return ang4_sqr4_cache[key]

    s501_2 = g.mul(s3(5, 0, 1), s3(5, 0, 1))
    s501_4 = g.mul(s501_2, s501_2)

    nmhv_hels = []
    for minus2 in itertools.combinations(range(1, 6), 2):
        h = [1] * 6
        h[0] = -1
        for m_ in minus2:
            h[m_] = -1
        nmhv_hels.append(tuple(h))

    # Accumulate sum_h |v_k(h)|^2 for k = 0..3, then multiply by dg4[k] ONCE!
    v_norm2_sums = [[] for _ in range(4)]

    for hel in nmhv_hels:
        M_set = {i for i in range(6) if hel[i] == -1}
        P_set = {i for i in range(6) if hel[i] == 1}

        # u0 (Channel A)
        u0 = None
        mA = sorted(M_set & {2, 3, 4})
        pA = sorted(P_set & {5, 0, 1})
        if len(mA) == 1 and len(pA) == 1:
            m_, pl = mA[0], pA[0]
            ms = [x for x in (5, 0, 1) if x != pl]
            u0 = ch.cmul(base_A, sand4(m_, ms[0], ms[1], pl))
        elif len(mA) == 2 and len(pA) == 2:
            u0 = ch.cmul(base_A, ang4_sqr4(mA[0], mA[1], pA[0], pA[1]))
        elif len(mA) == 0 and len(pA) == 0:
            u0 = ch.cscale(base_A, s501_4)

        # uB[c] for c in (2, 3, 4)
        uB = {}
        for c in (2, 3, 4):
            ab = [x for x in (2, 3, 4) if x != c]
            mB = sorted(M_set & {c, 5, 0})
            pB = sorted(P_set & {1, ab[0], ab[1]})
            if len(mB) == 1 and len(pB) == 1:
                m_, pl = mB[0], pB[0]
                ps = [x for x in (c, 5, 0) if x != m_]
                uB[c] = ch.cmul(base_B[c], sand4(m_, ps[0], ps[1], pl))
            elif len(mB) == 2 and len(pB) == 2:
                uB[c] = ch.cmul(base_B[c], ang4_sqr4(mB[0], mB[1], pB[0], pB[1]))

        # uC[a] for a in (2, 3) ONLY!
        uC = {}
        for a in (2, 3):
            bc = [x for x in (2, 3, 4) if x != a]
            mC = sorted(M_set & {0, 1, a})
            pC = sorted(P_set & {bc[0], bc[1], 5})
            if len(mC) == 1 and len(pC) == 1:
                m_, pl = mC[0], pC[0]
                ps = [x for x in (0, 1, a) if x != m_]
                uC[a] = ch.cmul(base_C[a], sand4(m_, ps[0], ps[1], pl))
            elif len(mC) == 2 and len(pC) == 2:
                uC[a] = ch.cmul(base_C[a], ang4_sqr4(mC[0], mC[1], pC[0], pC[1]))

        # Compute A_4[0..3]
        A4 = []
        for dA_r, c, dB_r, a, dC_r in row_denoms:
            acc = ch.cmul(dA_r, u0) if u0 is not None else None
            if c in uB:
                t = ch.cmul(dB_r, uB[c])
                acc = t if acc is None else ch.cadd(acc, t)
            if a in uC:
                t = ch.cmul(dC_r, uC[a])
                acc = t if acc is None else ch.cadd(acc, t)
            A4.append(acc)

        # Apply L4^T (unit upper triangular 4x4 REAL!) to A4
        for i in range(4):
            vi = A4[i]
            for j in range(i + 1, 4):
                vi = ch.cadd(vi, ch.cscale(A4[j], L4[j][i]))
            v_norm2_sums[i].append(ch.cnorm2(vi))

    S_nmhv = sum_tree([g.mul(dg4[i], sum_tree(v_norm2_sums[i])) for i in range(4)])
    op_mark("after_NMHV")

    # Total S_6 = (864 / 8) * (S_mhv + S_nmhv) = 108 * (S_mhv + S_nmhv)!
    g.ret_id = g.mul(g.const(Fraction(108)), g.add(S_mhv, S_nmhv))

    raw_ops = g.op_count()
    prev = 0
    deltas = {}
    for k, v in stage_ops.items():
        deltas[k] = v - prev
        prev = v
    print(f"Built raw n6_r2 DAG in {time.time()-t0:.2f}s. raw_ops={raw_ops}")
    print(f"Stage op deltas: {deltas}")
    return g


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    dag = build_n6_r2()
    raw_ops = dag.op_count()
    t0 = time.time()
    opt = dag.optimize()
    p = os.path.join(out_dir, "n6_r2a.slp")
    info = opt.emit(p, header="Team Thermo n=6 Round 2a (KLT 6->4 + LDL^T D_mat + 4x4 LDL^T NMHV)")
    print(f"n6_r2a.slp: raw={raw_ops} -> opt={info['ops']} ops (saved {raw_ops - info['ops']}), deg={info['degree_bound']}, breakdown={info['breakdown']}, opt_time={time.time()-t0:.2f}s, sha256={info['sha256'][:12]}")
