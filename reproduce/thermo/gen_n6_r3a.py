#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — First-Principles n = 6 Gluon Amplitude SLP Generator (Round 3a).
Upgrades over Round 2c (4,980 ops):
  1. Sign-hoisting DAG (bubbles neg through mul/div/sub/add -> neg: 0!).
  2. Ultra-collapsed MHV:
     - Schouten + P3(x) collapse of S_match (6 pairs in ~140 ops!)
     - 3-matching collapse of P_swap (6 terms, zero X_pt!)
  3. Canonicalized sand(i, j, k, l) via momentum conservation + cached <ij>[jl]
     (cuts 21 sand4 -> 17 sand4, shares all <0 k>[k l] products!).
  4. Full S_3 diagonalization of C_6/432 Block 0 + factor out 5 from d_diag + skip W4_cols[0].
  5. Benchmark 3 NMHV contraction backends:
     - 'H4_W4': 4x4 Hermitian Tr(H_4 W_4)
     - 'LDL_G4': 4x4 REAL LDL^T of G_4 -> y = L^T A
     - 'M6_W6': 6x6 Hermitian Tr((D_46^dag G_4 D_46) W_6) with real-diag s_ij^4 reuse!
"""
import itertools
import os
import sys
import time
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
from slp_opt import DAG, const_ok
import verify_p42 as vp
from gen_n6_v4 import ComplexHelper, build_v4_z2_transform, apply_Q_butterfly
from gen_n6_r2 import compute_D_ldl, apply_LT


class SignDAG(DAG):
    """DAG that hoists neg through mul, div, sub, add so neg vanishes completely."""
    def sub(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "neg" and nb.op != "neg":
            return self.neg(self.add(na.a, b))
        if na.op == "neg" and nb.op == "neg":
            return self.sub(nb.a, na.a)
        return super().sub(a, b)

    def mul(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "neg" and nb.op != "neg" and nb.op != "const":
            return self.neg(self.mul(na.a, b))
        if nb.op == "neg" and na.op != "neg" and na.op != "const":
            return self.neg(self.mul(a, nb.a))
        return super().mul(a, b)

    def div(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "neg" and nb.op != "neg":
            return self.neg(self.div(na.a, b))
        if nb.op == "neg" and na.op != "neg":
            return self.neg(self.div(a, nb.a))
        return super().div(a, b)


def build_n6_r3a(nmhv_mode="M6_W6"):
    t0 = time.time()
    g = SignDAG(6)
    ch = ComplexHelper(g)
    stage_ops = {}

    def op_mark(name):
        stage_ops[name] = sum(1 for n in g.nodes if n.op not in ('inp', 'const'))

    def sum_tree(lst):
        if not lst:
            return ch.zero
        cur = list(lst)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(g.add(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def csum_tree(lst):
        return (sum_tree([x[0] for x in lst]), sum_tree([x[1] for x in lst]))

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

    inv_n2_cache = {}
    def inv_n2(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_n2_cache:
            inv_n2_cache[key] = g.div(ch.one, norm2_cache[key])
        return inv_n2_cache[key]

    inv_ang_cache = {}
    def inv_ang(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in inv_ang_cache:
            a = ang_cache[key]
            in2 = inv_n2(*key)
            inv_ang_cache[key] = (g.mul(a[0], in2), g.mul(g.neg(a[1]), in2))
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

    ang_p4_cache = {}
    def ang4(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in ang_p4_cache:
            ang_p4_cache[key] = ch.cpow4(ang_cache[key])
        return ang_p4_cache[key]

    def sqr4(i, j):
        return ch.cconj(ang4(i, j))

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

    # Canonicalized sand(i, j, k, l) = <i|j+k|l] using momentum conservation + cached <i m>[m l]!
    ij_jl_cache = {}
    def ij_jl(i, m, l):
        key = (i, m, l)
        if key not in ij_jl_cache:
            ij_jl_cache[key] = ch.cmul(ang(i, m), sqr(m, l))
        return ij_jl_cache[key]

    sand_cache = {}
    def sand(i, j, k, l):
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        if p1 < p2:
            key = (i, p1[0], p1[1], l)
            flip = False
        else:
            key = (i, p2[0], p2[1], l)
            flip = True
        if key not in sand_cache:
            sand_cache[key] = ch.cadd(ij_jl(i, key[1], l), ij_jl(i, key[2], l))
        res = sand_cache[key]
        return ch.cneg(res) if flip else res

    inv_sand_cache = {}
    def inv_sand(i, j, k, l):
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        if p1 < p2:
            key = (i, p1[0], p1[1], l)
            flip = False
        else:
            key = (i, p2[0], p2[1], l)
            flip = True
        if key not in inv_sand_cache:
            inv_sand_cache[key] = ch.cinv(sand(*key))
        res = inv_sand_cache[key]
        return ch.cneg(res) if flip else res

    sand4_cache = {}
    def sand4(i, j, k, l):
        p1 = tuple(sorted((j, k)))
        p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
        key = (i, p1[0], p1[1], l) if p1 < p2 else (i, p2[0], p2[1], l)
        if key not in sand4_cache:
            sand4_cache[key] = ch.cpow4(sand(*key))
        return sand4_cache[key]

    op_mark("kinematics_base")

    # =========================================================================
    # Stage 2: ULTRA-COLLAPSED MHV!
    # =========================================================================
    orders = vp.ddm_orderings(6)
    perms = list(itertools.permutations((2, 3, 4)))

    # 2a. Leading-color 60-cycle sum (purely REAL!)
    r0_rv = {}
    def get_r0_rv(a, b, v):
        key = (a, b, v)
        if key not in r0_rv:
            r0_rv[key] = g.mul(inv_n2(0, a), inv_n2(b, v))
        return r0_rv[key]

    cyc60_terms = []
    for v in range(1, 6):
        rem = [x for x in range(1, 6) if x != v]
        parts = [
            ((rem[0], rem[1]), (rem[2], rem[3])),
            ((rem[0], rem[2]), (rem[1], rem[3])),
            ((rem[0], rem[3]), (rem[1], rem[2])),
        ]
        for (a, b), (c, d) in parts:
            p1 = g.mul(inv_n2(a, b), g.add(get_r0_rv(a, b, v), get_r0_rv(b, a, v)))
            p2 = g.mul(inv_n2(c, d), g.add(get_r0_rv(c, d, v), get_r0_rv(d, c, v)))
            cyc60_terms.append(g.mul(p1, p2))
    val_T1 = g.mul(g.const(Fraction(3)), sum_tree(cyc60_terms))

    # 2b. ULTRA-COLLAPSED G_match via Schouten + P3(x) + Q5(x)!
    # P3(x) = prod_{y in {1..4}\{x}} inv_ang(x, y)
    # Build via 3 matchings M1=inv(1,2)*inv(3,4), M2=inv(1,3)*inv(2,4), M3=inv(1,4)*inv(2,3) -> shared with P_swap!
    inv12 = inv_ang(1, 2); inv13 = inv_ang(1, 3); inv14 = inv_ang(1, 4)
    inv23 = inv_ang(2, 3); inv24 = inv_ang(2, 4); inv34 = inv_ang(3, 4)
    M1 = ch.cmul(inv12, inv34)
    M2 = ch.cmul(inv13, inv24)
    M3 = ch.cmul(inv14, inv23)

    # P3(x): 6 cmuls total (sharing inv12*inv13, etc.)
    p12_13 = ch.cmul(inv12, inv13)
    P3 = {
        1: ch.cmul(p12_13, inv14),
        2: ch.cmul(ch.cneg(inv12), ch.cmul(inv23, inv24)),
        3: ch.cmul(ch.cmul(ch.cneg(inv13), ch.cneg(inv23)), inv34),
        4: ch.cmul(ch.cmul(ch.cneg(inv14), ch.cneg(inv24)), ch.cneg(inv34)),
    }
    Q5 = {x: ch.cmul(ang(x, 5), P3[x]) for x in range(1, 5)}
    Q5_0 = {(x, y): ch.cmul(Q5[x], inv_ang(0, y)) for x in range(1, 5) for y in range(1, 5) if x != y}
    inv5_pair = {(c, d): ch.cmul(inv_ang(c, 5), inv_ang(d, 5)) for c in range(1, 5) for d in range(c+1, 5)}

    def S_ultra(p1, p2):
        a, b = p1; c, d = p2
        return ch.cmul(inv5_pair[(c, d)], ch.cadd(Q5_0[(b, a)], Q5_0[(a, b)]))

    match3 = [((1, 2), (3, 4)), ((1, 3), (2, 4)), ((1, 4), (2, 3))]
    # Note: both S({a,b},{c,d}) and S({c,d},{a,b}) had minus signs, which cancel in cre_dot!
    val_G_match = sum_tree([ch.cre_dot(S_ultra(p1, p2), S_ultra(p2, p1)) for p1, p2 in match3])

    # 2c. ULTRA-COLLAPSED P_swap using M1, M2, M3!
    # For each unordered pair (a, d) with remaining (b, c):
    #   t_re = cre_dot(inv_ang(a,b)*inv_ang(c,d), inv_ang(d,b)*inv_ang(c,a))
    # Check exact signs of M_i vs inv_ang(a,b)*inv_ang(c,d):
    # (a,d)=(1,2), (b,c)=(3,4): inv(1,3)*inv(4,2) = -M2, inv(2,3)*inv(4,1) = -M3 -> cre_dot(-M2, -M3) = +cre_dot(M2, M3)
    # (a,d)=(3,4), (b,c)=(1,2): inv(3,1)*inv(2,4) = -M2, inv(4,1)*inv(2,3) = -M3 -> +cre_dot(M2, M3)
    # (a,d)=(1,3), (b,c)=(2,4): inv(1,2)*inv(4,3) = -M1, inv(3,2)*inv(4,1) = +M3 -> -cre_dot(M1, M3)
    # (a,d)=(2,4), (b,c)=(1,3): inv(2,1)*inv(3,4) = -M1, inv(4,1)*inv(3,2) = +M3 -> -cre_dot(M1, M3)
    # (a,d)=(1,4), (b,c)=(2,3): inv(1,2)*inv(3,4) = +M1, inv(4,2)*inv(3,1) = +M2 -> +cre_dot(M1, M2)
    # (a,d)=(2,3), (b,c)=(1,4): inv(2,1)*inv(4,3) = +M1, inv(3,1)*inv(4,2) = +M2 -> +cre_dot(M1, M2)
    d_M23 = ch.cre_dot(M2, M3)
    d_M13 = g.neg(ch.cre_dot(M1, M3))
    d_M12 = ch.cre_dot(M1, M2)
    t_re_map = {
        (1, 2): d_M23, (3, 4): d_M23,
        (1, 3): d_M13, (2, 4): d_M13,
        (1, 4): d_M12, (2, 3): d_M12,
    }
    inv0_5 = {(a, d): ch.cmul(inv_ang(0, a), inv_ang(d, 5)) for a in range(1, 5) for d in range(1, 5) if a != d}
    swap_terms = []
    for a in range(1, 5):
        for d in range(a + 1, 5):
            bc = [x for x in range(1, 5) if x != a and x != d]
            b, c = bc[0], bc[1]
            q_re = ch.cre_dot(inv0_5[(a, d)], inv0_5[(d, a)])
            swap_terms.append(g.mul(inv_n2(b, c), g.mul(q_re, t_re_map[(a, d)])))
    val_P_swap = g.mul(g.const(Fraction(2)), sum_tree(swap_terms))

    val_G = g.mul(g.const(Fraction(8)), g.add(val_G_match, val_P_swap))
    mhv_C = g.add(val_T1, g.mul(inv_n2(0, 5), val_G))

    s4_cache = {}
    s4_terms = []
    for i in range(6):
        for j in range(i + 1, 6):
            s2 = g.mul(norm2_cache[(i, j)], norm2_cache[(i, j)])
            s4 = g.mul(s2, s2)
            s4_cache[(i, j)] = s4
            s4_terms.append(s4)
    sum_s4 = sum_tree(s4_terms)
    S_mhv = g.mul(g.const(Fraction(8)), g.mul(sum_s4, mhv_C))
    op_mark("after_MHV")

    # =========================================================================
    # Stage 3: Closed-form KLT M_64 -> B_4 -> G_4 (4x4)!
    # =========================================================================
    v_klt = [ch.cmul(ch.cmul(sqr(1, a), sqr(5, c)), sand(0, 1, a, b)) for a, b, c in perms]
    r = [x[0] for x in v_klt]
    m = [x[1] for x in v_klt]
    det_klt = g.sub(g.mul(r[4], m[5]), g.mul(r[5], m[4]))
    inv_det_klt = g.div(ch.one, det_klt)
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

    # G_4 via V_4 + Z_2 + LDL^T (skip W4_cols[0] and factor out 5 from d_diag!)
    cosets, z2_pairs, D_blocks = build_v4_z2_transform()
    LT_rows, d_diag = compute_D_ldl(D_blocks)
    d_diag5 = [d / Fraction(5) for d in d_diag]

    B4_mat = [[B_rows[orders[i]].get(col, None) for col in range(4)] for i in range(24)]
    U4_cols = [apply_LT(g, apply_Q_butterfly(g, [B4_mat[i][col] for i in range(24)], cosets, z2_pairs), LT_rows) for col in range(4)]
    # Only build W4_cols for col = 1, 2, 3 (col 0 only needs G4[0][0], where we group by d_diag5!)
    W4_cols = [None] + [[g.mul(g.const(d_diag5[i]), U4_cols[col][i]) for i in range(24)] for col in range(1, 4)]
    G4 = [[None]*4 for _ in range(4)]
    # G4[0][0] grouped by d_diag5
    by_d = {}
    for i in range(24):
        by_d.setdefault(d_diag5[i], []).append(g.mul(U4_cols[0][i], U4_cols[0][i]))
    G4[0][0] = sum_tree([g.mul(g.const(dv), sum_tree(lst)) for dv, lst in by_d.items()])
    for a in range(4):
        for b in range(max(a, 1), 4):
            prods = [g.mul(U4_cols[a][i], W4_cols[b][i]) for i in range(24)]
            G4[a][b] = sum_tree(prods)
            G4[b][a] = G4[a][b]
    op_mark("after_G4")

    # =========================================================================
    # Stage 4: NMHV (3 selectable backends!)
    # =========================================================================
    s501_inv = inv_s3(5, 0, 1)
    base_A_norm2 = g.mul(g.mul(inv_n2(5, 0), inv_n2(0, 1)), g.mul(s501_inv, s501_inv))

    nmhv_hels = []
    for minus2 in itertools.combinations(range(1, 6), 2):
        h = [1] * 6; h[0] = -1
        for m_ in minus2: h[m_] = -1
        nmhv_hels.append(tuple(h))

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

    if nmhv_mode in ("H4_W4", "LDL_G4"):
        num_A_common = ch.cscale(ch.cmul(sqr(5, 0), sqr(0, 1)), s3(5, 0, 1))
        dA_hat = []
        rB_list = []
        rC_list = []
        rB_base = {c: ch.cscale(ch.cmul(num_A_common, inv_ang_chain(c, 5, 0)), inv_s3(c, 5, 0)) for c in (2, 3, 4)}
        rC_base = {a: ch.cscale(ch.cmul(num_A_common, inv_ang_chain(0, 1, a)), inv_s3(0, 1, a)) for a in (2, 3)}
        for a, b, c in perms[:4]:
            dA_h = ch.cmul(inv_ang_chain(a, b, c), ch.cmul(inv_sand(c, 5, 0, 1), inv_sand(a, 0, 1, 5)))
            dA_hat.append(dA_h)
            ang_abc = ch.cmul(ang(a, b), ang(b, c))
            rB = ch.cmul(ch.cmul(rB_base[c], ch.cmul(ang_abc, sand(a, 0, 1, 5))), ch.cmul(inv_sqr_chain(1, a, b), inv_sand(0, c, 5, b)))
            rC = ch.cmul(ch.cmul(rC_base[a], ch.cmul(ang_abc, sand(c, 5, 0, 1))), ch.cmul(inv_sqr_chain(b, c, 5), inv_sand(0, 1, a, b)))
            rB_list.append((c, rB))
            rC_list.append((a, rC))

        if nmhv_mode == "H4_W4":
            H4_diag = [g.mul(G4[i][i], ch.cnorm2(dA_hat[i])) for i in range(4)]
            H4_off = {(i, j): ch.cscale(ch.cmul_conj(dA_hat[j], dA_hat[i]), G4[i][j]) for i in range(4) for j in range(i+1, 4)}
        else:
            # 4x4 REAL LDL^T of G4!
            L = [[ch.zero]*4 for _ in range(4)]
            D = [None]*4
            for j in range(4):
                L[j][j] = ch.one
                s = G4[j][j]
                for k in range(j):
                    s = g.sub(s, g.mul(g.mul(L[j][k], L[j][k]), D[k]))
                D[j] = s
                inv_Dj = g.div(ch.one, D[j]) if j < 3 else None
                for i in range(j+1, 4):
                    s = G4[i][j]
                    for k in range(j):
                        s = g.sub(s, g.mul(g.mul(L[i][k], L[j][k]), D[k]))
                    L[i][j] = g.mul(s, inv_Dj)
        op_mark("after_denoms_H4")

        if nmhv_mode == "H4_W4":
            W4_diag = [[] for _ in range(4)]
            W4_off = {(i, j): [] for i in range(4) for j in range(i+1, 4)}
        else:
            y_norm2 = [[] for _ in range(4)]

        for hel in nmhv_hels:
            M_set = {i for i in range(6) if hel[i] == -1}
            P_set = {i for i in range(6) if hel[i] == 1}
            u0_is_real = False; u0 = None
            mA = sorted(M_set & {2,3,4}); pA = sorted(P_set & {5,0,1})
            if len(mA)==1 and len(pA)==1:
                ms = [x for x in (5,0,1) if x != pA[0]]
                u0 = sand4(mA[0], ms[0], ms[1], pA[0])
            elif len(mA)==2 and len(pA)==2:
                u0 = ang4_sqr4(mA[0], mA[1], pA[0], pA[1])
            elif len(mA)==0 and len(pA)==0:
                u0 = s501_4; u0_is_real = True

            uB = {}
            for c in (2,3,4):
                ab = [x for x in (2,3,4) if x != c]
                mB = sorted(M_set & {c,5,0}); pB = sorted(P_set & {1,ab[0],ab[1]})
                if len(mB)==1 and len(pB)==1:
                    ps = [x for x in (c,5,0) if x != mB[0]]
                    uB[c] = sand4(mB[0], ps[0], ps[1], pB[0])
                elif len(mB)==2 and len(pB)==2:
                    uB[c] = ang4_sqr4(mB[0], mB[1], pB[0], pB[1])

            uC = {}
            for a in (2,3):
                bc = [x for x in (2,3,4) if x != a]
                mC = sorted(M_set & {0,1,a}); pC = sorted(P_set & {bc[0],bc[1],5})
                if len(mC)==1 and len(pC)==1:
                    ps = [x for x in (0,1,a) if x != mC[0]]
                    uC[a] = sand4(mC[0], ps[0], ps[1], pC[0])
                elif len(mC)==2 and len(pC)==2:
                    uC[a] = ang4_sqr4(mC[0], mC[1], pC[0], pC[1])

            Atil = []
            for idx_i in range(4):
                c, rB = rB_list[idx_i]
                a, rC = rC_list[idx_i]
                acc = None
                if c in uB: acc = ch.cmul(rB, uB[c])
                if a in uC:
                    t = ch.cmul(rC, uC[a])
                    acc = t if acc is None else ch.cadd(acc, t)
                if u0 is not None:
                    if u0_is_real:
                        acc = (g.add(acc[0], u0), acc[1]) if acc is not None else (u0, ch.zero)
                    else:
                        acc = ch.cadd(acc, u0) if acc is not None else u0
                Atil.append(acc)

            if nmhv_mode == "H4_W4":
                for i in range(4):
                    W4_diag[i].append(ch.cnorm2(Atil[i]))
                    for j in range(i+1, 4):
                        W4_off[(i, j)].append(ch.cmul_conj(Atil[i], Atil[j]))
            else:
                A4 = [ch.cmul(dA_hat[i], Atil[i]) for i in range(4)]
                for k in range(4):
                    yk = A4[k]
                    for i in range(k+1, 4):
                        yk = ch.cadd(yk, ch.cscale(A4[i], L[i][k]))
                    y_norm2[k].append(ch.cnorm2(yk))

        if nmhv_mode == "H4_W4":
            diag_sum = sum_tree([g.mul(H4_diag[i], sum_tree(W4_diag[i])) for i in range(4)])
            off_sum = sum_tree([ch.cre_dot(H4_off[(i, j)], csum_tree(W4_off[(i, j)])) for i in range(4) for j in range(i+1, 4)])
            S_nmhv = g.mul(g.const(Fraction(5)), g.mul(base_A_norm2, g.add(diag_sum, g.mul(g.const(Fraction(2)), off_sum))))
        else:
            S_nmhv = g.mul(g.const(Fraction(5)), g.mul(base_A_norm2, sum_tree([g.mul(D[k], sum_tree(y_norm2[k])) for k in range(4)])))

    elif nmhv_mode == "M6_W6":
        # Direct D_46 (4 x 6 sparse) without dividing by dA!
        # Factor out base_A = 1/([50][01] s_{501}) ONLY from col 0? No, keep dA_raw = inv_ang_chain(a,b,c)*inv_sand*inv_sand / base_A_inv
        # Actually factor out 1/([50][01] s_{501})? No, just compute dA, dB, dC directly!
        inv_base_A = ch.cscale(ch.cmul(ch.cinv(sqr(5,0)), ch.cinv(sqr(0,1))), inv_s3(5,0,1))
        dB_base = {c: ch.cscale(inv_ang_chain(c, 5, 0), inv_s3(c, 5, 0)) for c in (2, 3, 4)}
        dC_base = {a: ch.cscale(inv_ang_chain(0, 1, a), inv_s3(0, 1, a)) for a in (2, 3)}

        # D_46 columns: 0=u0, 1=uB2, 2=uB3, 3=uB4, 4=uC2, 5=uC3
        # Sparse representation: D_cols[p] = list of (row_idx, complex_val)
        D_cols = [[] for _ in range(6)]
        for idx_i, (a, b, c) in enumerate(perms[:4]):
            is_c501 = inv_sand(c, 5, 0, 1)
            is_a015 = inv_sand(a, 0, 1, 5)
            dA = ch.cmul(inv_base_A, ch.cmul(inv_ang_chain(a, b, c), ch.cmul(is_c501, is_a015)))
            dB = ch.cmul(dB_base[c], ch.cmul(inv_sqr_chain(1, a, b), ch.cmul(is_c501, inv_sand(0, c, 5, b))))
            dC = ch.cmul(dC_base[a], ch.cmul(inv_sqr_chain(b, c, 5), ch.cmul(is_a015, inv_sand(0, 1, a, b))))
            D_cols[0].append((idx_i, dA))
            D_cols[1 + (c - 2)].append((idx_i, dB))
            D_cols[4 + (a - 2)].append((idx_i, dC))

        # Compute GD_cols[p] = G4 @ D_cols[p] (4-vector of complex)
        # Note: p=1 (uB2) has 1 entry, p=2 (uB3) has 1 entry, p=3,4,5 have 2 entries, p=0 has 4 entries!
        GD_cols = []
        for p_idx in range(6):
            vec = []
            for r_i in range(4):
                terms = [ch.cscale(val, G4[r_i][row_j]) for row_j, val in D_cols[p_idx]]
                vec.append(csum_tree(terms))
            GD_cols.append(vec)

        # M6[p, q] = D_cols[p]^dag @ GD_cols[q] (for p <= q)
        M6_diag = []
        M6_off = {}
        for p_idx in range(6):
            M6_diag.append(sum_tree([ch.cre_dot(val, GD_cols[p_idx][row_j]) for row_j, val in D_cols[p_idx]]))
            for q_idx in range(p_idx + 1, 6):
                # Use sparser side! D_cols[p_idx]^dag @ GD_cols[q_idx] = conj(D_cols[q_idx]^dag @ GD_cols[p_idx])
                if len(D_cols[p_idx]) <= len(D_cols[q_idx]):
                    # M6[p, q] = sum_j conj(D[j, p]) * GD[j, q] = sum_j GD[j, q] * conj(D[j, p])
                    M6_off[(p_idx, q_idx)] = csum_tree([ch.cmul_conj(GD_cols[q_idx][row_j], val) for row_j, val in D_cols[p_idx]])
                else:
                    # conj(sum_j GD[j, p] * conj(D[j, q])) = sum_j D[j, q] * conj(GD[j, p])
                    M6_off[(p_idx, q_idx)] = csum_tree([ch.cmul_conj(val, GD_cols[p_idx][row_j]) for row_j, val in D_cols[q_idx]])
        op_mark("after_denoms_H4")

        # Build W6 = sum_h u(h) u(h)^dag (reusing s4_cache for diagonals!)
        sand_norm2_8 = {}
        def sand_abs8(i, j, k, l):
            p1 = tuple(sorted((j, k)))
            p2 = tuple(sorted(set(range(6)) - {i, l, j, k}))
            key = (i, p1[0], p1[1], l) if p1 < p2 else (i, p2[0], p2[1], l)
            if key not in sand_norm2_8:
                n2 = ch.cnorm2(sand(*key))
                n4 = g.mul(n2, n2)
                sand_norm2_8[key] = g.mul(n4, n4)
            return sand_norm2_8[key]

        W6_diag = [[] for _ in range(6)]
        W6_off = {(p_, q_): [] for p_ in range(6) for q_ in range(p_+1, 6)}
        s501_8 = g.mul(s501_4, s501_4)

        for hel in nmhv_hels:
            M_set = {i for i in range(6) if hel[i] == -1}
            P_set = {i for i in range(6) if hel[i] == 1}
            u_vals = [None]*6
            u_real = [False]*6
            u_n2 = [None]*6

            # u0
            mA = sorted(M_set & {2,3,4}); pA = sorted(P_set & {5,0,1})
            if len(mA)==1 and len(pA)==1:
                ms = [x for x in (5,0,1) if x != pA[0]]
                u_vals[0] = sand4(mA[0], ms[0], ms[1], pA[0])
                u_n2[0] = sand_abs8(mA[0], ms[0], ms[1], pA[0])
            elif len(mA)==2 and len(pA)==2:
                u_vals[0] = ang4_sqr4(mA[0], mA[1], pA[0], pA[1])
                u_n2[0] = g.mul(s4_cache[(mA[0], mA[1])], s4_cache[(pA[0], pA[1])])
            elif len(mA)==0 and len(pA)==0:
                u_vals[0] = s501_4; u_real[0] = True; u_n2[0] = s501_8

            # uB
            for idx, c in enumerate((2,3,4)):
                ab = [x for x in (2,3,4) if x != c]
                mB = sorted(M_set & {c,5,0}); pB = sorted(P_set & {1,ab[0],ab[1]})
                if len(mB)==1 and len(pB)==1:
                    ps = [x for x in (c,5,0) if x != mB[0]]
                    u_vals[1+idx] = sand4(mB[0], ps[0], ps[1], pB[0])
                    u_n2[1+idx] = sand_abs8(mB[0], ps[0], ps[1], pB[0])
                elif len(mB)==2 and len(pB)==2:
                    u_vals[1+idx] = ang4_sqr4(mB[0], mB[1], pB[0], pB[1])
                    u_n2[1+idx] = g.mul(s4_cache[(mB[0], mB[1])], s4_cache[(pB[0], pB[1])])

            # uC
            for idx, a in enumerate((2,3)):
                bc = [x for x in (2,3,4) if x != a]
                mC = sorted(M_set & {0,1,a}); pC = sorted(P_set & {bc[0],bc[1],5})
                if len(mC)==1 and len(pC)==1:
                    ps = [x for x in (0,1,a) if x != mC[0]]
                    u_vals[4+idx] = sand4(mC[0], ps[0], ps[1], pC[0])
                    u_n2[4+idx] = sand_abs8(mC[0], ps[0], ps[1], pC[0])
                elif len(mC)==2 and len(pC)==2:
                    u_vals[4+idx] = ang4_sqr4(mC[0], mC[1], pC[0], pC[1])
                    u_n2[4+idx] = g.mul(s4_cache[(mC[0], mC[1])], s4_cache[(pC[0], pC[1])])

            for p_ in range(6):
                if u_vals[p_] is not None:
                    W6_diag[p_].append(u_n2[p_])
                    for q_ in range(p_+1, 6):
                        if u_vals[q_] is not None:
                            if u_real[p_]:
                                W6_off[(p_, q_)].append(ch.cscale(ch.cconj(u_vals[q_]), u_vals[p_]))
                            else:
                                W6_off[(p_, q_)].append(ch.cmul_conj(u_vals[p_], u_vals[q_]))

        # Tr(M6 * W6): M6[p,q] = conj(D_p)*G*D_q, W6[p,q] = u_p * conj(u_q)
        # Contribution of (p, q) to u^dag M6 u = sum_{p,q} conj(u_p) M6[p,q] u_q
        # = sum_p M6[p,p] |u_p|^2 + 2 * sum_{p<q} Re(M6[p,q] * conj(u_p * conj(u_q)))
        # = sum_p M6[p,p] W6_diag[p] + 2 * sum_{p<q} cre_dot(M6[p,q], W6_off[p,q]) !!
        diag_sum = sum_tree([g.mul(M6_diag[p_], sum_tree(W6_diag[p_])) for p_ in range(6)])
        off_sum = sum_tree([ch.cre_dot(M6_off[(p_, q_)], csum_tree(W6_off[(p_, q_)])) for p_ in range(6) for q_ in range(p_+1, 6)])
        S_nmhv = g.mul(g.const(Fraction(5)), g.add(diag_sum, g.mul(g.const(Fraction(2)), off_sum)))

    op_mark("after_NMHV")
    g.ret_id = g.mul(g.const(Fraction(108)), g.add(S_mhv, S_nmhv))

    prev = 0
    deltas = {}
    for k, v in stage_ops.items():
        deltas[k] = v - prev
        prev = v
    return g, deltas


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    for mode in ("H4_W4", "LDL_G4", "M6_W6"):
        dag, deltas = build_n6_r3a(mode)
        raw_ops = dag.op_count()
        opt = dag.optimize()
        p = os.path.join(out_dir, f"n6_r3a_{mode}.slp")
        info = opt.emit(p, header=f"Team Thermo n=6 Round 3a ({mode})")
        print(f"=== {mode}: raw={raw_ops} -> opt={info['ops']} ops, deg={info['degree_bound']}, breakdown={info['breakdown']} ===")
        print(f"    deltas={deltas}")
