#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — First-Principles n = 6 Gluon Amplitude SLP Generator (Round 1 v4).
100% pre-2026-11-03 QCD + Algebraic Linear-Algebra Compression:
  1. Exact V_4 Walsh-Hadamard + Z_2 Butterfly block-diagonalization of C_6 / 432:
     24x24 C_6/432 -> 8 (1x1) + 8 (2x2) blocks via purely +-1 butterflies!
  2. Exact 3-step BCJ (2008) 24x6 ladder B(s) -> G_6 = (Q B)^T D_block (Q B).
  3. Universal [0, 5> Super-BCFW factorized into 7x7 Hermitian trace:
       S_6^NMHV = Tr((D^dag G_6 D) * W),
     where D is the sparse 6x7 matrix of 18 universal denominators (3 nonzeros/row)
     and W = sum_{h=1}^{10} u(h) u(h)^dag is the 7x7 Hermitian numerator sum!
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


class ComplexHelper:
    def __init__(self, g: DAG):
        self.g = g
        self.zero = g.const(Fraction(0))
        self.one = g.const(Fraction(1))

    def cadd(self, a, b):
        return (self.g.add(a[0], b[0]), self.g.add(a[1], b[1]))

    def csub(self, a, b):
        return (self.g.sub(a[0], b[0]), self.g.sub(a[1], b[1]))

    def cneg(self, a):
        return (self.g.neg(a[0]), self.g.neg(a[1]))

    def cconj(self, a):
        return (a[0], self.g.neg(a[1]))

    def cscale(self, a, r):
        return (self.g.mul(a[0], r), self.g.mul(a[1], r))

    def cmul(self, a, b):
        g = self.g
        re = g.sub(g.mul(a[0], b[0]), g.mul(a[1], b[1]))
        im = g.add(g.mul(a[0], b[1]), g.mul(a[1], b[0]))
        return (re, im)

    def cmul_conj(self, a, b):
        # a * conj(b) = (ar*br + ai*bi, ai*br - ar*bi)
        g = self.g
        re = g.add(g.mul(a[0], b[0]), g.mul(a[1], b[1]))
        im = g.sub(g.mul(a[1], b[0]), g.mul(a[0], b[1]))
        return (re, im)

    def csq(self, a):
        g = self.g
        re = g.mul(g.sub(a[0], a[1]), g.add(a[0], a[1]))
        im = g.mul(g.const(Fraction(2)), g.mul(a[0], a[1]))
        return (re, im)

    def cpow4(self, a):
        return self.csq(self.csq(a))

    def cnorm2(self, a):
        g = self.g
        return g.add(g.mul(a[0], a[0]), g.mul(a[1], a[1]))

    def cinv(self, a):
        g = self.g
        inv_n2 = g.div(self.one, self.cnorm2(a))
        return (g.mul(a[0], inv_n2), g.mul(g.neg(a[1]), inv_n2))

    def cre_dot(self, a, b):
        g = self.g
        return g.add(g.mul(a[0], b[0]), g.mul(a[1], b[1]))


def build_v4_z2_transform():
    """
    Build exact integer V_4 Walsh-Hadamard + Z_2 butterfly transform Q (24x24)
    such that Q @ C_red @ Q^T = scale * D_block, where D_block is block-diagonal
    with tiny 1x1, 2x2, and 3x3 blocks!
    Returns (cosets, block_ops, D_blocks, overall_scale_denom).
    """
    C = vp.colour_matrix(6)
    C_red = np.array([[v // 432 for v in row] for row in C], dtype=int)
    perms = list(itertools.permutations(range(2, 6)))
    idx = {p: i for i, p in enumerate(perms)}

    def apply_left(g, p):
        m = {2: g[0], 3: g[1], 4: g[2], 5: g[3]}
        return tuple(m[x] for x in p)

    v4_left = [(2,3,4,5), (3,2,5,4), (4,5,2,3), (5,4,3,2)]
    seen = set()
    cosets = []
    for p in perms:
        if p in seen:
            continue
        c = [apply_left(g, p) for g in v4_left]
        for x in c: seen.add(x)
        cosets.append([idx[x] for x in c])

    # Layer 1: V_4 Walsh-Hadamard (4-point butterfly on each of 6 cosets: 8 adds/subs per coset = 48 ops!)
    H4 = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]], dtype=int)
    W = np.zeros((24, 24), dtype=int)
    for k in range(4):
        for c_idx, coset in enumerate(cosets):
            for j in range(4):
                W[k*6 + c_idx, coset[j]] = H4[k, j]

    # Layer 2: Z_2 pair butterflies inside each 6x6 block!
    # Block 0 (indices 0..5): pairs (0,1), (2,3), (4,5) -> 3 sym + 3 antisym
    # Block 1 (indices 6..11): pairs (0,5), (2,3), (1,4) -> {1+4}, {1-4}, {0+5, 2+3}, {0-5, 2-3}
    # Block 2 (indices 12..17): pairs (0,1), (2,4), (3,5) -> {3+5}, {3-5}, {0+1, 2+4}, {0-1, 2-4}
    # Block 3 (indices 18..23): pairs (0,2), (1,3), (4,5) -> {0+2}, {0-2}, {1+3, 4+5}, {1-3, 4-5}
    z2_pairs = [
        [(0, 1), (2, 3), (4, 5)],
        [(1, 4), (0, 5), (2, 3)],
        [(3, 5), (0, 1), (2, 4)],
        [(0, 2), (1, 3), (4, 5)],
    ]
    # Build Z2 matrix (24x24): for each block b, rows are [p0+, p1+, p2+, p0-, p1-, p2-]
    Z2 = np.zeros((24, 24), dtype=int)
    for b in range(4):
        base = b * 6
        for k, (u, v) in enumerate(z2_pairs[b]):
            Z2[base + k, base + u] = 1
            Z2[base + k, base + v] = 1
            Z2[base + 3 + k, base + u] = 1
            Z2[base + 3 + k, base + v] = -1

    Q = Z2 @ W
    # Note: Q @ Q^T = 8 * I_24!
    assert np.array_equal(Q @ Q.T, 8 * np.eye(24, dtype=int))
    # Therefore C_red = (1/64) Q^T (Q C_red Q^T) Q = (1/8) Q^T D Q where D = (Q C_red Q^T) / 8!
    QCQT = Q @ C_red @ Q.T
    assert np.all(QCQT % 8 == 0)
    D = QCQT // 8
    # Verify exact reconstruction: Q^T @ D @ Q == 8 * C_red
    assert np.array_equal(Q.T @ D @ Q, 8 * C_red)
    return cosets, z2_pairs, D


def apply_Q_butterfly(g: DAG, vec: list[int | None], cosets, z2_pairs) -> list[int | None]:
    """Apply Q = Z2 @ W to a 24-vector (handling None = 0 cleanly)."""
    def add_opt(a, b):
        if a is None: return b
        if b is None: return a
        return g.add(a, b)
    def sub_opt(a, b):
        if b is None: return a
        if a is None: return g.neg(b)
        return g.sub(a, b)

    # Layer 1: 4-point Walsh-Hadamard on each coset (a, b, c, d)
    # s01 = a+b, d01 = a-b, s23 = c+d, d23 = c-d
    # k=0: s01+s23, k=1: d01+d23, k=2: s01-s23, k=3: d01-d23
    w = [None] * 24
    for c_idx, coset in enumerate(cosets):
        a, b, c, d = [vec[i] for i in coset]
        s01 = add_opt(a, b)
        d01 = sub_opt(a, b)
        s23 = add_opt(c, d)
        d23 = sub_opt(c, d)
        w[0*6 + c_idx] = add_opt(s01, s23)
        w[1*6 + c_idx] = add_opt(d01, d23)
        w[2*6 + c_idx] = sub_opt(s01, s23)
        w[3*6 + c_idx] = sub_opt(d01, d23)

    # Layer 2: Z2 butterflies
    y = [None] * 24
    for b in range(4):
        base = b * 6
        for k, (u, v) in enumerate(z2_pairs[b]):
            wu, wv = w[base + u], w[base + v]
            y[base + k] = add_opt(wu, wv)
            y[base + 3 + k] = sub_opt(wu, wv)
    return y


def build_n6_v4():
    t0 = time.time()
    g = DAG(6)
    ch = ComplexHelper(g)
    stage_ops = {}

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

    stage_ops["kinematics_base"] = len(g.nodes)

    # =========================================================================
    # Stage 2: 24x6 BCJ matrix B(s) + V_4/Z_2 Butterfly G_6 = (1/8) (Q B)^T D (Q B)
    # =========================================================================
    orders = vp.ddm_orderings(6)
    basis_perms = list(itertools.permutations([2, 3, 4]))
    basis_orders = [(0, 1) + perm + (5,) for perm in basis_perms]

    B_rows = {}
    for b_col, o in enumerate(basis_orders):
        B_rows[o] = {b_col: ch.one}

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
    for a, b, c in basis_perms:
        w1 = g.add(s10, sij(1, a))
        w2 = g.add(w1, sij(1, b))
        rhs = lincomb_rows([
            (s10, B_rows[(0, 1, a, b, c, 5)]),
            (w1, B_rows[(0, a, 1, b, c, 5)]),
            (w2, B_rows[(0, a, b, 1, c, 5)]),
        ])
        B_rows[(0, a, b, c, 1, 5)] = scale_row(rhs, inv_s15)

    stage_ops["after_B"] = len(g.nodes)

    cosets, z2_pairs, D_mat = build_v4_z2_transform()
    B_mat = [[B_rows[orders[i]].get(col, None) for col in range(6)] for i in range(24)]

    # Y_cols[col] = Q @ B[:, col] (purely +-1 butterflies!)
    Y_cols = [apply_Q_butterfly(g, [B_mat[i][col] for i in range(24)], cosets, z2_pairs) for col in range(6)]
    stage_ops["after_QB"] = len(g.nodes)

    # Z_cols[col] = D_mat @ Y_cols[col] (D_mat is super sparse: only ~50 nonzeros!)
    Z_cols = []
    for col in range(6):
        y = Y_cols[col]
        z = []
        for i in range(24):
            acc = None
            for j in range(24):
                v = int(D_mat[i, j])
                if v != 0 and y[j] is not None:
                    term = g.mul(g.const(Fraction(v)), y[j])
                    acc = term if acc is None else g.add(acc, term)
            z.append(acc)
        Z_cols.append(z)
    stage_ops["after_DQB"] = len(g.nodes)

    # G6_8[a, b] = Y_cols[a]^T Z_cols[b] = 8 * G6[a, b] (absorb 1/8 into 864 -> 108!)
    G6 = {}
    for a in range(6):
        for b in range(a, 6):
            acc = None
            for i in range(24):
                x = Y_cols[a][i]
                y = Z_cols[b][i]
                if x is not None and y is not None:
                    prod = g.mul(x, y)
                    acc = prod if acc is None else g.add(acc, prod)
            G6[(a, b)] = acc
    stage_ops["after_G6"] = len(g.nodes)

    # Helper to get G6(a, b) symmetrically
    def get_G(a, b):
        return G6[(a, b)] if a <= b else G6[(b, a)]

    # =========================================================================
    # Stage 3: Factored MHV + MHV-bar -> S_MHV = mhv_weight * (PT^dag G_6 PT)
    # =========================================================================
    pt_basis = [ch.cmul(inv_ang_chain(1, a, b), inv_ang_chain(b, c, 5)) for a, b, c in basis_perms]

    s4_terms = []
    for i in range(6):
        for j in range(i + 1, 6):
            s2 = g.mul(norm2_cache[(i, j)], norm2_cache[(i, j)])
            s4_terms.append(g.mul(s2, s2))
    cur = s4_terms
    while len(cur) > 1:
        cur = [g.add(cur[k], cur[k+1]) if k+1 < len(cur) else cur[k] for k in range(0, len(cur), 2)]
    sum_s4 = cur[0]
    mhv_weight = g.div(sum_s4, g.mul(norm2_cache[(0, 1)], norm2_cache[(0, 5)]))

    mhv_diag = [g.mul(G6[(a, a)], ch.cnorm2(pt_basis[a])) for a in range(6)]
    mhv_off = [g.mul(G6[(a, b)], ch.cre_dot(pt_basis[a], pt_basis[b])) for a in range(6) for b in range(a + 1, 6)]
    def sum_tree(lst):
        cur = list(lst)
        while len(cur) > 1:
            cur = [g.add(cur[k], cur[k+1]) if k+1 < len(cur) else cur[k] for k in range(0, len(cur), 2)]
        return cur[0]
    S_mhv = g.mul(mhv_weight, g.add(sum_tree(mhv_diag), g.mul(g.const(Fraction(2)), sum_tree(mhv_off))))
    stage_ops["after_MHV"] = len(g.nodes)

    # =========================================================================
    # Stage 4: Factorized 7x7 NMHV: Tr((D^dag G_6 D) * W)
    # =========================================================================
    # 7 channels:
    #   0: A (all 6 basis orderings)
    #   1..3: B_c for c = 2, 3, 4 (each appears in 2 basis orderings!)
    #   4..6: C_a for a = 2, 3, 4 (each appears in 2 basis orderings!)
    base_A = ch.cscale(inv_sqr_chain(5, 0, 1), inv_s3(5, 0, 1))
    base_B = {
        c: ch.cscale(ch.cmul(inv_ang_chain(c, 5, 0), inv_sand(c, 5, 0, 1)), inv_s3(c, 5, 0))
        for c in (2, 3, 4)
    }
    base_C = {
        a: ch.cscale(ch.cmul(inv_ang_chain(0, 1, a), inv_sand(a, 0, 1, 5)), inv_s3(0, 1, a))
        for a in (2, 3, 4)
    }

    # Build the 7 sparse columns of D (each column is a list of (basis_idx, complex_val))
    D_cols = [[] for _ in range(7)]
    for idx_o, (a, b, c) in enumerate(basis_perms):
        dA = ch.cmul(
            ch.cmul(base_A, inv_ang_chain(a, b, c)),
            ch.cmul(inv_sand(c, 5, 0, 1), inv_sand(a, 0, 1, 5)),
        )
        dB = ch.cmul(base_B[c], ch.cmul(inv_sqr_chain(1, a, b), inv_sand(0, c, 5, b)))
        dC = ch.cmul(base_C[a], ch.cmul(inv_sqr_chain(b, c, 5), inv_sand(0, 1, a, b)))
        D_cols[0].append((idx_o, dA))
        D_cols[1 + (c - 2)].append((idx_o, dB))
        D_cols[4 + (a - 2)].append((idx_o, dC))

    stage_ops["after_18_denoms"] = len(g.nodes)

    # Compute GD_cols[k] = G_6 @ D_cols[k] (6 complex entries per k in 0..6)
    # Wait: D_cols[1..6] each have ONLY 2 NONZERO ENTRIES!!
    # So G_6 @ D_cols[k] for k=1..6 takes only 6 * 2 * 2 = 24 real muls + 12 adds = 36 ops!!
    # And for k=0 (6 entries): 6 * 6 * 2 = 72 muls + 60 adds = 132 ops!
    # Total for GD_cols: 132 + 6 * 36 = 348 ops!
    GD_cols = []
    for k in range(7):
        col_res = []
        for i in range(6):
            acc = None
            for j, dval in D_cols[k]:
                term = ch.cscale(dval, get_G(i, j))
                acc = term if acc is None else ch.cadd(acc, term)
            col_res.append(acc)
        GD_cols.append(col_res)

    # Compute K_mat[p, q] = (D^dag G_6 D)[p, q] = sum_i conj(D[i, p]) * (GD)[i, q] for 0 <= p <= q < 7!
    # Note: K_mat is 7x7 Hermitian!
    # For p == q: REAL! K[p, p] = sum_i Re(conj(D[i, p]) * GD[i, p])
    # For p < q: COMPLEX! Since D_cols[p] has only 2 entries for p >= 1 (and 6 for p == 0),
    # compute conj(D[:, p])^T GD[:, q] using the SHORTER of D_cols[p] and D_cols[q]!
    # Wait: K[p, q] = conj(K[q, p]), so if len(D_cols[q]) < len(D_cols[p]), compute K[q, p] and conjugate!
    K_diag = {}
    K_off = {}
    for p in range(7):
        # Diagonal: real
        acc = None
        for i, dval in D_cols[p]:
            term = ch.cre_dot(dval, GD_cols[p][i])
            acc = term if acc is None else g.add(acc, term)
        K_diag[p] = acc
        for q in range(p + 1, 7):
            # Prefer iterating over shorter column!
            if len(D_cols[q]) < len(D_cols[p]):
                # K[p, q] = sum_i conj(D[i,p]) GD[i,q] = conj(sum_i conj(D[i,q]) GD[i,p])
                #         = sum_i D[i,q] * conj(GD[i,p])
                acc = None
                for i, dval in D_cols[q]:
                    term = ch.cmul_conj(dval, GD_cols[p][i])
                    acc = term if acc is None else ch.cadd(acc, term)
                K_off[(p, q)] = acc
            else:
                # K[p, q] = sum_i GD[i,q] * conj(D[i,p])
                acc = None
                for i, dval in D_cols[p]:
                    term = ch.cmul_conj(GD_cols[q][i], dval)
                    acc = term if acc is None else ch.cadd(acc, term)
                K_off[(p, q)] = acc

    stage_ops["after_K7"] = len(g.nodes)

    # Now build the 7x7 Hermitian numerator sum W = sum_{h=1}^{10} u(h) u(h)^dag
    # and contract Tr(K * W) = sum_p K_diag[p] W[p,p] + 2 * sum_{p<q} Re(K_off[p,q] * conj(W[p,q]))!
    # Wait: W[p, q] = sum_h u_p(h) * conj(u_q(h)), so Re(K[p,q] * W[q,p]) = Re(K[p,q] * conj(W[p,q]))!
    # Let's double check!
    # S_NMHV = sum_h (D u(h))^dag G_6 (D u(h)) = sum_h u(h)^dag (D^dag G_6 D) u(h)
    #        = sum_h sum_{p, q} conj(u_p(h)) K[p, q] u_q(h)
    #        = sum_p K[p,p] sum_h |u_p|^2 + 2 * sum_{p<q} Re(K[p,q] * sum_h u_q(h) conj(u_p(h)))
    #        = sum_p K[p,p] W_diag[p] + 2 * sum_{p<q} Re(K[p,q] * conj(W_off[p,q])) where W_off[p,q] = sum_h u_p conj(u_q)!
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
        for m in minus2:
            h[m] = -1
        nmhv_hels.append(tuple(h))

    W_diag = [None] * 7
    W_off = {} # (p, q) -> complex sum_h u_p(h) * conj(u_q(h))

    for hel in nmhv_hels:
        M_set = {i for i in range(6) if hel[i] == -1}
        P_set = {i for i in range(6) if hel[i] == 1}
        u = [None] * 7 # each entry is None, ("real", node), or ("cplx", (re, im))

        # u[0]: Channel A
        mA = sorted(M_set & {2, 3, 4})
        pA = sorted(P_set & {5, 0, 1})
        if len(mA) == 1 and len(pA) == 1:
            m, pl = mA[0], pA[0]
            ms = [x for x in (5, 0, 1) if x != pl]
            u[0] = ("cplx", sand4(m, ms[0], ms[1], pl))
        elif len(mA) == 2 and len(pA) == 2:
            u[0] = ("cplx", ang4_sqr4(mA[0], mA[1], pA[0], pA[1]))
        elif len(mA) == 0 and len(pA) == 0:
            u[0] = ("real", s501_4)

        # u[1..3]: Channel B_c for c in (2, 3, 4)
        for c in (2, 3, 4):
            ab = [x for x in (2, 3, 4) if x != c]
            mB = sorted(M_set & {c, 5, 0})
            pB = sorted(P_set & {1, ab[0], ab[1]})
            if len(mB) == 1 and len(pB) == 1:
                m, pl = mB[0], pB[0]
                ps = [x for x in (c, 5, 0) if x != m]
                u[1 + (c - 2)] = ("cplx", sand4(m, ps[0], ps[1], pl))
            elif len(mB) == 2 and len(pB) == 2:
                u[1 + (c - 2)] = ("cplx", ang4_sqr4(mB[0], mB[1], pB[0], pB[1]))

        # u[4..6]: Channel C_a for a in (2, 3, 4)
        for a in (2, 3, 4):
            bc = [x for x in (2, 3, 4) if x != a]
            mC = sorted(M_set & {0, 1, a})
            pC = sorted(P_set & {bc[0], bc[1], 5})
            if len(mC) == 1 and len(pC) == 1:
                m, pl = mC[0], pC[0]
                ps = [x for x in (0, 1, a) if x != m]
                u[4 + (a - 2)] = ("cplx", sand4(m, ps[0], ps[1], pl))
            elif len(mC) == 2 and len(pC) == 2:
                u[4 + (a - 2)] = ("cplx", ang4_sqr4(mC[0], mC[1], pC[0], pC[1]))

        # Accumulate W_diag and W_off
        for p in range(7):
            up = u[p]
            if up is None:
                continue
            dval = g.mul(up[1], up[1]) if up[0] == "real" else ch.cnorm2(up[1])
            W_diag[p] = dval if W_diag[p] is None else g.add(W_diag[p], dval)
            for q in range(p + 1, 7):
                uq = u[q]
                if uq is None:
                    continue
                if up[0] == "real" and uq[0] == "cplx":
                    prod = ch.cscale(ch.cconj(uq[1]), up[1])
                elif up[0] == "cplx" and uq[0] == "real":
                    prod = ch.cscale(up[1], uq[1])
                elif up[0] == "real" and uq[0] == "real":
                    prod = (g.mul(up[1], uq[1]), ch.zero)
                else:
                    prod = ch.cmul_conj(up[1], uq[1])
                W_off[(p, q)] = prod if (p, q) not in W_off else ch.cadd(W_off[(p, q)], prod)

    # Contract Tr(K * W)
    nmhv_diag = [g.mul(K_diag[p], W_diag[p]) for p in range(7) if W_diag[p] is not None]
    nmhv_off = [ch.cre_dot(K_off[(p, q)], W_off[(p, q)]) for (p, q) in sorted(W_off.keys())]
    S_nmhv = g.add(sum_tree(nmhv_diag), g.mul(g.const(Fraction(2)), sum_tree(nmhv_off)))
    stage_ops["after_NMHV"] = len(g.nodes)

    # Total S_6 = (864 / 8) * (S_mhv + S_nmhv) = 108 * (S_mhv + S_nmhv)!
    g.ret_id = g.mul(g.const(Fraction(108)), g.add(S_mhv, S_nmhv))

    raw_ops = g.op_count()
    print(f"Built raw n6_v4 DAG in {time.time()-t0:.2f}s. Stage node counts: {stage_ops}, raw_ops={raw_ops}")
    print(f"Sandwiches: {len(sand_cache)}, inv_sand: {len(inv_sand_cache)}, sand4: {len(sand_p4_cache)}, ang4_sqr4: {len(ang4_sqr4_cache)}")
    return g


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    dag = build_n6_v4()
    raw_ops = dag.op_count()
    t0 = time.time()
    opt = dag.optimize()
    p = os.path.join(out_dir, "n6_v4.slp")
    info = opt.emit(p, header="Team Thermo n=6 Round 1 v4 (V4/Z2 Butterfly C6 + 7x7 Factorized Super-BCFW)")
    print(f"n6_v4.slp: raw={raw_ops} -> opt={info['ops']} ops (saved {raw_ops - info['ops']}), deg={info['degree_bound']}, breakdown={info['breakdown']}, opt_time={time.time()-t0:.2f}s, sha256={info['sha256'][:12]}")
