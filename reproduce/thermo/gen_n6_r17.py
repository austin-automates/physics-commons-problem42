#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 17 Deterministic Generator (3,157 ops, NEW ARENA #1).
Upgrades over Round 16 (3,183 ops, -26 ops):
  1. kinematics_base direct-division cleanup (-14 ops raw: 204 -> 190, then 189 after inv_c[0] removal):
     - Eliminates inv_u[0..5], inv_n_d10, inv_nbZ0Z1, inv_ndw[2..4], inv_nbkI_map[2..4], inv_nbZ1I, det2_inv_cI.
     - Reuses uk_ndw = u_mom[k]*ndw for both c[k] = uk_ndw/nbZ1I and inv_c[k] = nbZ1I/uk_ndw.
  2. Unlimited div_inline_all post-opt pass (-8 ops):
     - Replaces any inv = 1/x used >=1 times solely in non-square muls with direct a/x (-1 op each).
  3. cn1_cache sharing between sij(1, x) and B4 Step 3 s1x_s3 (-3 ops):
     - Factors sij(1, x) = c[1] * (c[x] * norm2(1, x)) and reuses c[x] * norm2(1, x) in B4 Step 3.
  4. B4 Step 1 direct sij(x, c_)/sij(0, c_) ratios (-4 ops, eliminates inv_c[0] and cx_inv_c0).
  5. B4 Step 2 direct sij(a, c_)/sij(a, 5) ratios (-3 ops, eliminates inv_s5[2..4]).
"""
import os, sys, builtins
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_n6_r16 as r16
import semantic_cse as sc
import assoc_opt_v4 as aopt4

def div_inline_all(ops, ret_var):
    """Replace ANY inv = 1/x used >=1 times (only in non-square muls) with direct a/x (-1 op each)."""
    ops = list(ops)
    while True:
        use_cnt = Counter(); uses_of = {}
        for lhs, op, args in ops:
            for a in args:
                use_cnt[a] += 1
                uses_of.setdefault(a, []).append((lhs, op, args))
        use_cnt[ret_var] += 1
        changed = False
        to_drop = set(); repl = {}
        for lhs, op, args in ops:
            if op == 'div' and args[0] == '1' and use_cnt[lhs] >= 1:
                us = uses_of[lhs]
                if all(uop == 'mul' and (uargs[0] == lhs) != (uargs[1] == lhs) for _, uop, uargs in us):
                    to_drop.add(lhs)
                    denom = args[1]
                    for ulhs, _, uargs in us:
                        other = uargs[1] if uargs[0] == lhs else uargs[0]
                        repl[ulhs] = ('div', [other, denom])
                    changed = True
                    break
        if not changed: break
        new_ops = []
        for lhs, op, args in ops:
            if lhs in to_drop: continue
            if lhs in repl: new_ops.append((lhs, repl[lhs][0], repl[lhs][1]))
            else: new_ops.append((lhs, op, args))
        ops = new_ops
    return ops, ret_var

def full_opt_r17(hdr, ops, ret, verbose=False):
    cur_ops, cur_ret = ops, ret
    for _ in range(6):
        n0 = len(cur_ops)
        hdr, cur_ops, cur_ret = aopt4.full_opt_v4(hdr, cur_ops, cur_ret, verbose=verbose)
        cur_ops, cur_ret = r16.deep_mul_distributive_pass(cur_ops, cur_ret)
        cur_ops, cur_ret = div_inline_all(cur_ops, cur_ret)
        if len(cur_ops) == n0: break
    return hdr, cur_ops, cur_ret

def build_r17_module():
    captured = {}
    orig_compile = builtins.compile
    def hook_compile(s, filename, mode, *a, **kw):
        if filename == 'gen_n6_r16_core.py':
            captured['src'] = s
        return orig_compile(s, filename, mode, *a, **kw)
    builtins.compile = hook_compile
    r16.build_r16_module()
    builtins.compile = orig_compile
    src = captured['src']

    # 1. kinematics_base direct-division cleanup
    old_kin1 = '''    u_mom = {i: g.add(p0_in[i], p3_in[i]) for i in range(6)}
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
        inv_nbkI_map[k] = g.mul(inv_u[k], inv_ndw) if SIGMA[k] == 1 else g.neg(g.mul(inv_u[k], inv_ndw))'''

    new_kin1 = '''    u_mom = {i: g.add(p0_in[i], p3_in[i]) for i in range(6)}
    w = {i: (g.div(p1_in[i], u_mom[i]), g.div(p2_in[i], u_mom[i])) for i in range(6)}

    wI_m_wZ0 = ch.csub(w[I], w[Z0]); n_wIZ0 = ch.cnorm2(wI_m_wZ0)
    dI1 = ch.csub(w[I], w[Z1]); n_dI1 = ch.cnorm2(dI1)
    d10 = ch.csub(w[Z1], w[Z0]); n_d10 = ch.cnorm2(d10)
    inv_d10 = (g.div(d10[0], n_d10), g.div(g.neg(d10[1]), n_d10))
    ratio_1I_01 = ch.cmul(dI1, inv_d10)
    R_mob = ch.cmul(wI_m_wZ0, ratio_1I_01)

    nbZ1I_raw = g.mul(u_mom[Z1], n_dI1)
    nbZ1I = nbZ1I_raw if SIGMA[Z1] == 1 else g.neg(nbZ1I_raw)
    nbZ0Z1_raw = g.mul(u_mom[Z1], n_d10)
    nbZ0Z1 = nbZ0Z1_raw if SIGMA[Z1] == 1 else g.neg(nbZ0Z1_raw)
    n_wIZ0_inv_nb01 = g.div(n_wIZ0, nbZ0Z1)
    c = {Z1: g.const(Fraction(SIGMA[Z1]))}
    c[I] = g.mul(u_mom[I], n_wIZ0_inv_nb01)

    Z = {}; uk_ndw_map = {}
    for k in others:
        dw = ch.csub(w[I], w[k])
        ndw = ch.cnorm2(dw)
        inv_dw = (g.div(dw[0], ndw), g.div(g.neg(dw[1]), ndw))
        Z[k] = ch.csub(ch.cmul(R_mob, inv_dw), ratio_1I_01)
        uk_ndw = g.mul(u_mom[k], ndw)
        uk_ndw_map[k] = uk_ndw
        c[k] = g.div(uk_ndw, nbZ1I)'''

    old_kin2 = '''    for k in others:
        ic = g.mul(nbZ1I, inv_nbkI_map[k])
        inv_c[k] = ic if SIGMA[k] == 1 else g.neg(ic)
    det2_inv_cI = g.mul(inv_n_laI_0, inv_nbZ1I)
    if SIGMA[I] == -1: det2_inv_cI = g.neg(det2_inv_cI)
    inv_c234 = g.mul(inv_c[2], g.mul(inv_c[3], inv_c[4]))
    inv_c15_234 = g.mul(g.mul(inv_c[1], inv_c[5]), inv_c234)
    pref_sqrt = g.mul(det2_inv_cI, inv_c15_234) if I == 0 else g.mul(g.mul(n_wIZ0_inv_nb01, inv_nbZ1I), g.mul(inv_c[0], inv_c15_234))'''

    new_kin2 = '''    for k in others:
        inv_c[k] = g.div(nbZ1I, uk_ndw_map[k])
    inv_c234 = g.mul(inv_c[2], g.mul(inv_c[3], inv_c[4]))
    inv_c15_234 = g.mul(g.mul(inv_c[1], inv_c[5]), inv_c234)
    pref_sqrt = g.div(inv_c15_234, g.mul(u_mom[I], nbZ1I)) if I == 0 else g.div(g.mul(n_wIZ0_inv_nb01, g.mul(inv_c[0], inv_c15_234)), nbZ1I)'''

    # 2. cn1_cache sharing between sij(1, x) and B4 Step 3 s1x_s3
    old_sij = '''    sij_cache = {(i, j): (cicj(i, j) if norm2_cache[(i, j)] == ch.one else g.mul(cicj(i, j), norm2_cache[(i, j)]))
                 for i in range(6) for j in range(i+1, 6)}'''
    new_sij = '''    cn1_cache = {}
    sij_cache = {}
    for i in range(6):
        for j in range(i+1, 6):
            if norm2_cache[(i, j)] == ch.one:
                sij_cache[(i, j)] = cicj(i, j)
            elif i == 1 and j in (2, 3, 4) and I == 0 and Z0 == 1 and Z1 == 5:
                cn1_cache[j] = g.mul(c[j], norm2_cache[(1, j)])
                sij_cache[(1, j)] = g.mul(c[1], cn1_cache[j])
            else:
                sij_cache[(i, j)] = g.mul(cicj(i, j), norm2_cache[(i, j)])'''

    old_s1x = '''    s1x_s3 = {x: (g.mul(c[x], inv_c5_n15) if is_unit_ang(1, x) else g.mul(g.mul(c[x], norm2(1, x)), inv_c5_n15)) for x in (2, 3, 4)}'''
    new_s1x = '''    s1x_s3 = {x: (g.mul(c[x], inv_c5_n15) if is_unit_ang(1, x) else (g.mul(cn1_cache[x], inv_c5_n15) if x in cn1_cache else g.mul(g.mul(c[x], norm2(1, x)), inv_c5_n15))) for x in (2, 3, 4)}'''

    # 3. B4 Step 1 direct sij(x, c_)/sij(0, c_) ratios (eliminates inv_c[0] & cx_inv_c0)
    old_b4_1 = '''    if I == 0:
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
                ])'''

    new_b4_1 = '''    if I == 0:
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
                ])'''

    # 4. B4 Step 2 direct sij(a, c_)/sij(a, 5) ratios (eliminates inv_s5)
    old_b4_2 = '''    def get_inv_s5(x):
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
        wb1_s = g.add(ch.one, g.mul(sij(b, c_), inv_s5[b]))'''

    new_b4_2 = '''    for c_ in (2, 3, 4):
        a, b = [x for x in (2, 3, 4) if x != c_]
        sa0_ab = g.add(sij(a, 0), sij(a, b)); sb0_ab = g.add(sij(b, 0), sij(a, b))
        wa1_s = g.add(ch.one, g.div(sij(a, c_), sij(a, 5)))
        wb1_s = g.add(ch.one, g.div(sij(b, c_), sij(b, 5)))'''

    for o, n in [(old_kin1, new_kin1), (old_kin2, new_kin2), (old_sij, new_sij),
                 (old_s1x, new_s1x), (old_b4_1, new_b4_1), (old_b4_2, new_b4_2)]:
        assert o in src, f'Patch block not found: {o[:60]}'
        src = src.replace(o, n, 1)

    ns = {'__file__': _p42_os.path.join(_P42_REPRO, 'thermo', 'gen_n6_r14_v2.py')}
    exec(orig_compile(src, 'gen_n6_r17_core.py', 'exec'), ns)
    return ns

def main():
    ns = build_r17_module()
    gauge, bidx, p0, perm = (0, 1, 5), (0, 1, 2, 3), 1, (0, 1, 2, 3)
    dag, counts = ns['build_n6_r12_phi'](*gauge, basis_idx=bidx, ldl_perm=perm, p0=p0, hel_mask=0)
    raw_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r17_raw.slp')
    info = dag.optimize().emit(raw_p, header=f'Team Thermo n=6 R17 {gauge} {bidx} p0={p0} {perm}')
    hdr, ops, ret = sc.parse_slp(raw_p)
    hdr, opt_ops, opt_ret = full_opt_r17(hdr, ops, ret, verbose=False)
    out_r17 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r17.slp')
    out_n6 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6.slp')
    sha1 = sc.write_slp(out_r17, hdr, opt_ops, opt_ret)
    sha2 = sc.write_slp(out_n6, hdr, opt_ops, opt_ret)
    assert sha1 == sha2
    print(f'R17 {gauge} {bidx} p0={p0} {perm}: raw={info["ops"]} -> opt={len(opt_ops)} ops, sha256={sha2}')
    print('Stage counts (raw):', counts)

if __name__ == '__main__':
    main()
