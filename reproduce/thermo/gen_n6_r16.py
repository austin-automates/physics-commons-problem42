#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 16 Deterministic Generator.
Upgrades over Round 15 (3,205 ops):
  1. Shared inv_ang(x, y) * rat_c(c_) across dA rows sharing c_ (cnt_c == 2),
     saving 1 full cmul (-6 ops) in after_dABC.
  2. Clean apply_LT (direct g.sub for negative-coeff LT rows, no redundant g.neg).
  3. Upgraded post-optimizer (assoc_opt_v4 + div_inline_pass for 1/x with <=2 mul uses
     + deep_mul_distributive_factor_pass), iterated to fixed point.
  4. Optimal ldl_perm=(0, 1, 2, 3) and best (bidx, p0) selection.
"""
import os, sys, builtins
from collections import Counter, defaultdict
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_n6_r15 as r15
import semantic_cse as sc
import assoc_opt_v2 as aopt2
import assoc_opt_v4 as aopt4

def div_inline_pass(ops, ret_var):
    """Replace inv = 1/x used <=2 times (only in muls) with direct a/x (-1 op each)."""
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
            if op == 'div' and args[0] == '1' and 1 <= use_cnt[lhs] <= 2:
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

def deep_mul_distributive_pass(ops, ret_var, max_iters=50):
    """Factor a common multiplicand reachable through single-use mul trees inside an add/sub tree."""
    ops = list(ops)
    next_id_box = [7000000]
    for _ in range(max_iters):
        def_of = {lhs: (op, args) for lhs, op, args in ops}
        use_cnt = Counter(); parent_ops = defaultdict(list)
        for lhs, op, args in ops:
            for a in args:
                use_cnt[a] += 1; parent_ops[a].append((lhs, op))
        use_cnt[ret_var] += 1
        op_map = {lhs: (op, args) for lhs, op, args in ops}
        changed = False
        for lhs, op, args in ops:
            if op not in ('add', 'sub'): continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] in ('add', 'sub'):
                continue
            leaves = []; internal = set(); stack = [(lhs, 1)]
            while stack:
                u, sgn = stack.pop()
                if u in def_of and def_of[u][0] in ('add', 'sub') and (u == lhs or (use_cnt[u] == 1 and len(parent_ops[u]) == 1)):
                    internal.add(u)
                    ou, au = def_of[u]
                    stack.append((au[0], sgn))
                    stack.append((au[1], sgn if ou == 'add' else -sgn))
                else:
                    leaves.append((u, sgn))
            if len(leaves) < 2: continue
            # Flatten single-use mul trees for each single-use mul leaf
            leaf_facs = {}
            fac_to_idxs = defaultdict(list)
            for idx, (u, sgn) in enumerate(leaves):
                if u in def_of and def_of[u][0] == 'mul' and use_cnt[u] == 1:
                    facs = []; m_int = []; st = [u]
                    while st:
                        x = st.pop()
                        if x in def_of and def_of[x][0] == 'mul' and (x == u or use_cnt[x] == 1):
                            m_int.append(x); st.extend(def_of[x][1])
                        else:
                            facs.append(x)
                    leaf_facs[idx] = (facs, m_int)
                    for f in set(facs): fac_to_idxs[f].append(idx)
            best_fac = None; best_idxs = []
            for f, idxs in fac_to_idxs.items():
                if len(idxs) > len(best_idxs):
                    best_fac = f; best_idxs = idxs
            if len(best_idxs) < 2: continue
            # Rebuild each picked leaf without one copy of best_fac
            picked = set(best_idxs)
            for u in internal:
                if u != lhs and u in op_map: del op_map[u]
            inner_items = []
            for idx in best_idxs:
                facs, m_int = leaf_facs[idx]
                for x in m_int:
                    if x in op_map: del op_map[x]
                rem_f = list(facs); rem_f.remove(best_fac)
                cur = rem_f[0]
                for f in rem_f[1:]:
                    nv = f'dm{next_id_box[0]}'; next_id_box[0] += 1
                    op_map[nv] = ('mul', [cur, f]); cur = nv
                inner_items.append((cur, leaves[idx][1]))
            rem_items = [leaves[i] for i in range(len(leaves)) if i not in picked]
            inner_sum = aopt4.build_signed_sum(op_map, inner_items, next_id_box, target_lhs=None)
            if not rem_items:
                op_map[lhs] = ('mul', [best_fac, inner_sum])
            else:
                mv = f'dm{next_id_box[0]}'; next_id_box[0] += 1
                op_map[mv] = ('mul', [best_fac, inner_sum])
                rem_items.append((mv, 1))
                aopt4.build_signed_sum(op_map, rem_items, next_id_box, target_lhs=lhs)
            ops = aopt2.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
            changed = True
            break
        if not changed: break
    return ops, ret_var

def full_opt_r16(hdr, ops, ret, verbose=False):
    cur_ops, cur_ret = ops, ret
    for rnd in range(4):
        n0 = len(cur_ops)
        hdr, cur_ops, cur_ret = aopt4.full_opt_v4(hdr, cur_ops, cur_ret, verbose=verbose)
        cur_ops, cur_ret = deep_mul_distributive_pass(cur_ops, cur_ret)
        cur_ops, cur_ret = div_inline_pass(cur_ops, cur_ret)
        if len(cur_ops) == n0: break
    return hdr, cur_ops, cur_ret

def build_r16_module():
    patched_src = None
    orig_compile = compile
    def hook_compile(s, filename, mode, *a, **kw):
        nonlocal patched_src
        if filename == 'gen_n6_r15_core.py':
            patched_src = s
        return orig_compile(s, filename, mode, *a, **kw)
    builtins.compile = hook_compile
    r15.build_r15_module()
    builtins.compile = orig_compile

    # 1. Clean apply_LT (no redundant g.neg on single negative-coeff rows)
    new_apply_LT = '''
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
'''

    # 2. Share inv_ang(x, y) * rat_c(c_) across dA rows sharing c_ (when c_ != c0 and cnt_c == 2)!
    old_da_block = '''            if len(rem_num) == 1 and len(rem_den) == 1:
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
            if a != a0: dA = ch.cmul(dA, rat_a(a))'''

    new_da_block = '''            if len(rem_num) == 1 and len(rem_den) == 1:
                u, v = rem_num[0]; x, y = rem_den[0]
                if u > v: u, v = v, u; sgn_e = -sgn_e
                if x > y: x, y = y, x; sgn_e = -sgn_e
                # Share inv_ang(x, y) * rat_c(c_) across rows sharing (x, y, c_)!
                if c_ != c0 and cnt_c[c_] == 2:
                    key_ir = (x, y, c_)
                    if key_ir not in _inv_ang_ratc_cache:
                        _inv_ang_ratc_cache[key_ir] = cmul_u(inv_ang(x, y), rat_c(c_))
                    dA = cmul_u(ang(u, v), _inv_ang_ratc_cache[key_ir])
                    if sgn_e < 0: dA = ch.cneg(dA)
                    if a != a0: dA = ch.cmul(dA, rat_a(a))
                elif a != a0 and cnt_a[a] == 2:
                    key_ia = (x, y, a)
                    if key_ia not in _inv_ang_rata_cache:
                        _inv_ang_rata_cache[key_ia] = cmul_u(inv_ang(x, y), rat_a(a))
                    dA = cmul_u(ang(u, v), _inv_ang_rata_cache[key_ia])
                    if sgn_e < 0: dA = ch.cneg(dA)
                    if c_ != c0: dA = ch.cmul(dA, rat_c(c_))
                else:
                    ang_rat = cmul_u(ang(u, v), inv_ang(x, y))
                    if sgn_e < 0: ang_rat = ch.cneg(ang_rat)
                    dA = ang_rat
                    if c_ != c0: dA = ch.cmul(dA, rat_c(c_))
                    if a != a0: dA = ch.cmul(dA, rat_a(a))
            else:
                for u, v in rem_num:
                    ang_rat = cmul_u(ang_rat, ang(u, v))
                for u, v in rem_den:
                    ang_rat = cmul_u(ang_rat, inv_ang(u, v))
                if sgn_e < 0: ang_rat = ch.cneg(ang_rat)
                dA = ang_rat
                if c_ != c0: dA = ch.cmul(dA, rat_c(c_))
                if a != a0: dA = ch.cmul(dA, rat_a(a))'''

    assert old_da_block in patched_src, 'old_da_block not found'
    src = patched_src.replace(
        '    dA_list = []; dB_list = []; dC_list = []; V_basis_map = {}',
        '    dA_list = []; dB_list = []; dC_list = []; V_basis_map = {}; _inv_ang_ratc_cache = {}; _inv_ang_rata_cache = {}', 1
    ).replace(old_da_block, new_da_block, 1)
    src = new_apply_LT + '\n' + src.replace('apply_LT(g,', 'apply_LT_clean(g,')

    ns = {'__file__': _p42_os.path.join(_P42_REPRO, 'thermo', 'gen_n6_r14_v2.py')}
    exec(orig_compile(src, 'gen_n6_r16_core.py', 'exec'), ns)
    return ns

def main():
    ns = build_r16_module()
    cands = [
        ((0, 1, 5), (0, 1, 2, 3), 1, (0, 1, 2, 3)),
        ((0, 1, 5), (0, 1, 4, 5), 0, (0, 1, 2, 3)),
        ((0, 1, 5), (0, 1, 2, 3), 1, (1, 2, 0, 3)),
    ]
    best = None
    for gauge, bidx, p0, perm in cands:
        dag, counts = ns['build_n6_r12_phi'](*gauge, basis_idx=bidx, ldl_perm=perm, p0=p0, hel_mask=0)
        raw_p = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r16_raw.slp')
        info = dag.optimize().emit(raw_p, header=f'Team Thermo n=6 R16 {gauge} {bidx} p0={p0} {perm}')
        hdr, ops, ret = sc.parse_slp(raw_p)
        hdr, opt_ops, opt_ret = full_opt_r16(hdr, ops, ret, verbose=False)
        print(f'Cand {gauge} {bidx} p0={p0} {perm}: raw={info["ops"]} -> opt={len(opt_ops)} | dABC={counts["after_dABC"]} U4={counts["after_U4"]}')
        if best is None or len(opt_ops) < best[0]:
            best = (len(opt_ops), hdr, opt_ops, opt_ret, counts, (gauge, bidx, p0, perm))

    n_ops, hdr, opt_ops, opt_ret, counts, cfg = best
    out_r16 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r16.slp')
    out_n6 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6.slp')
    sha1 = sc.write_slp(out_r16, hdr, opt_ops, opt_ret)
    sha2 = sc.write_slp(out_n6, hdr, opt_ops, opt_ret)
    assert sha1 == sha2
    print(f'\nBEST R16 {cfg}: {n_ops} ops, sha256={sha2}')
    print('Stage counts (raw):', counts)

if __name__ == '__main__':
    main()