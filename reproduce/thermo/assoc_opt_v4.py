#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
assoc_opt_v4.py — Upgrades over assoc_opt_v3:
  1. tree_distributive_factor_pass: flattens maximal add/sub trees (>=2 leaves)
     and factors common multiplicands across ANY >=2 single-use mul leaves
     (saving k-1 muls per factored group!).
  2. mul_neg_const_reuse_pass: inside mul trees with a constant leaf, also checks
     for negated semantic pairs (-pv) and absorbs the sign into the constant leaf.
  3. Iterates semantic_cse + hoist_assoc_v2 + distributive_factor_pass +
     tree_distributive_factor_pass + semantic_pair_reuse_pass to fixed point.
"""
import sys
from collections import Counter, defaultdict
from fractions import Fraction
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import semantic_cse as scse
import assoc_opt_v2 as aopt
import assoc_opt_v3 as aopt3

def build_signed_sum(op_map, items, next_id_box, target_lhs=None):
    """Build add/sub tree for list of (var, +1/-1). Returns root var name."""
    pos_l = [v for v, s in items if s == 1]
    neg_l = [v for v, s in items if s == -1]
    def bsum(lst, final_lhs=None):
        cur = list(lst)
        if len(cur) == 1:
            return cur[0]
        while len(cur) > 2:
            nxt = []
            for k in range(0, len(cur), 2):
                if k + 1 < len(cur):
                    nv = f"td{next_id_box[0]}"; next_id_box[0] += 1
                    op_map[nv] = ("add", [cur[k], cur[k+1]])
                    nxt.append(nv)
                else:
                    nxt.append(cur[k])
            cur = nxt
        root = final_lhs if final_lhs is not None else f"td{next_id_box[0]}"
        if final_lhs is None: next_id_box[0] += 1
        op_map[root] = ("add", [cur[0], cur[1]])
        return root

    if pos_l and neg_l:
        p = bsum(pos_l)
        n = bsum(neg_l)
        root = target_lhs if target_lhs is not None else f"td{next_id_box[0]}"
        if target_lhs is None: next_id_box[0] += 1
        op_map[root] = ("sub", [p, n])
        return root
    elif pos_l:
        if len(pos_l) == 1:
            if target_lhs is not None:
                # Shouldn't happen for >=2 items
                raise ValueError("single pos item")
            return pos_l[0]
        return bsum(pos_l, final_lhs=target_lhs)
    else:
        n = bsum(neg_l)
        root = target_lhs if target_lhs is not None else f"td{next_id_box[0]}"
        if target_lhs is None: next_id_box[0] += 1
        op_map[root] = ("neg", [n])
        return root

def tree_distributive_factor_pass(ops, ret_var, max_iters=200):
    """Flatten maximal add/sub trees and factor common variables from >=2 single-use mul leaves."""
    ops = list(ops)
    next_id_box = [5000000]
    for _ in range(max_iters):
        def_of = {lhs: (op, args) for lhs, op, args in ops}
        use_cnt = Counter()
        parent_ops = defaultdict(list)
        for lhs, op, args in ops:
            for a in args:
                use_cnt[a] += 1
                parent_ops[a].append((lhs, op))
        use_cnt[ret_var] += 1

        op_map = {lhs: (op, args) for lhs, op, args in ops}
        changed = False

        for lhs, op, args in ops:
            if op not in ("add", "sub"): continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] in ("add", "sub"):
                continue
            # Flatten maximal add/sub tree rooted at lhs
            leaves = []; internal = set(); stack = [(lhs, 1)]
            while stack:
                u, sgn = stack.pop()
                if u in def_of and def_of[u][0] in ("add", "sub") and (u == lhs or (use_cnt[u] == 1 and len(parent_ops[u]) == 1)):
                    internal.add(u)
                    ou, au = def_of[u]
                    stack.append((au[0], sgn))
                    stack.append((au[1], sgn if ou == "add" else -sgn))
                else:
                    leaves.append((u, sgn))
            if len(leaves) < 2: continue

            # Find single-use mul leaves and count factor occurrences
            fac_to_idxs = defaultdict(list)
            for idx, (u, sgn) in enumerate(leaves):
                if u in def_of and def_of[u][0] == "mul" and use_cnt[u] == 1:
                    a, b = def_of[u][1]
                    if a == b:
                        fac_to_idxs[a].append((idx, b))
                    else:
                        fac_to_idxs[a].append((idx, b))
                        fac_to_idxs[b].append((idx, a))

            # Pick factor with max number of distinct leaves (>= 2)
            best_fac = None; best_list = []
            for fac, lst in fac_to_idxs.items():
                if len(lst) > len(best_list):
                    best_fac = fac; best_list = lst
            if len(best_list) < 2:
                continue

            # Factor best_fac out of those leaves!
            picked_idxs = {idx for idx, _ in best_list}
            inner_items = [(other, leaves[idx][1]) for idx, other in best_list]
            rem_items = [leaves[idx] for idx in range(len(leaves)) if idx not in picked_idxs]

            # Remove internal nodes of old tree (except lhs) and the picked single-use mul leaves
            for u in internal:
                if u != lhs and u in op_map: del op_map[u]
            for idx in picked_idxs:
                u = leaves[idx][0]
                if u in op_map: del op_map[u]

            inner_sum = build_signed_sum(op_map, inner_items, next_id_box, target_lhs=None)
            if not rem_items:
                op_map[lhs] = ("mul", [best_fac, inner_sum])
            else:
                mv = f"td{next_id_box[0]}"; next_id_box[0] += 1
                op_map[mv] = ("mul", [best_fac, inner_sum])
                rem_items.append((mv, 1))
                build_signed_sum(op_map, rem_items, next_id_box, target_lhs=lhs)

            ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
            changed = True
            break
        if not changed:
            break
    return ops, ret_var

def full_opt_v4(header, ops, ret_var, verbose=True):
    cur_ops, cur_ret = ops, ret_var
    for rnd in range(8):
        n0 = len(cur_ops)
        _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
        n1 = len(cur_ops)
        cur_ops, cur_ret = aopt.hoist_assoc_v2(cur_ops, cur_ret)
        n2 = len(cur_ops)
        cur_ops, cur_ret = tree_distributive_factor_pass(cur_ops, cur_ret)
        n3 = len(cur_ops)
        cur_ops, cur_ret = aopt3.distributive_factor_pass(cur_ops, cur_ret)
        n4 = len(cur_ops)
        cur_ops, cur_ret = aopt3.semantic_pair_reuse_pass(cur_ops, cur_ret)
        n5 = len(cur_ops)
        if verbose:
            print(f"  v4 round {rnd}: {n0} -> scse {n1} -> assoc {n2} -> tree_dist {n3} -> dist {n4} -> sem_pair {n5}")
        if n5 == n0:
            break
    _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
    return header, cur_ops, cur_ret

if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r15_g015_b0123_p1_raw.slp')
    out_p = sys.argv[2] if len(sys.argv) > 2 else _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r15_v4test.slp')
    hdr, ops, ret = scse.parse_slp(p)
    print("Initial:", len(ops))
    hdr, opt_ops, opt_ret = full_opt_v4(hdr, ops, ret, verbose=True)
    sha = scse.write_slp(out_p, hdr, opt_ops, opt_ret)
    print(f"Final: {len(opt_ops)} ops, sha256={sha}")
