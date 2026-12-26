import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
import sys
from collections import Counter, defaultdict
from fractions import Fraction
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import semantic_cse as scse
import assoc_opt_v2 as aopt

def distributive_factor_pass(ops, ret_var):
    """Factor single-use a*b +- a*c -> a*(b +- c), and fold single-use mul(c1, mul(c2, x))."""
    ops = list(ops)
    next_id = 3000000
    changed = True
    while changed:
        changed = False
        def_of = {lhs: (op, args) for lhs, op, args in ops}
        use_cnt = Counter()
        for lhs, op, args in ops:
            for a in args: use_cnt[a] += 1
        use_cnt[ret_var] += 1
        op_map = {lhs: (op, args) for lhs, op, args in ops}

        # 1. Single-use distributive factoring
        for lhs, op, args in ops:
            if op in ("add", "sub"):
                x, y = args
                if x in def_of and y in def_of and use_cnt[x] == 1 and use_cnt[y] == 1 and x != y:
                    ox, ax = def_of[x]; oy, ay = def_of[y]
                    if ox == "mul" and oy == "mul":
                        common = None
                        for u in ax:
                            if u in ay:
                                common = u; break
                        if common is not None:
                            rx = ax[1] if ax[0] == common else ax[0]
                            ry = ay[1] if ay[0] == common else ay[0]
                            nv = f"df{next_id}"; next_id += 1
                            op_map[nv] = (op, [rx, ry])
                            op_map[lhs] = ("mul", [common, nv])
                            del op_map[x]; del op_map[y]
                            ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                            changed = True
                            break
        if changed: continue

        # 2. Constant-mul absorption: mul(c1, mul(c2, x)) when inner is single-use
        for lhs, op, args in ops:
            if op == "mul":
                a, b = args
                c1 = scse.parse_const(a); c2 = scse.parse_const(b)
                if c1 is not None and b in def_of and use_cnt[b] == 1 and def_of[b][0] == "mul":
                    ba, bb = def_of[b][1]
                    bc1 = scse.parse_const(ba); bc2 = scse.parse_const(bb)
                    if bc1 is not None:
                        op_map[lhs] = ("mul", [scse.fmt_const(c1 * bc1), bb])
                        del op_map[b]
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        changed = True; break
                    elif bc2 is not None:
                        op_map[lhs] = ("mul", [scse.fmt_const(c1 * bc2), ba])
                        del op_map[b]
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        changed = True; break
                elif c2 is not None and a in def_of and use_cnt[a] == 1 and def_of[a][0] == "mul":
                    aa, ab = def_of[a][1]
                    ac1 = scse.parse_const(aa); ac2 = scse.parse_const(ab)
                    if ac1 is not None:
                        op_map[lhs] = ("mul", [scse.fmt_const(c2 * ac1), ab])
                        del op_map[a]
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        changed = True; break
                    elif ac2 is not None:
                        op_map[lhs] = ("mul", [scse.fmt_const(c2 * ac2), aa])
                        del op_map[a]
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        changed = True; break
    return ops, ret_var

def semantic_pair_reuse_pass(ops, ret_var, max_iters=100):
    """Inside >=3-leaf mul and add/sub trees, check if ANY pair evaluates to +-v(e) for an earlier node e!"""
    ops = list(ops)
    next_id = 4000000
    P0, P1, P2 = scse.PRIMES
    for it in range(max_iters):
        vals, envs, inputs = scse.eval_slp_3prime(ops, seed=12345)
        def get_v(tok):
            if tok in vals: return vals[tok]
            if tok in envs[0]: return tuple(envs[pi][tok] for pi in range(3))
            f = scse.parse_const(tok)
            return tuple(scse.frac_mod(f, p) for p in scse.PRIMES)

        pos_of = {lhs: i for i, (lhs, _, _) in enumerate(ops)}
        def_of = {lhs: (op, args) for lhs, op, args in ops}
        use_cnt = Counter()
        parent_ops = defaultdict(list)
        for lhs, op, args in ops:
            for a in args:
                use_cnt[a] += 1
                parent_ops[a].append((lhs, op))
        use_cnt[ret_var] += 1

        # Map 3-prime tuple -> earliest node name
        val_to_node = {}
        for lhs, _, _ in ops:
            v = vals[lhs]
            if v not in val_to_node: val_to_node[v] = lhs

        found = False
        op_map = {lhs: (op, args) for lhs, op, args in ops}

        # Check mul trees >= 3 leaves
        for lhs, op, args in ops:
            if op != "mul": continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] == "mul":
                continue
            leaves = []; internal = set(); stack = [lhs]
            while stack:
                u = stack.pop()
                if u in def_of and def_of[u][0] == "mul" and (u == lhs or (use_cnt[u] == 1 and len(parent_ops[u]) == 1)):
                    internal.add(u)
                    au = def_of[u][1]
                    stack.append(au[0]); stack.append(au[1])
                else:
                    leaves.append(u)
            if len(leaves) < 3: continue
            lvals = [get_v(u) for u in leaves]
            for i in range(len(leaves)):
                for j in range(i + 1, len(leaves)):
                    pv = tuple((lvals[i][k] * lvals[j][k]) % scse.PRIMES[k] for k in range(3))
                    ex = val_to_node.get(pv)
                    if ex is not None and ex not in internal and pos_of[ex] < pos_of[lhs]:
                        new_leaves = [leaves[idx] for idx in range(len(leaves)) if idx not in (i, j)]
                        new_leaves.append(ex)
                        for u in internal:
                            if u != lhs and u in op_map: del op_map[u]
                        cur = new_leaves
                        while len(cur) > 2:
                            nxt = []
                            for k in range(0, len(cur), 2):
                                if k + 1 < len(cur):
                                    nv = f"sp{next_id}"; next_id += 1
                                    op_map[nv] = ("mul", [cur[k], cur[k+1]])
                                    nxt.append(nv)
                                else:
                                    nxt.append(cur[k])
                            cur = nxt
                        op_map[lhs] = ("mul", [cur[0], cur[1]])
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        found = True
                        break
                if found: break
            if found: break
        if found: continue

        # Check add/sub trees >= 3 leaves
        for lhs, op, args in ops:
            if op not in ("add", "sub"): continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] in ("add", "sub"):
                continue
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
            if len(leaves) < 3: continue
            lvals = [get_v(u) for u, _ in leaves]
            for i in range(len(leaves)):
                for j in range(i + 1, len(leaves)):
                    si, sj = leaves[i][1], leaves[j][1]
                    sv = tuple((si * lvals[i][k] + sj * lvals[j][k]) % scse.PRIMES[k] for k in range(3))
                    nsv = tuple((-x) % scse.PRIMES[k] for k, x in enumerate(sv))
                    ex = val_to_node.get(sv); ex_s = 1
                    if ex is None or ex in internal or pos_of[ex] >= pos_of[lhs]:
                        ex = val_to_node.get(nsv); ex_s = -1
                    if ex is not None and ex not in internal and pos_of[ex] < pos_of[lhs]:
                        new_leaves = [leaves[idx] for idx in range(len(leaves)) if idx not in (i, j)]
                        new_leaves.append((ex, ex_s))
                        for u in internal:
                            if u != lhs and u in op_map: del op_map[u]
                        pos_l = [v for v, s in new_leaves if s == 1]
                        neg_l = [v for v, s in new_leaves if s == -1]
                        def build_sum(lst):
                            nonlocal next_id
                            cur = list(lst)
                            while len(cur) > 1:
                                nxt = []
                                for k in range(0, len(cur), 2):
                                    if k + 1 < len(cur):
                                        nv = f"sp{next_id}"; next_id += 1
                                        op_map[nv] = ("add", [cur[k], cur[k+1]])
                                        nxt.append(nv)
                                    else:
                                        nxt.append(cur[k])
                                cur = nxt
                            return cur[0]
                        if pos_l and neg_l:
                            op_map[lhs] = ("sub", [build_sum(pos_l), build_sum(neg_l)])
                        elif pos_l:
                            cur = list(pos_l)
                            while len(cur) > 2:
                                nxt = []
                                for k in range(0, len(cur), 2):
                                    if k + 1 < len(cur):
                                        nv = f"sp{next_id}"; next_id += 1
                                        op_map[nv] = ("add", [cur[k], cur[k+1]])
                                        nxt.append(nv)
                                    else:
                                        nxt.append(cur[k])
                                cur = nxt
                            op_map[lhs] = ("add", [cur[0], cur[1]])
                        else:
                            op_map[lhs] = ("neg", [build_sum(neg_l)])
                        ops = aopt.topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)
                        found = True
                        break
                if found: break
            if found: break
        if not found:
            break
    return ops, ret_var

def full_opt_v3(header, ops, ret_var, verbose=True):
    cur_ops, cur_ret = ops, ret_var
    for rnd in range(6):
        n0 = len(cur_ops)
        _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
        n1 = len(cur_ops)
        cur_ops, cur_ret = aopt.hoist_assoc_v2(cur_ops, cur_ret)
        n2 = len(cur_ops)
        cur_ops, cur_ret = distributive_factor_pass(cur_ops, cur_ret)
        n3 = len(cur_ops)
        cur_ops, cur_ret = semantic_pair_reuse_pass(cur_ops, cur_ret)
        n4 = len(cur_ops)
        if verbose:
            print(f"  v3 round {rnd}: {n0} -> scse {n1} -> assoc {n2} -> dist {n3} -> sem_pair {n4}")
        if n4 == n0:
            break
    _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
    return header, cur_ops, cur_ret

if __name__ == "__main__":
    header, ops, ret_var = scse.parse_slp(_p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r12_raw.slp'))
    print("Initial raw:", len(ops))
    header, ops_out, ret_out = full_opt_v3(header, ops, ret_var, verbose=True)
    print("Final:", len(ops_out))
    out_path = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r13_test.slp')
    scse.write_slp(out_path, header, ops_out, ret_out)
