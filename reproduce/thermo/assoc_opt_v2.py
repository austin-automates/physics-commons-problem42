import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
import sys
from collections import Counter, defaultdict
from fractions import Fraction
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import semantic_cse as scse

def topo_sort_ops(ops, ret_var):
    op_map = {lhs: (op, args) for lhs, op, args in ops}
    visited = set()
    out = []
    def visit(u):
        if u in visited or u not in op_map: return
        visited.add(u)
        op, args = op_map[u]
        for a in args: visit(a)
        out.append((u, op, args))
    visit(ret_var)
    return out

def hoist_assoc_v2(ops, ret_var, max_iters=500):
    ops = list(ops)
    next_id = 2000000

    for it in range(max_iters):
        def_of = {lhs: (op, args) for lhs, op, args in ops}
        pos_of = {lhs: i for i, (lhs, _, _) in enumerate(ops)}
        use_cnt = Counter()
        parent_ops = defaultdict(list)
        for lhs, op, args in ops:
            for a in args:
                use_cnt[a] += 1
                parent_ops[a].append((lhs, op))
        use_cnt[ret_var] += 1

        # Build index of ALL existing 2-operand mul and add/sub nodes!
        existing_mul = {}
        existing_add = {} # (a, b, rs) -> (lhs, sign_of_a) where lhs = sign_of_a * (a + rs*b)
        for lhs, op, args in ops:
            if op == "mul":
                a, b = (args[0], args[1]) if args[0] <= args[1] else (args[1], args[0])
                if (a, b) not in existing_mul:
                    existing_mul[(a, b)] = lhs
            elif op == "add":
                a, b = (args[0], args[1]) if args[0] <= args[1] else (args[1], args[0])
                if (a, b, 1) not in existing_add:
                    existing_add[(a, b, 1)] = (lhs, 1)
            elif op == "sub":
                x, y = args[0], args[1]
                if x < y:
                    if (x, y, -1) not in existing_add:
                        existing_add[(x, y, -1)] = (lhs, 1)
                elif y < x:
                    if (y, x, -1) not in existing_add:
                        existing_add[(y, x, -1)] = (lhs, -1)

        # 1. Extract maximal mul trees (>= 3 leaves)
        mul_trees = {}
        mul_pair_trees = defaultdict(list)
        for lhs, op, args in ops:
            if op != "mul": continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] == "mul":
                continue
            leaves = []
            internal = set()
            stack = [lhs]
            while stack:
                u = stack.pop()
                if u in def_of and def_of[u][0] == "mul" and (u == lhs or (use_cnt[u] == 1 and len(parent_ops[u]) == 1)):
                    internal.add(u)
                    au = def_of[u][1]
                    stack.append(au[0]); stack.append(au[1])
                else:
                    leaves.append(u)
            if len(leaves) >= 3:
                mul_trees[lhs] = (leaves, internal)
                seen = set()
                for i in range(len(leaves)):
                    for j in range(i + 1, len(leaves)):
                        a, b = (leaves[i], leaves[j]) if leaves[i] <= leaves[j] else (leaves[j], leaves[i])
                        if (a, b) not in seen:
                            seen.add((a, b))
                            mul_pair_trees[(a, b)].append(lhs)

        # 2. Extract maximal add/sub trees (>= 3 leaves)
        add_trees = {}
        add_pair_trees = defaultdict(list)
        for lhs, op, args in ops:
            if op not in ("add", "sub"): continue
            if use_cnt[lhs] == 1 and len(parent_ops[lhs]) == 1 and parent_ops[lhs][0][1] in ("add", "sub"):
                continue
            leaves = []
            internal = set()
            stack = [(lhs, 1)]
            while stack:
                u, sgn = stack.pop()
                if u in def_of and def_of[u][0] in ("add", "sub") and (u == lhs or (use_cnt[u] == 1 and len(parent_ops[u]) == 1)):
                    internal.add(u)
                    ou, au = def_of[u]
                    stack.append((au[0], sgn))
                    stack.append((au[1], sgn if ou == "add" else -sgn))
                else:
                    leaves.append((u, sgn))
            if len(leaves) >= 3:
                add_trees[lhs] = (leaves, internal)
                seen = set()
                for i in range(len(leaves)):
                    u, su = leaves[i]
                    for j in range(i + 1, len(leaves)):
                        v, sv = leaves[j]
                        if u == v: continue
                        a, b = (u, v) if u < v else (v, u)
                        rs = 1 if su == sv else -1
                        key = (a, b, rs)
                        if key not in seen:
                            seen.add(key)
                            add_pair_trees[key].append(lhs)

        # Compute exact net savings for each candidate:
        # If pair ALREADY exists as a node e NOT inside the internal set of any target tree (and defined before or no cycle):
        #   net_saving = len(valid_roots) (no new node needed!)
        # Else:
        #   net_saving = len(roots) - 1
        best_action = None
        best_save = 0

        for (a, b), roots in mul_pair_trees.items():
            # Check if existing node can be reused safely (not inside internal of any root)
            ex = existing_mul.get((a, b))
            if ex is not None:
                valid = [r for r in roots if ex not in mul_trees[r][1] and pos_of[ex] < pos_of[r]]
                save = len(valid)
                if save > best_save:
                    best_save = save
                    best_action = ("mul_reuse", (a, b), valid, ex)
            save = len(roots) - 1
            if save > best_save:
                best_save = save
                best_action = ("mul_new", (a, b), roots, None)

        for (a, b, rs), roots in add_pair_trees.items():
            ex_info = existing_add.get((a, b, rs))
            if ex_info is not None:
                ex, ex_sa = ex_info
                valid = [r for r in roots if ex not in add_trees[r][1] and pos_of[ex] < pos_of[r]]
                save = len(valid)
                if save > best_save:
                    best_save = save
                    best_action = ("add_reuse", (a, b, rs), valid, (ex, ex_sa))
            save = len(roots) - 1
            if save > best_save:
                best_save = save
                best_action = ("add_new", (a, b, rs), roots, None)

        if best_save <= 0 or best_action is None:
            break

        kind, key, roots, extra = best_action
        op_map = {lhs: (op, args) for lhs, op, args in ops}

        if kind in ("mul_new", "mul_reuse"):
            a, b = key
            if kind == "mul_new":
                hoist_var = f"h{next_id}"; next_id += 1
                op_map[hoist_var] = ("mul", [a, b])
            else:
                hoist_var = extra
            for r in roots:
                leaves, internal = mul_trees[r]
                new_leaves = list(leaves)
                new_leaves.remove(a); new_leaves.remove(b)
                new_leaves.append(hoist_var)
                for u in internal:
                    if u != r and u in op_map: del op_map[u]
                cur = new_leaves
                while len(cur) > 2:
                    nxt = []
                    for i in range(0, len(cur), 2):
                        if i + 1 < len(cur):
                            nv = f"h{next_id}"; next_id += 1
                            op_map[nv] = ("mul", [cur[i], cur[i+1]])
                            nxt.append(nv)
                        else:
                            nxt.append(cur[i])
                    cur = nxt
                op_map[r] = ("mul", [cur[0], cur[1]])
        else:
            a, b, rs = key
            if kind == "add_new":
                hoist_var = f"h{next_id}"; next_id += 1
                op_map[hoist_var] = ("add", [a, b]) if rs == 1 else ("sub", [a, b])
                ex_sa = 1
            else:
                hoist_var, ex_sa = extra
            for r in roots:
                leaves, internal = add_trees[r]
                idx_a = idx_b = None; sa = None
                for idx, (v, sv) in enumerate(leaves):
                    if v == a and idx_a is None:
                        idx_a = idx; sa = sv
                for idx, (v, sv) in enumerate(leaves):
                    if v == b and idx != idx_a and (sv == sa if rs == 1 else sv == -sa):
                        idx_b = idx; break
                if idx_a is None or idx_b is None: continue
                new_leaves = [leaves[i] for i in range(len(leaves)) if i not in (idx_a, idx_b)]
                # hoist_var = ex_sa * (a + rs*b), we want sa * (a + rs*b) = (sa * ex_sa) * hoist_var
                new_leaves.append((hoist_var, sa * ex_sa))
                for u in internal:
                    if u != r and u in op_map: del op_map[u]
                pos_l = [v for v, s in new_leaves if s == 1]
                neg_l = [v for v, s in new_leaves if s == -1]
                def build_sum(lst):
                    nonlocal next_id
                    cur = list(lst)
                    while len(cur) > 1:
                        nxt = []
                        for i in range(0, len(cur), 2):
                            if i + 1 < len(cur):
                                nv = f"h{next_id}"; next_id += 1
                                op_map[nv] = ("add", [cur[i], cur[i+1]])
                                nxt.append(nv)
                            else:
                                nxt.append(cur[i])
                        cur = nxt
                    return cur[0]
                if pos_l and neg_l:
                    p_var = build_sum(pos_l); n_var = build_sum(neg_l)
                    op_map[r] = ("sub", [p_var, n_var])
                elif pos_l:
                    cur = list(pos_l)
                    while len(cur) > 2:
                        nxt = []
                        for i in range(0, len(cur), 2):
                            if i + 1 < len(cur):
                                nv = f"h{next_id}"; next_id += 1
                                op_map[nv] = ("add", [cur[i], cur[i+1]])
                                nxt.append(nv)
                            else:
                                nxt.append(cur[i])
                        cur = nxt
                    op_map[r] = ("add", [cur[0], cur[1]])
                else:
                    n_var = build_sum(neg_l)
                    op_map[r] = ("neg", [n_var])

        ops = topo_sort_ops([(k, v[0], v[1]) for k, v in op_map.items()], ret_var)

    return ops, ret_var

def full_opt(header, ops, ret_var, verbose=True):
    cur_ops, cur_ret = ops, ret_var
    for rnd in range(5):
        n0 = len(cur_ops)
        _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
        n1 = len(cur_ops)
        cur_ops, cur_ret = hoist_assoc_v2(cur_ops, cur_ret)
        n2 = len(cur_ops)
        if verbose:
            print(f"  opt round {rnd}: {n0} -> (scse) {n1} -> (assoc_v2) {n2}")
        if n2 == n0:
            break
    _, cur_ops, cur_ret = scse.optimize_slp(header, cur_ops, cur_ret, verbose=False)
    return header, cur_ops, cur_ret

if __name__ == "__main__":
    header, ops, ret_var = scse.parse_slp(_p42_os.path.join(_P42_REPRO, 'thermo', 'n6.slp'))
    print("Initial:", len(ops))
    header, ops_out, ret_out = full_opt(header, ops, ret_var, verbose=True)
    print("Final:", len(ops_out))
    out_path = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r13_test.slp')
    scse.write_slp(out_path, header, ops_out, ret_out)
