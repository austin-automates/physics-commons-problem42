#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — Round 30 Cross-Stage GF(2^61 - 1) Superoptimizer v2.
Combines:
  1. Global Flattened Additive-Tree Distributive Factoring (mul + const + div sharing)
  2. Global Paar / Boyar-Peralta 2-Term Linear CSE across ALL additive cones
  3. Division merging & inverse sharing + Sign/Neg canonicalization
  4. Compiled-C (3 threads) Semantic CSE + Sign-Flip CSE + Global OP1 (with virtual small rationals
     and in-cone reuse!) + Wide-Window Cone-Boundary 2-Op MITM
  5. Exact independent 64-bit prime verification after every outer iteration!
"""
import os, sys, math, random, subprocess, tempfile
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import verify_p42 as vp
import semantic_cse as sc
import gen_n6_r17 as r17

M61 = (1 << 61) - 1
P_CHK = 11114074260703371439
K = 8
C_BIN = _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt_v2')

def modinv(x, p): return pow(x % p, p - 2, p)

def gen_points(p, k, seed_base):
    pts = []
    names = vp.input_names(6)
    for i in range(k):
        rng = random.Random(seed_base + i * 17)
        pt = vp.sample_point(6, p, rng)
        env = vp.env_vector(pt)
        pts.append(dict(zip(names, env)))
    return pts

def parse_const(tok):
    if "/" in tok:
        a, b = tok.split("/")
        return Fraction(int(a), int(b))
    return Fraction(int(tok))

def is_const_tok(tok, inp_set, def_set):
    return tok not in inp_set and tok not in def_set

def fmt_const(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

def dce_and_topo(ops, ret):
    def_map = {lhs: (op, args) for lhs, op, args in ops}
    live = set()
    stack = [ret]
    while stack:
        u = stack.pop()
        if u in live or u not in def_map: continue
        live.add(u)
        _, args = def_map[u]
        for a in args:
            if a in def_map and a not in live:
                stack.append(a)
    # Topological sort preserving original order as much as possible
    out = []
    emitted = set()
    def emit(u):
        if u in emitted or u not in def_map: return
        emitted.add(u)
        op, args = def_map[u]
        for a in args:
            if a in def_map and a not in emitted:
                emit(a)
        out.append((u, op, args))
    for lhs, _, _ in ops:
        if lhs in live:
            emit(lhs)
    return out, ret

def global_additive_factor_and_paar(ops, ret, inp_set):
    """
    1) Flatten every maximal additive tree (respecting fanout > 1 boundaries).
    2) Inside each tree: factor common multiplicative factors a*x ± a*y -> a*(x ± y),
       common rational constants c*x ± c*y -> c*(x ± y),
       and common denominators x/d ± y/d -> (x ± y)/d!
    3) Across ALL trees: greedy Paar 2-term linear CSE (u ± v appearing in >= 2 trees).
    """
    ops, ret = dce_and_topo(ops, ret)
    def_map = {lhs: (op, args) for lhs, op, args in ops}
    use_cnt = Counter()
    use_cnt[ret] += 1
    for lhs, op, args in ops:
        for a in args:
            use_cnt[a] += 1

    # Identify additive-tree roots: add/sub nodes whose users are NOT exclusively a single add/sub
    add_users = defaultdict(list)
    non_add_user = set()
    non_add_user.add(ret)
    for lhs, op, args in ops:
        if op in ("add", "sub"):
            for a in args:
                add_users[a].append(lhs)
        else:
            for a in args:
                non_add_user.add(a)

    roots = []
    for lhs, op, args in ops:
        if op not in ("add", "sub"): continue
        if lhs in non_add_user or len(add_users[lhs]) != 1:
            roots.append(lhs)

    # Flatten each root into list of (sgn, tok) stopping at non-add/sub or fanout > 1
    def flatten(root):
        leaves = []
        stack = [(1, root)]
        internal = set()
        while stack:
            sgn, u = stack.pop()
            if u != root and (u not in def_map or def_map[u][0] not in ("add", "sub") or use_cnt[u] > 1):
                leaves.append((sgn, u))
                continue
            if u not in def_map or def_map[u][0] not in ("add", "sub"):
                leaves.append((sgn, u))
                continue
            internal.add(u)
            op, args = def_map[u]
            if op == "add":
                stack.append((sgn, args[1]))
                stack.append((sgn, args[0]))
            else:
                stack.append((-sgn, args[1]))
                stack.append((sgn, args[0]))
        return leaves, internal

    new_counter = [0]
    existing_names = set(def_map.keys()) | inp_set
    def fresh(prefix="f"):
        while True:
            new_counter[0] += 1
            nm = f"__{prefix}{new_counter[0]}"
            if nm not in existing_names:
                existing_names.add(nm)
                return nm

    # First: distributive factoring + division merging inside each tree with >= 2 leaves
    extra_ops = []
    replaced = {}  # root -> new_tok
    trees = {}     # root -> list of (sgn, tok)
    changed = False

    def build_signed_sum(terms, target_name=None):
        # terms: list of (sgn, tok)
        if not terms:
            return "0"
        # Put a positive term first if possible
        pos = [t for s, t in terms if s == 1]
        neg = [t for s, t in terms if s == -1]
        if not pos:
            # all negative: negate sum of neg
            cur = neg[0]
            for x in neg[1:]:
                nm = fresh("s")
                extra_ops.append((nm, "add", [cur, x]))
                cur = nm
            nm = target_name if target_name else fresh("n")
            extra_ops.append((nm, "neg", [cur]))
            return nm
        cur = pos[0]
        rem_pos = pos[1:]
        total_steps = len(rem_pos) + len(neg)
        if total_steps == 0:
            if target_name and cur != target_name:
                # can't rename directly without copy; return cur and remap
                return cur
            return cur
        step = 0
        for x in rem_pos:
            step += 1
            nm = target_name if (target_name and step == total_steps) else fresh("s")
            extra_ops.append((nm, "add", [cur, x]))
            cur = nm
        for x in neg:
            step += 1
            nm = target_name if (target_name and step == total_steps) else fresh("s")
            extra_ops.append((nm, "sub", [cur, x]))
            cur = nm
        return cur

    for r in roots:
        leaves, internal = flatten(r)
        if len(leaves) < 2:
            continue
        # Combine duplicate leaves (x + x -> keep or cancel x - x!)
        cnt_map = defaultdict(int)
        order = []
        for s, t in leaves:
            if t not in cnt_map: order.append(t)
            cnt_map[t] += s
        cleaned = []
        for t in order:
            c = cnt_map[t]
            if c == 0:
                changed = True
                continue
            elif abs(c) == 1:
                cleaned.append((c, t))
            else:
                for _ in range(abs(c)):
                    cleaned.append((1 if c > 0 else -1, t))
        leaves = cleaned

        # Greedy distributive factoring inside this tree:
        # Consider fanout-1 mul(a, b) and div(a, d) leaves!
        while True:
            mul_by_fac = defaultdict(list)  # factor -> list of (leaf_idx, sgn, other)
            div_by_den = defaultdict(list)  # denom  -> list of (leaf_idx, sgn, num)
            for idx, (s, tok) in enumerate(leaves):
                if tok in def_map and use_cnt[tok] == 1:
                    op, args = def_map[tok]
                    if op == "mul":
                        a, b = args
                        mul_by_fac[a].append((idx, s, b))
                        if b != a:
                            mul_by_fac[b].append((idx, s, a))
                    elif op == "div":
                        div_by_den[args[1]].append((idx, s, args[0]))
            best_kind = None
            best_key = None
            best_items = None
            best_gain = 0
            for f, items in mul_by_fac.items():
                if len(items) >= 2 and (len(items) - 1) > best_gain:
                    best_gain = len(items) - 1
                    best_kind = "mul"
                    best_key = f
                    best_items = items
            for d, items in div_by_den.items():
                if len(items) >= 2 and (len(items) - 1) > best_gain:
                    best_gain = len(items) - 1
                    best_kind = "div"
                    best_key = d
                    best_items = items
            if best_gain <= 0:
                break
            changed = True
            used_idxs = {idx for idx, _, _ in best_items}
            inner_terms = [(s, other) for _, s, other in best_items]
            inner_sum = build_signed_sum(inner_terms)
            prod_nm = fresh("df")
            if best_kind == "mul":
                extra_ops.append((prod_nm, "mul", [best_key, inner_sum]))
            else:
                extra_ops.append((prod_nm, "div", [inner_sum, best_key]))
            def_map[prod_nm] = (best_kind, [best_key, inner_sum] if best_kind == "mul" else [inner_sum, best_key])
            use_cnt[prod_nm] = 1
            leaves = [leaves[i] for i in range(len(leaves)) if i not in used_idxs] + [(1, prod_nm)]

        trees[r] = leaves

    # Second: Global Paar 2-term linear CSE across ALL trees with >= 3 leaves!
    # Canonical pair key: (u, v, rel_sgn) with u < v, rel_sgn in (+1, -1) representing u + rel_sgn * v
    while True:
        pair_occ = defaultdict(list)  # (u, v, rel_sgn) -> list of (root, sgn_u)
        for r, leaves in trees.items():
            if len(leaves) < 3: continue
            seen_in_r = set()
            L = len(leaves)
            for i in range(L):
                si, ui = leaves[i]
                for j in range(i + 1, L):
                    sj, uj = leaves[j]
                    if ui == uj: continue
                    if ui < uj:
                        key = (ui, uj, si * sj)
                        sgn_first = si
                    else:
                        key = (uj, ui, si * sj)
                        sgn_first = sj
                    if key not in seen_in_r:
                        seen_in_r.add(key)
                        pair_occ[key].append((r, sgn_first))
        best_key = None
        best_cnt = 1
        for key, occ in pair_occ.items():
            if len(occ) > best_cnt:
                best_cnt = len(occ)
                best_key = key
        if best_key is None or best_cnt < 2:
            break
        changed = True
        u, v, rel = best_key
        pnm = fresh("pr")
        if rel == 1:
            extra_ops.append((pnm, "add", [u, v]))
            def_map[pnm] = ("add", [u, v])
        else:
            extra_ops.append((pnm, "sub", [u, v]))
            def_map[pnm] = ("sub", [u, v])
        for r, _ in pair_occ[best_key]:
            leaves = trees[r]
            # Remove one occurrence of u and one of v with matching relative sign
            iu = iv = -1
            for idx, (s, tok) in enumerate(leaves):
                if tok == u and iu == -1: iu = idx
            if iu == -1: continue
            su = leaves[iu][0]
            for idx, (s, tok) in enumerate(leaves):
                if idx != iu and tok == v and s == su * rel:
                    iv = idx; break
            if iv == -1: continue
            new_leaves = [leaves[k] for k in range(len(leaves)) if k != iu and k != iv]
            new_leaves.append((su, pnm))
            trees[r] = new_leaves

    if not changed:
        return ops, ret, False

    # Rebuild modified roots
    remap = {}
    for r, leaves in trees.items():
        new_tok = build_signed_sum(leaves)
        if new_tok != r:
            remap[r] = new_tok

    all_ops = list(ops) + extra_ops
    final_ops = []
    for lhs, op, args in all_ops:
        if lhs in remap:
            continue
        nargs = [remap.get(a, a) for a in args]
        final_ops.append((lhs, op, nargs))
    final_ret = remap.get(ret, ret)
    final_ops, final_ret = dce_and_topo(final_ops, final_ret)
    return final_ops, final_ret, True

def eval_nodes_with_virtual(ops, ret, pts, p):
    node_id = {}
    nodes = []
    def get_id(tok):
        if tok in node_id: return node_id[tok]
        if tok in pts[0]:
            nid = len(nodes); node_id[tok] = nid
            nodes.append((tok, 0, -1, -1, [pt[tok] % p for pt in pts]))
            return nid
        f = parse_const(tok)
        val = (f.numerator * modinv(f.denominator, p)) % p
        nid = len(nodes); node_id[tok] = nid
        nodes.append((tok, 1, -1, -1, [val] * len(pts)))
        return nid

    op_code = {"add": 2, "sub": 3, "mul": 4, "div": 5, "neg": 6}
    for lhs, op, args in ops:
        aid = get_id(args[0])
        bid = get_id(args[1]) if len(args) > 1 else -1
        va = nodes[aid][4]
        if op == "neg":
            vv = [(p - x) % p for x in va]
        elif op == "add":
            vb = nodes[bid][4]; vv = [(x + y) % p for x, y in zip(va, vb)]
        elif op == "sub":
            vb = nodes[bid][4]; vv = [(x - y) % p for x, y in zip(va, vb)]
        elif op == "mul":
            vb = nodes[bid][4]; vv = [(x * y) % p for x, y in zip(va, vb)]
        elif op == "div":
            vb = nodes[bid][4]; vv = [(x * modinv(y, p)) % p for x, y in zip(va, vb)]
        else:
            raise ValueError(op)
        nid = len(nodes); node_id[lhs] = nid
        nodes.append((lhs, op_code[op], aid, bid, vv))
    n_real = len(nodes)
    # Append virtual small rational constants p/q (1 <= |p|, q <= 10, gcd == 1) not already present
    for q in range(1, 11):
        for num in range(-10, 11):
            if num == 0 or math.gcd(abs(num), q) != 1: continue
            tok = f"{num}" if q == 1 else f"{num}/{q}"
            if tok in node_id: continue
            val = (num * modinv(q, p)) % p
            nid = len(nodes); node_id[tok] = nid
            nodes.append((tok, 1, -1, -1, [val] * len(pts)))
    return nodes, node_id, n_real

def verify_equiv(ops1, ret1, ops2, ret2, chk_pts):
    def run_one(ops, ret):
        env_list = [dict(pt) for pt in chk_pts]
        for env in env_list:
            for lhs, op, args in ops:
                def gv(t):
                    if t in env: return env[t]
                    f = parse_const(t)
                    return (f.numerator * modinv(f.denominator, P_CHK)) % P_CHK
                a = gv(args[0])
                if op == "neg": env[lhs] = (P_CHK - a) % P_CHK
                else:
                    b = gv(args[1])
                    if op == "add": env[lhs] = (a + b) % P_CHK
                    elif op == "sub": env[lhs] = (a - b) % P_CHK
                    elif op == "mul": env[lhs] = (a * b) % P_CHK
                    elif op == "div": env[lhs] = (a * modinv(b, P_CHK)) % P_CHK
        return [env[ret] % P_CHK for env in env_list]
    return run_one(ops1, ret1) == run_one(ops2, ret2)

def run_c_pass(ops, ret, pts, mode="op1", W=300):
    nodes, node_id, n_real = eval_nodes_with_virtual(ops, ret, pts, M61)
    ret_id = node_id[ret]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf_path = tf.name
        tf.write(f"{n_real} {len(nodes)} {ret_id}\n")
        for _, op, a, b, vv in nodes:
            tf.write(f"{op} {a} {b} " + " ".join(str(x) for x in vv) + "\n")
    try:
        cmd = [C_BIN, tf_path, mode] + ([str(W)] if mode == "mitm" else [])
        out = subprocess.check_output(cmd, text=True)
    finally:
        os.unlink(tf_path)
    return out.strip().splitlines(), nodes

def apply_c_rewrites(ops, ret, lines, nodes):
    code_op = {2: "add", 3: "sub", 4: "mul", 5: "div"}
    # Priority: EQ/NEQ first, then best OP1/OP2 by saving (non-overlapping targets)
    eqs = []
    op1s = []
    op2s = []
    for ln in lines:
        parts = ln.split()
        if not parts: continue
        if parts[0] in ("EQ", "NEQ"):
            eqs.append((parts[0], int(parts[1]), int(parts[2])))
        elif parts[0] == "OP1":
            op1s.append((int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])))
        elif parts[0] == "OP2":
            op2s.append((int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]), int(parts[8])))

    if eqs:
        remap = {}
        neg_extra = []
        for kind, t, j in eqs:
            tnm, jnm = nodes[t][0], nodes[j][0]
            if kind == "EQ":
                remap[tnm] = jnm
            else:
                nnm = f"__neg_{tnm}"
                neg_extra.append((nnm, "neg", [jnm]))
                remap[tnm] = nnm
        new_ops = []
        for lhs, op, args in ops:
            if lhs in remap: continue
            new_ops.append((lhs, op, [remap.get(a, a) for a in args]))
        new_ops = neg_extra + new_ops
        new_ret = remap.get(ret, ret)
        return dce_and_topo(new_ops, new_ret) + (True,)

    if op1s:
        op1s.sort(key=lambda x: -x[0])
        save, t, op, a, b = op1s[0]
        tnm, anm, bnm = nodes[t][0], nodes[a][0], nodes[b][0]
        new_ops = []
        for lhs, o, args in ops:
            if lhs == tnm:
                new_ops.append((tnm, code_op[op], [anm, bnm]))
            else:
                new_ops.append((lhs, o, args))
        return dce_and_topo(new_ops, ret) + (True,)

    if op2s:
        op2s.sort(key=lambda x: -x[0])
        save, t, op1, a, b, op2, c, rev2 = op2s[0]
        tnm = nodes[t][0]
        anm, bnm, cnm = nodes[a][0], nodes[b][0], nodes[c][0]
        mnm = f"__m2_{t}_{len(ops)}"
        new_ops = []
        for lhs, o, args in ops:
            if lhs == tnm:
                new_ops.append((mnm, code_op[op1], [anm, bnm]))
                if rev2:
                    new_ops.append((tnm, code_op[op2], [cnm, mnm]))
                else:
                    new_ops.append((tnm, code_op[op2], [mnm, cnm]))
            else:
                new_ops.append((lhs, o, args))
        return dce_and_topo(new_ops, ret) + (True,)

    return ops, ret, False

def run_superopt_v2(in_path, out_path, W=300, max_rounds=8, verbose=True):
    hdr, ops, ret = sc.parse_slp(in_path)
    orig_ops, orig_ret = list(ops), ret
    inp_set = set(vp.input_names(6))
    pts = gen_points(M61, K, 12345)
    chk_pts = gen_points(P_CHK, 4, 98765)

    # Initial r17 pass
    hdr, ops, ret = r17.full_opt_r17(hdr, ops, ret, verbose=False)
    if verbose: print(f"[v2] start={len(orig_ops)} -> post_r17={len(ops)}")

    for rnd in range(max_rounds):
        before = len(ops)
        # 1) Global additive factoring + Paar 2-term linear CSE
        for _ in range(10):
            cand_ops, cand_ret, chg = global_additive_factor_and_paar(ops, ret, inp_set)
            if not chg or len(cand_ops) >= len(ops):
                break
            ops, ret = cand_ops, cand_ret
        if len(ops) < before:
            hdr, ops, ret = r17.full_opt_r17(hdr, ops, ret, verbose=False)
            if verbose: print(f"  [rnd {rnd}] after add_factor+paar+r17: {len(ops)}")

        # 2) C Pass 1+2 (CSE + Global OP1 with virtual small rationals) to fixed point
        op1_cuts = 0
        for _ in range(80):
            lines, nodes = run_c_pass(ops, ret, pts, mode="op1")
            if not lines: break
            cand_ops, cand_ret, chg = apply_c_rewrites(ops, ret, lines, nodes)
            if not chg or len(cand_ops) >= len(ops): break
            op1_cuts += len(ops) - len(cand_ops)
            ops, ret = cand_ops, cand_ret
        if op1_cuts > 0:
            hdr, ops, ret = r17.full_opt_r17(hdr, ops, ret, verbose=False)
            if verbose: print(f"  [rnd {rnd}] after C-OP1 (-{op1_cuts}): {len(ops)}")

        # 3) C Pass 3 (Wide-window + cone-boundary 2-op MITM)
        mitm_cuts = 0
        for _ in range(40):
            lines, nodes = run_c_pass(ops, ret, pts, mode="mitm", W=W)
            if not lines: break
            cand_ops, cand_ret, chg = apply_c_rewrites(ops, ret, lines, nodes)
            if not chg or len(cand_ops) >= len(ops): break
            mitm_cuts += len(ops) - len(cand_ops)
            ops, ret = cand_ops, cand_ret
        if mitm_cuts > 0:
            hdr, ops, ret = r17.full_opt_r17(hdr, ops, ret, verbose=False)
            if verbose: print(f"  [rnd {rnd}] after C-MITM(W={W}) (-{mitm_cuts}): {len(ops)}")

        assert verify_equiv(orig_ops, orig_ret, ops, ret, chk_pts), f"EQUIV FAILED at rnd {rnd}!"
        if len(ops) >= before:
            break

    sha = sc.write_slp(out_path, hdr, ops, ret)
    if verbose: print(f"[v2] DONE: {len(orig_ops)} -> {len(ops)} ops (saved {len(orig_ops)-len(ops)}), sha256={sha}")
    return len(ops), sha

if __name__ == "__main__":
    in_p = sys.argv[1]
    out_p = sys.argv[2]
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    run_superopt_v2(in_p, out_p, W=W)
