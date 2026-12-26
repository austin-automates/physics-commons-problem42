#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — Cross-Stage GF(2^61 - 1) Algebraic Superoptimizer Driver.
Runs compiled-C Pass 1 (Semantic CSE + Sign-Flip CSE) and Pass 2 (Global O(N^2) 1-Op Cone Replacement),
plus Constant-Ratio Absorption and full_opt_r17 in a fixed-point loop, verifying every step on an
independent 64-bit prime!
"""
import os, sys, random, subprocess, tempfile
from fractions import Fraction
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import verify_p42 as vp
import semantic_cse as sc
import gen_n6_r17 as r17

M61 = (1 << 61) - 1
P_CHK = 11114074260703371439  # independent 64-bit prime for instant verification
K = 8
C_BIN = _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt')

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

def eval_ops(ops, ret, pts, p):
    # Returns list of (name, op, a, b, vals[K]) for all inputs, constants, and op nodes
    node_id = {}
    nodes = []
    def get_id(tok):
        if tok in node_id: return node_id[tok]
        if tok in pts[0]:
            nid = len(nodes)
            node_id[tok] = nid
            nodes.append((tok, 0, -1, -1, [pt[tok] % p for pt in pts]))
            return nid
        # constant
        if '/' in tok:
            a, b = tok.split('/')
            val = (int(a) * modinv(int(b), p)) % p
        else:
            val = int(tok) % p
        nid = len(nodes)
        node_id[tok] = nid
        nodes.append((tok, 1, -1, -1, [val] * len(pts)))
        return nid

    op_code = {'add': 2, 'sub': 3, 'mul': 4, 'div': 5, 'neg': 6}
    for lhs, op, args in ops:
        aid = get_id(args[0])
        bid = get_id(args[1]) if len(args) > 1 else -1
        va = nodes[aid][4]
        if op == 'neg':
            vs = [(-x) % p for x in va]
        else:
            vb = nodes[bid][4]
            if op == 'add': vs = [(x + y) % p for x, y in zip(va, vb)]
            elif op == 'sub': vs = [(x - y) % p for x, y in zip(va, vb)]
            elif op == 'mul': vs = [(x * y) % p for x, y in zip(va, vb)]
            elif op == 'div': vs = [(x * modinv(y, p)) % p for x, y in zip(va, vb)]
        nid = len(nodes)
        node_id[lhs] = nid
        nodes.append((lhs, op_code[op], aid, bid, vs))
    return nodes, node_id[ret]

def topo_dce(ops, ret):
    op_map = {lhs: (op, args) for lhs, op, args in ops}
    visited = set()
    order = []
    def dfs(u):
        if u in visited or u not in op_map: return
        visited.add(u)
        op, args = op_map[u]
        for a in args: dfs(a)
        order.append((u, op, args))
    dfs(ret)
    return order, ret

def run_superopt(in_path, out_path):
    hdr, ops, ret = sc.parse_slp(in_path)
    pts61 = gen_points(M61, K, 1001)
    pts_chk = gen_points(P_CHK, 2, 2001)
    nodes_chk0, ret_chk0 = eval_ops(ops, ret, pts_chk, P_CHK)
    ref_chk = nodes_chk0[ret_chk0][4]
    print(f"Start: {len(ops)} ops")

    op_names = {2: 'add', 3: 'sub', 4: 'mul', 5: 'div'}
    for rnd in range(80):
        nodes, ret_id = eval_ops(ops, ret, pts61, M61)
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as tf:
            tpath = tf.name
            tf.write(f"{len(nodes)} {ret_id}\n")
            for name, oc, a, b, vs in nodes:
                tf.write(f"{oc} {a} {b} " + " ".join(str(x) for x in vs) + "\n")
        out = subprocess.check_output([C_BIN, tpath], text=True)
        os.unlink(tpath)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if not lines:
            print(f"Round {rnd}: fixed point at {len(ops)} ops!")
            break
        # Prefer EQ/NEQ first, then largest OP1 save!
        eqs = [l for l in lines if l.startswith('EQ ') or l.startswith('NEQ ')]
        op1s = [l for l in lines if l.startswith('OP1 ')]
        applied = False
        if eqs:
            parts = eqs[0].split()
            kind, tid, jid = parts[0], int(parts[1]), int(parts[2])
            tname, jname = nodes[tid][0], nodes[jid][0]
            new_ops = []
            if kind == 'EQ':
                for lhs, op, args in ops:
                    if lhs == tname: continue
                    new_ops.append((lhs, op, [jname if a == tname else a for a in args]))
                new_ret = jname if ret == tname else ret
            else:
                # Replace tname with neg jname (then full_opt_r17 folds neg!)
                for lhs, op, args in ops:
                    if lhs == tname: new_ops.append((lhs, 'neg', [jname]))
                    else: new_ops.append((lhs, op, args))
                new_ret = ret
            new_ops, new_ret = topo_dce(new_ops, new_ret)
            hdr2, new_ops, new_ret = r17.full_opt_r17(hdr, new_ops, new_ret, verbose=False)
            nc, rc = eval_ops(new_ops, new_ret, pts_chk, P_CHK)
            if nc[rc][4] == ref_chk and len(new_ops) < len(ops):
                print(f"Round {rnd}: {kind} {tname}={jname} -> {len(ops)} -> {len(new_ops)} ops")
                ops, ret = new_ops, new_ret
                applied = True
        if not applied and op1s:
            # Sort op1s by save descending
            parsed_op1 = []
            for l in op1s:
                _, sv, tid, oc, aid, bid = l.split()
                parsed_op1.append((int(sv), int(tid), int(oc), int(aid), int(bid)))
            parsed_op1.sort(reverse=True)
            for sv, tid, oc, aid, bid in parsed_op1[:10]:
                tname, aname, bname = nodes[tid][0], nodes[aid][0], nodes[bid][0]
                new_ops = []
                for lhs, op, args in ops:
                    if lhs == tname: new_ops.append((lhs, op_names[oc], [aname, bname]))
                    else: new_ops.append((lhs, op, args))
                new_ops, new_ret = topo_dce(new_ops, ret)
                hdr2, new_ops, new_ret = r17.full_opt_r17(hdr, new_ops, new_ret, verbose=False)
                nc, rc = eval_ops(new_ops, new_ret, pts_chk, P_CHK)
                if nc[rc][4] == ref_chk and len(new_ops) < len(ops):
                    print(f"Round {rnd}: OP1 {tname}={op_names[oc]}({aname},{bname}) (est -{sv}) -> {len(ops)} -> {len(new_ops)} ops")
                    ops, ret = new_ops, new_ret
                    applied = True
                    break
        if not applied:
            print(f"Round {rnd}: no improving rewrite at {len(ops)} ops")
            break
    sha = sc.write_slp(out_path, hdr, ops, ret)
    print(f"Done: {out_path} ({len(ops)} ops, sha256={sha})")

if __name__ == '__main__':
    run_superopt(_p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r28.slp'), _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r28_sopt.slp'))
