import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
import sys, os, time, tempfile, subprocess
from collections import defaultdict
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import semantic_cse as sc, verify_p42 as vp, thermo_superopt_v2 as v2

OP_MAP = {2: "add", 3: "sub", 4: "mul", 5: "div"}
M61 = v2.M61

def run_v3(in_p, out_p):
    # Force v2 module to use thermo_superopt_v3 binary!
    v2.C_BIN = _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt_v3')
    v2.run_superopt_v2(in_p, out_p)

def toposort_check(ops, ret):
    by_name = {d: (op, args) for d, op, args in ops}
    vis = {}
    order = []
    def dfs(u):
        if u not in by_name: return True
        st = vis.get(u, 0)
        if st == 1: return False
        if st == 2: return True
        vis[u] = 1
        op, args = by_name[u]
        if op != "const":
            for arg in args:
                if not dfs(arg): return False
        vis[u] = 2
        order.append((u, op, args))
        return True
    if not dfs(ret): return None
    return order

def apply_shared_round(in_path, out_path, bin_path):
    hdr, ops, ret = sc.parse_slp(in_path)
    cur_n = len(ops)
    pts = v2.gen_points(M61, v2.K, 12345)
    nodes, node_id, n_real = v2.eval_nodes_with_virtual(ops, ret, pts, M61)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf_path = tf.name
        tf.write(f"{n_real} {len(nodes)} {node_id[ret]}\n")
        for _, op, a, b, vv in nodes:
            tf.write(f"{op} {a} {b} " + " ".join(str(x) for x in vv) + "\n")
    out = subprocess.check_output([bin_path, tf_path], text=True)
    os.unlink(tf_path)

    # Group by canonical value min(mv0, M61 - mv0)!
    by_val = defaultdict(list)
    for ln in out.strip().splitlines():
        p = ln.split()
        mv0, op1, a, b, t, op2, c, rev2, dead = int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]), int(p[6]), int(p[7]), int(p[8]), int(p[9])
        if a >= n_real or b >= n_real or c >= n_real: continue
        if t == a or t == b or t == c: continue
        neg_mv0 = (M61 - mv0) % M61
        if mv0 <= neg_mv0:
            by_val[mv0].append((+1, op1, a, b, t, op2, c, rev2, dead))
        else:
            by_val[neg_mv0].append((-1, op1, a, b, t, op2, c, rev2, dead))

    cands = []
    for key_v, lst in by_val.items():
        # Pick earliest valid (op1, a, b) with sign s0 as representative m
        # Group targets by t
        by_t = {}
        reps = []
        for sgn, op1, a, b, t, op2, c, rev2, dead in lst:
            reps.append((max(a, b), sgn, op1, a, b))
            if t not in by_t or dead > by_t[t][4]:
                by_t[t] = (sgn, op2, c, rev2, dead)
        if len(by_t) < 2: continue
        reps.sort()
        _, s0, op1, a, b = reps[0]
        # Only keep targets whose op2 can adapt to sgn != s0 (add<->sub!)
        usable = {}
        for t, (sgn, op2, c, rev2, dead) in by_t.items():
            if t == a or t == b: continue
            if sgn == s0:
                usable[t] = (op2, c, rev2, dead)
            else:
                # m_rep = -m_needed:
                # m_needed + c = c - m_rep  (op2=2 -> op2=3, rev2=1)
                # c - m_needed = c + m_rep  (op2=3, rev2=1 -> op2=2, rev2=0)
                if op2 == 2:
                    usable[t] = (3, c, 1, dead)
                elif op2 == 3 and rev2 == 1:
                    usable[t] = (2, c, 0, dead)
        if len(usable) < 2: continue
        est = sum(v[3] - 1 for v in usable.values()) - 1
        if est >= 1:
            cands.append((est, len(usable), op1, a, b, usable))
    cands.sort(key=lambda x: (-x[0], -x[1]))

    best_ops = None
    best_n = cur_n
    best_desc = None
    for est, nt, op1, a, b, usable in cands[:120]:
        na, nb = nodes[a][0], nodes[b][0]
        m_name = f"__sh_{a}_{b}_{op1}"
        # Verify m_rep matches across all K points for every target!
        ts = list(usable.keys())
        new_ops = list(ops) + [(m_name, OP_MAP[op1], (na, nb))]
        t_names = {nodes[t][0]: (OP_MAP[usable[t][0]], nodes[usable[t][1]][0], usable[t][2]) for t in ts}
        rewritten = []
        for d, op, args in new_ops:
            if d in t_names:
                op2s, nc, rev2 = t_names[d]
                rewritten.append((d, op2s, (nc, m_name) if rev2 else (m_name, nc)))
            else:
                rewritten.append((d, op, args))
        topo = toposort_check(rewritten, ret)
        if topo is not None and len(topo) < best_n:
            best_n = len(topo)
            best_ops = topo
            best_desc = f"{m_name}={OP_MAP[op1]}({na},{nb}) -> {list(t_names.keys())} ({cur_n}->{best_n})"
            break
    if best_ops is not None:
        rename = {}
        final_ops = []
        for idx, (d, op, args) in enumerate(best_ops):
            nn = f"v{idx}"
            if op == "const":
                final_ops.append((nn, op, args))
            else:
                final_ops.append((nn, op, tuple(rename.get(x, x) for x in args)))
            rename[d] = nn
        sc.write_slp(out_path, hdr, final_ops, rename[ret])
        return cur_n, best_n, best_desc
    return cur_n, cur_n, None

def main():
    in_p = sys.argv[1]
    out_p = sys.argv[2]
    bin_v6 = _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt_v6b')
    tmp_p = out_p + ".tmp"
    run_v3(in_p, tmp_p)
    _, ops0, _ = sc.parse_slp(tmp_p)
    print(f"[init post-v3] {len(ops0)} ops")
    for rnd in range(1, 40):
        c0, c1, desc = apply_shared_round(tmp_p, tmp_p, bin_v6)
        if desc is None:
            print(f"[v6 rnd {rnd}] converged at {c0} ops")
            break
        print(f"[v6 rnd {rnd}] {desc}")
        run_v3(tmp_p, tmp_p)
        _, ops_after, _ = sc.parse_slp(tmp_p)
        print(f"  post-v3: {len(ops_after)} ops")
    subprocess.check_call(["mv", tmp_p, out_p])
    res = vp.verify_file(out_p, n=6, points=5, primes=1, seed=42, crosscheck=False)
    print(f"FINAL {out_p}: {res['op_count']} ops, valid={res['valid']}, dead={res.get('dead_ops')}")

if __name__ == "__main__":
    main()
