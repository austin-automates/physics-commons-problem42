#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""Reproducible Round 34 pipeline: gen_n6_r34 -> v3 -> v6b -> v7 -> mitm3_expanded -> v3/v6b/v7."""
import sys, os, tempfile, subprocess, hashlib
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'miner'))
import verify_p42 as vp, run_miner as rm, semantic_cse as sc
import gen_n6_r34 as gen
import thermo_superopt_v2 as v2
import thermo_superopt_v6_driver as v6

OP_MAP = {2: "add", 3: "sub", 4: "mul", 5: "div"}
BIN_M3 = _p42_os.path.join(_P42_REPRO, 'miner', 'thermo_mitm', 'mitm3_expanded')
K_STR = ["-1", "2", "-2", "1/2", "-1/2", "3", "-3", "4", "-4", "1/3", "-1/3", "1/4", "-1/4"]

def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def apply_mitm3_round(slp_p, rnd):
    parsed = vp.parse_slp(slp_p, 6)
    pts_p1, _, _ = rm.gen_points(seed=20261226)
    nodes, ret_idx, V = rm.eval_prog(list(parsed["prog"]), parsed["ret"], pts_p1, rm.P_MOD)
    lines = [f"{len(nodes)} {ret_idx}"]
    for i, (nm, op, a, b, _) in enumerate(nodes):
        lines.append(f"{op} {a} {b} " + " ".join(str(x) for x in V[i]))
    res = subprocess.run([BIN_M3], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    hits = sorted([l for l in res.stdout.splitlines() if l.startswith("HIT3 ")],
                  key=lambda l: (-int(l.split()[10]), int(l.split()[1]), l))
    hdr, ops, ret = sc.parse_slp(slp_p)
    for ln in hits:
        p = ln.split()
        t, op1, x, y, op2, z, w, op3, killed, net = int(p[1]), p[2], int(p[3]), int(p[4]), p[5], int(p[6]), int(p[7]), p[8], int(p[9]), int(p[10])
        if net <= 0: continue
        nt = nodes[t][0]
        def make_sub(op, a, b, tag):
            if op == "kx":
                c_name = f"__m3c_{rnd}_{t}_{tag}"
                return [(c_name, "const", (K_STR[b],)), (f"__m3_{rnd}_{t}_{tag}", "mul", (c_name, nodes[a][0]))], f"__m3_{rnd}_{t}_{tag}"
            if op == "rsub":
                return [(f"__m3_{rnd}_{t}_{tag}", "sub", (nodes[b][0], nodes[a][0]))], f"__m3_{rnd}_{t}_{tag}"
            return [(f"__m3_{rnd}_{t}_{tag}", op, (nodes[a][0], nodes[b][0]))], f"__m3_{rnd}_{t}_{tag}"
        extra1, m1 = make_sub(op1, x, y, "a")
        extra2, m2 = make_sub(op2, z, w, "b")
        new_ops = [(d, op, args) if d != nt else (d, op3, (m1, m2)) for d, op, args in ops]
        new_ops.extend(extra1); new_ops.extend(extra2)
        topo = v6.toposort_check(new_ops, ret)
        if topo is not None and len(topo) < len(ops):
            rename = {}; final_ops = []
            for idx, (d, op, args) in enumerate(topo):
                nn = f"v{idx}"
                final_ops.append((nn, op, args if op == "const" else tuple(rename.get(u, u) for u in args)))
                rename[d] = nn
            sc.write_slp(slp_p, hdr, final_ops, rename[ret])
            return True
    return False

def run_pipeline(out_p, strict=False):
    raw_p = out_p + ".raw"
    dag, _ = gen.build_n6_r34(strict=strict)
    dag.optimize().emit(raw_p)
    v6.run_v3(raw_p, out_p)
    os.unlink(raw_p)

    def v6b_loop():
        for _ in range(40):
            c0, c1, desc = v6.apply_shared_round(out_p, out_p, _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt_v6b'))
            if desc is None: break
            v6.run_v3(out_p, out_p)

    def v7_loop(tag):
        changed = False
        for rnd in range(1, 20):
            hdr, ops, ret = sc.parse_slp(out_p)
            pts = v2.gen_points(v2.M61, v2.K, 12345)
            nodes, node_id, n_real = v2.eval_nodes_with_virtual(ops, ret, pts, v2.M61)
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
                tf_path = tf.name
                tf.write(f"{n_real} {len(nodes)} {node_id[ret]}\n")
                for _, op, a, b, vv in nodes:
                    tf.write(f"{op} {a} {b} " + " ".join(str(x) for x in vv) + "\n")
            out = subprocess.check_output([_p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_superopt_v7'), tf_path], text=True)
            os.unlink(tf_path)
            lines = sorted([ln for ln in out.strip().splitlines() if ln.startswith("OP2")])
            applied = False
            for ln in lines:
                kv = dict(tok.split("=") for tok in ln.split()[1:])
                t, sv, op1, a, b, op2, c, rev2 = [int(kv[k]) for k in ("t","save","op1","a","b","op2","c","rev2")]
                if a >= n_real or b >= n_real or c >= n_real: continue
                nt, na, nb, nc = nodes[t][0], nodes[a][0], nodes[b][0], nodes[c][0]
                m_name = f"__v7_{tag}_{rnd}_{t}"
                new_ops = [(d, op, args) if d != nt else (d, OP_MAP[op2], (nc, m_name) if rev2 else (m_name, nc)) for d, op, args in ops]
                new_ops.append((m_name, OP_MAP[op1], (na, nb)))
                topo = v6.toposort_check(new_ops, ret)
                if topo is not None and len(topo) < len(ops):
                    rename = {}; final_ops = []
                    for idx, (d, op, args) in enumerate(topo):
                        nn = f"v{idx}"
                        final_ops.append((nn, op, args if op == "const" else tuple(rename.get(x, x) for x in args)))
                        rename[d] = nn
                    sc.write_slp(out_p, hdr, final_ops, rename[ret])
                    applied = True; changed = True
                    break
            if applied:
                v6.run_v3(out_p, out_p)
                v6b_loop()
            else:
                break
        return changed

    v6b_loop()
    v7_loop("a")
    for mr in range(1, 10):
        if apply_mitm3_round(out_p, mr):
            v6.run_v3(out_p, out_p)
            v6b_loop()
            v7_loop(f"m{mr}")
        else:
            break
    _, ops_f, _ = sc.parse_slp(out_p)
    print(f"PIPELINE DONE (strict={strict}): {out_p} -> {len(ops_f)} ops, sha256={sha256_file(out_p)}", flush=True)

if __name__ == "__main__":
    run_pipeline(sys.argv[1], strict=False)
