#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""Run 2-op local MITM superoptimizer + full_opt_r17 to fixed point on n6_r28.slp!"""
import os, sys, subprocess, tempfile
sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import semantic_cse as sc
import gen_n6_r17 as r17
from thermo_superopt import M61, P_CHK, K, gen_points, eval_ops, topo_dce

C_MITM = _p42_os.path.join(_P42_REPRO, 'thermo', 'thermo_mitm')
op_names = {2: 'add', 3: 'sub', 4: 'mul', 5: 'div'}

def run_mitm(in_path, out_path):
    hdr, ops, ret = sc.parse_slp(in_path)
    pts61 = gen_points(M61, K, 1001)
    pts_chk = gen_points(P_CHK, 2, 2001)
    nodes_chk0, ret_chk0 = eval_ops(ops, ret, pts_chk, P_CHK)
    ref_chk = nodes_chk0[ret_chk0][4]
    print(f"MITM Start: {len(ops)} ops")
    fresh = 0
    for rnd in range(60):
        nodes, ret_id = eval_ops(ops, ret, pts61, M61)
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as tf:
            tpath = tf.name
            tf.write(f"{len(nodes)} {ret_id}\n")
            for name, oc, a, b, vs in nodes:
                tf.write(f"{oc} {a} {b} " + " ".join(str(x) for x in vs) + "\n")
        out = subprocess.check_output([C_MITM, tpath, "130"], text=True)
        os.unlink(tpath)
        lines = [l.strip() for l in out.splitlines() if l.startswith('OP2 ')]
        if not lines:
            print(f"Round {rnd}: MITM fixed point at {len(ops)} ops!")
            break
        cands = []
        for l in lines:
            _, sv, t, op1, a, b, op2, c, rev2 = l.split()
            cands.append((int(sv), int(t), int(op1), int(a), int(b), int(op2), int(c), int(rev2)))
        cands.sort(reverse=True)
        applied = False
        for sv, tid, op1, aid, bid, op2, cid, rev2 in cands[:12]:
            tname = nodes[tid][0]
            aname, bname, cname = nodes[aid][0], nodes[bid][0], nodes[cid][0]
            mname = f"m_r28_{fresh}"; fresh += 1
            new_ops = []
            for lhs, op, args in ops:
                if lhs == tname:
                    new_ops.append((mname, op_names[op1], [aname, bname]))
                    if rev2:
                        new_ops.append((tname, op_names[op2], [cname, mname]))
                    else:
                        new_ops.append((tname, op_names[op2], [mname, cname]))
                else:
                    new_ops.append((lhs, op, args))
            new_ops, new_ret = topo_dce(new_ops, ret)
            hdr2, new_ops, new_ret = r17.full_opt_r17(hdr, new_ops, new_ret, verbose=False)
            nc, rc = eval_ops(new_ops, new_ret, pts_chk, P_CHK)
            if nc[rc][4] == ref_chk and len(new_ops) < len(ops):
                print(f"Round {rnd}: OP2 {tname} (est -{sv}) -> {len(ops)} -> {len(new_ops)} ops")
                ops, ret = new_ops, new_ret
                applied = True
                break
        if not applied:
            print(f"Round {rnd}: no improving MITM rewrite at {len(ops)} ops")
            break
    sha = sc.write_slp(out_path, hdr, ops, ret)
    print(f"MITM Done: {out_path} ({len(ops)} ops, sha256={sha})")

if __name__ == '__main__':
    run_mitm(_p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r28.slp'), _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r28_mitm.slp'))
