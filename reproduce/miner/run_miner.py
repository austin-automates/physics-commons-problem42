#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
GF(p) global semantic relation miner driver for n6.slp.
Never modifies the magnets team n6.slp.
All outputs go to this miner directory.
"""
import os, sys, random, subprocess, time
from fractions import Fraction

sys.path.insert(0, _p42_os.path.join(_P42_REPRO))
import verify_p42 as vp

P_MOD = (1 << 61) - 1
K_PTS = 8
OP_MAP = {"add": 1, "sub": 2, "mul": 3, "div": 4, "neg": 5}
OP_NAME = {1: "add", 2: "sub", 3: "mul", 4: "div", 5: "neg"}

MINER_BIN = _p42_os.path.join(_P42_REPRO, 'miner', 'rel_miner')
SRC_SLP = _p42_os.path.join(_P42_REPRO, 'magnets', 'n6.slp')
OUT_SLP = _p42_os.path.join(_P42_REPRO, 'miner', 'n6_mined.slp')
NEAR_TXT = _p42_os.path.join(_P42_REPRO, 'miner', 'near_misses.txt')

def fmt_const(num, den):
    f = Fraction(num, den)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

def gen_points(seed=20261225):
    rng = random.Random(seed)
    pts_p1 = [vp.env_vector(vp.sample_point(6, P_MOD, rng)) for _ in range(K_PTS)]
    p2 = vp.random_prime(64, rng)
    pts_p2 = [vp.env_vector(vp.sample_point(6, p2, rng)) for _ in range(4)]
    return pts_p1, p2, pts_p2

def eval_prog(prog, ret_name, pts, p):
    in_names = vp.input_names_cache(6)
    in_idx_map = {nm: i for i, nm in enumerate(in_names)}
    nodes = []  # (name, op_code, a_idx, b_idx, raw_tok)
    slot = {}
    V = []

    def get_tok(tok):
        if tok in slot:
            return slot[tok]
        c = vp.parse_const(tok)
        if c is not None:
            num, den = c
            val = (num * pow(den, p - 2, p)) % p
            idx = len(nodes)
            nodes.append((tok, 6, -1, -1, tok))
            V.append([val] * len(pts))
            slot[tok] = idx
            return idx
        ii = in_idx_map[tok]
        idx = len(nodes)
        nodes.append((tok, 0, -1, -1, None))
        V.append([env[ii] % p for env in pts])
        slot[tok] = idx
        return idx

    for lhs, op, a, b in prog:
        ia = get_tok(a)
        ib = get_tok(b) if b is not None else -1
        va = V[ia]
        if op == "neg":
            vv = [(p - x) % p for x in va]
        else:
            vb = V[ib]
            if op == "add":   vv = [(x + y) % p for x, y in zip(va, vb)]
            elif op == "sub": vv = [(x - y) % p for x, y in zip(va, vb)]
            elif op == "mul": vv = [(x * y) % p for x, y in zip(va, vb)]
            elif op == "div": vv = [(x * pow(y, p - 2, p)) % p for x, y in zip(va, vb)]
        idx = len(nodes)
        nodes.append((lhs, OP_MAP[op], ia, ib, None))
        V.append(vv)
        slot[lhs] = idx

    return nodes, slot[ret_name], V

def run_c_miner(nodes, ret_idx, V):
    lines = [f"{len(nodes)} {ret_idx}"]
    for i, (nm, op, a, b, _) in enumerate(nodes):
        vals = " ".join(str(x) for x in V[i])
        lines.append(f"{op} {a} {b} {vals}")
    inp = "\n".join(lines) + "\n"
    t0 = time.time()
    res = subprocess.run([MINER_BIN], input=inp, text=True, capture_output=True, check=True)
    dt = time.time() - t0
    summary = []
    hits = []
    for line in res.stdout.splitlines():
        if line.startswith("CAT "):
            summary.append(line)
        elif line.startswith("HIT "):
            parts = line.split()
            hits.append({
                "cat": int(parts[1]),
                "subop": parts[2],
                "v": int(parts[3]),
                "x": int(parts[4]),
                "y": int(parts[5]),
                "p": int(parts[6]),
                "q": int(parts[7]),
                "acyclic": int(parts[8]),
                "killed": int(parts[9]),
                "added": int(parts[10]),
                "net_save": int(parts[11]),
                "local2": int(parts[12]),
                "cone_v": int(parts[13]),
                "ref_v": int(parts[14]),
                "span": int(parts[15]),
            })
    return summary, hits, dt

def dce_and_renumber(prog, ret_name):
    def_map = {lhs: (op, a, b) for lhs, op, a, b in prog}
    live = set()
    stack = [ret_name]
    while stack:
        u = stack.pop()
        if u in live or u not in def_map:
            continue
        live.add(u)
        op, a, b = def_map[u]
        if a in def_map: stack.append(a)
        if b is not None and b in def_map: stack.append(b)
    # Topological sort of live ops
    order = []
    vis = set()
    def dfs(u):
        if u in vis or u not in def_map:
            return
        vis.add(u)
        op, a, b = def_map[u]
        dfs(a)
        if b is not None: dfs(b)
        order.append(u)
    dfs(ret_name)
    # Renumber v1..vM
    rename = {}
    new_prog = []
    for idx, u in enumerate(order, 1):
        op, a, b = def_map[u]
        na = rename.get(a, a)
        nb = rename.get(b, b) if b is not None else None
        nn = f"v{idx}"
        rename[u] = nn
        new_prog.append((nn, op, na, nb))
    return new_prog, rename.get(ret_name, ret_name)

def apply_hit(prog, ret_name, nodes, hit):
    v_name = nodes[hit["v"]][0]
    x_name = nodes[hit["x"]][0] if hit["x"] >= 0 else None
    y_name = nodes[hit["y"]][0] if hit["y"] >= 0 else None
    subop = hit["subop"]
    # Build replacement instructions and replacement token
    new_defs = []
    tmp_base = f"_m_{v_name}"
    if subop == "const":
        repl_tok = fmt_const(hit["p"], hit["q"])
    elif subop == "eq":
        repl_tok = x_name
    elif subop == "neg":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "neg", x_name, None))
    elif subop == "kx":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "mul", x_name, fmt_const(hit["p"], hit["q"])))
    elif subop == "x+y":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "add", x_name, y_name))
    elif subop == "x-y":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "sub", x_name, y_name))
    elif subop == "-x-y":
        t0 = f"{tmp_base}_0"
        repl_tok = f"{tmp_base}_1"
        new_defs.append((t0, "add", x_name, y_name))
        new_defs.append((repl_tok, "neg", t0, None))
    elif subop == "x*y":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "mul", x_name, y_name))
    elif subop == "-x*y":
        t0 = f"{tmp_base}_0"
        repl_tok = f"{tmp_base}_1"
        new_defs.append((t0, "mul", x_name, y_name))
        new_defs.append((repl_tok, "neg", t0, None))
    elif subop == "x/y":
        repl_tok = f"{tmp_base}_0"
        new_defs.append((repl_tok, "div", x_name, y_name))
    elif subop == "-x/y":
        t0 = f"{tmp_base}_0"
        repl_tok = f"{tmp_base}_1"
        new_defs.append((t0, "div", x_name, y_name))
        new_defs.append((repl_tok, "neg", t0, None))
    elif subop in ("x+2y", "x-2y", "2y-x", "-x-2y", "x+y/2", "x-y/2", "y/2-x"):
        t0 = f"{tmp_base}_0"
        if "2y" in subop:
            new_defs.append((t0, "mul", y_name, "2"))
        else:
            new_defs.append((t0, "mul", y_name, "1/2"))
        if subop in ("x+2y", "x+y/2"):
            repl_tok = f"{tmp_base}_1"
            new_defs.append((repl_tok, "add", x_name, t0))
        elif subop in ("x-2y", "x-y/2"):
            repl_tok = f"{tmp_base}_1"
            new_defs.append((repl_tok, "sub", x_name, t0))
        elif subop in ("2y-x", "y/2-x"):
            repl_tok = f"{tmp_base}_1"
            new_defs.append((repl_tok, "sub", t0, x_name))
        elif subop == "-x-2y":
            t1 = f"{tmp_base}_1"
            repl_tok = f"{tmp_base}_2"
            new_defs.append((t1, "add", x_name, t0))
            new_defs.append((repl_tok, "neg", t1, None))
    else:
        raise ValueError(f"Unknown subop {subop}")

    # Replace v_name everywhere in prog and insert new_defs
    out_prog = []
    for lhs, op, a, b in prog:
        if lhs == v_name:
            continue
        na = repl_tok if a == v_name else a
        nb = repl_tok if b == v_name else b
        out_prog.append((lhs, op, na, nb))
    out_prog.extend(new_defs)
    new_ret = repl_tok if ret_name == v_name else ret_name
    return dce_and_renumber(out_prog, new_ret)

def write_slp(path, prog, ret_name, header="# GF(p) global semantic relation miner"):
    with open(path, "w") as f:
        f.write(header + "\n")
        for lhs, op, a, b in prog:
            if op == "neg":
                f.write(f"{lhs} = neg {a}\n")
            else:
                f.write(f"{lhs} = {op} {a} {b}\n")
        f.write(f"return {ret_name}\n")

def fmt_node_expr(nodes, idx):
    nm, op, a, b, _ = nodes[idx]
    if op == 0: return f"{nm}(in)"
    if op == 6: return nm
    if op == 5: return f"{nm}=neg({nodes[a][0]})"
    return f"{nm}={OP_NAME[op]}({nodes[a][0]},{nodes[b][0]})"

def main():
    parsed = vp.parse_slp(SRC_SLP, 6)
    prog = list(parsed["prog"])
    ret_name = parsed["ret"]
    print(f"Loaded {SRC_SLP}: {len(prog)} ops, ret={ret_name}")

    pts_p1, p2, pts_p2 = gen_points()
    _, r0, V0_p2 = eval_prog(prog, ret_name, pts_p2, p2)
    ref_p2 = V0_p2[r0]

    pass_num = 0
    applied = []
    first_summary = None
    final_hits = None
    final_nodes = None

    while True:
        pass_num += 1
        nodes, ret_idx, V = eval_prog(prog, ret_name, pts_p1, P_MOD)
        summary, hits, dt = run_c_miner(nodes, ret_idx, V)
        if pass_num == 1:
            first_summary = summary
            print(f"\n=== Pass 1 Summary ({dt:.2f}s, {len(prog)} ops) ===")
            for s in summary:
                print(" ", s)
        pos_hits = [h for h in hits if h["acyclic"] and h["net_save"] > 0]
        pos_hits.sort(key=lambda h: (-h["net_save"], h["added"], -h["cone_v"]))
        if not pos_hits:
            final_hits = hits
            final_nodes = nodes
            break

        # Try applying best hit and verify on P2
        accepted = False
        for h in pos_hits[:20]:
            cand_prog, cand_ret = apply_hit(prog, ret_name, nodes, h)
            _, cr, cV_p2 = eval_prog(cand_prog, cand_ret, pts_p2, p2)
            if cV_p2[cr] == ref_p2 and len(cand_prog) < len(prog):
                gain = len(prog) - len(cand_prog)
                desc = f"Pass {pass_num}: {nodes[h['v']][0]} -> {h['subop']}({nodes[h['x']][0] if h['x']>=0 else ''}, {nodes[h['y']][0] if h['y']>=0 else ''}) [k={h['p']}/{h['q']}] saved {gain} ops ({len(prog)} -> {len(cand_prog)})"
                print("  APPLIED:", desc)
                applied.append(desc)
                prog, ret_name = cand_prog, cand_ret
                accepted = True
                break
            else:
                print(f"  REJECTED (P2 mismatch or no gain): v={nodes[h['v']][0]} {h['subop']} gain={len(prog)-len(cand_prog)}")
        if not accepted:
            final_hits = hits
            final_nodes = nodes
            break

    print(f"\n=== Final op count: {len(prog)} (applied {len(applied)} rewirings) ===")
    write_slp(OUT_SLP, prog, ret_name)

    # Write top near-misses (deduplicated by v, sorted by interestingness)
    nm_hits = [h for h in final_hits if not h["local2"] and (h["net_save"] in (0, -1) or not h["acyclic"])]
    # Score interestingness: prefer net_save == 0, higher cone_v, higher ref_v, larger span, simpler subop
    nm_hits.sort(key=lambda h: (
        0 if (h["acyclic"] and h["net_save"] == 0) else (1 if (h["acyclic"] and h["net_save"] == -1) else 2),
        -h["cone_v"],
        -h["ref_v"],
        -h["span"],
        h["added"],
    ))
    seen_v = set()
    top_nm = []
    for h in nm_hits:
        key = (h["v"], h["subop"])
        if key in seen_v: continue
        seen_v.add(key)
        top_nm.append(h)
        if len(top_nm) >= 60:
            break

    with open(NEAR_TXT, "w") as f:
        f.write(f"# Exact GF(2^61-1) near-misses on {SRC_SLP} (final ops: {len(prog)})\n")
        f.write("# Verified at 8 independent on-shell 6-gluon points; non-local (not in 2-hop cone of v)\n\n")
        for s in first_summary:
            f.write(s + "\n")
        f.write("\n# Top 60 non-local exact near-misses:\n")
        for i, h in enumerate(top_nm, 1):
            v_str = fmt_node_expr(final_nodes, h["v"])
            x_str = final_nodes[h["x"]][0] if h["x"] >= 0 else "-"
            y_str = final_nodes[h["y"]][0] if h["y"] >= 0 else "-"
            k_str = f" (k={h['p']}/{h['q']})" if h["subop"] in ("const", "kx") else ""
            cyc_str = "ACYC" if h["acyclic"] else "CYCLIC"
            f.write(f"{i:2d}. [{cyc_str} net={h['net_save']:+d} kill={h['killed']} add={h['added']} cone={h['cone_v']} ref={h['ref_v']} span={h['span']}] "
                    f"{v_str}  ==  {h['subop']}({x_str}, {y_str}){k_str}\n")

    print(f"Saved {len(top_nm)} top near-misses to {NEAR_TXT}")
    print("\n=== Top 20 non-local exact near-misses ===")
    with open(NEAR_TXT) as f:
        lines = [l for l in f.read().splitlines() if l and not l.startswith("#") and not l.startswith("CAT")]
    for l in lines[:20]:
        print(l)

if __name__ == "__main__":
    main()
