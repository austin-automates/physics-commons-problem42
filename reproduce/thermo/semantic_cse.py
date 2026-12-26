#!/usr/bin/env python3
"""
Team Thermo — Clean-Room 3-Prime Finite-Field Semantic CSE + Lazy Sign-Propagation + Peephole Optimizer (v2).
"""
import sys, random, hashlib
from fractions import Fraction

PRIMES = [2305843009213693951, 2305843009213693693, 2305843009213693669]

def parse_const(tok):
    if "/" in tok:
        a, b = tok.split("/")
        return Fraction(int(a), int(b))
    try:
        return Fraction(int(tok))
    except ValueError:
        return None

def fmt_const(f: Fraction) -> str:
    if f.denominator == 1: return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"

def frac_mod(f: Fraction, p: int) -> int:
    return (f.numerator % p) * pow(f.denominator % p, p - 2, p) % p

def parse_slp(path):
    header = []; ops = []; ret_var = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s: continue
            if s.startswith("#"): header.append(s); continue
            if s.startswith("return "): ret_var = s.split()[1]; continue
            lhs, rhs = s.split("=", 1)
            parts = rhs.strip().split()
            ops.append((lhs.strip(), parts[0], parts[1:]))
    return header, ops, ret_var

def eval_slp_3prime(ops, seed=12345):
    rng = random.Random(seed)
    defined = set(); inputs = []; seen_inp = set()
    for lhs, op, args in ops:
        for a in args:
            if a not in defined and parse_const(a) is None and a not in seen_inp:
                seen_inp.add(a); inputs.append(a)
        defined.add(lhs)
    for _ in range(20):
        envs = [{inp: rng.randrange(2, p - 1) for inp in inputs} for p in PRIMES]
        vals = {}; ok = True
        for lhs, op, args in ops:
            tup = []
            for pi, p in enumerate(PRIMES):
                env = envs[pi]
                def getv(tok):
                    if tok in env: return env[tok]
                    return frac_mod(parse_const(tok), p)
                if op == "add": v = (getv(args[0]) + getv(args[1])) % p
                elif op == "sub": v = (getv(args[0]) - getv(args[1])) % p
                elif op == "mul": v = (getv(args[0]) * getv(args[1])) % p
                elif op == "div":
                    d = getv(args[1])
                    if d == 0: ok = False; break
                    v = (getv(args[0]) * pow(d, p - 2, p)) % p
                elif op == "neg": v = (-getv(args[0])) % p
                else: raise ValueError(op)
                env[lhs] = v; tup.append(v)
            if not ok: break
            vals[lhs] = tuple(tup)
        if ok: return vals, envs, inputs
    raise RuntimeError("Zero division in 3-prime eval")

def dce_renum(ops, ret_var):
    op_by_name = {lhs: (op, args) for lhs, op, args in ops}
    live = set(); stack = [ret_var]
    while stack:
        u = stack.pop()
        if u in live or u not in op_by_name: continue
        live.add(u)
        for a in op_by_name[u][1]:
            if a in op_by_name: stack.append(a)
    renum = {}; clean = []; idx = 1
    for lhs, op, args in ops:
        if lhs not in live: continue
        nl = f"v{idx}"; idx += 1; renum[lhs] = nl
        clean.append((nl, op, [renum.get(a, a) for a in args]))
    return clean, renum.get(ret_var, ret_var)

def peephole_pass(ops, ret_var):
    uses = {}
    for lhs, op, args in ops:
        for a in args: uses[a] = uses.get(a, 0) + 1
    uses[ret_var] = uses.get(ret_var, 0) + 1

    defs = {lhs: (op, args) for lhs, op, args in ops}
    def get_mul_const(tok):
        if tok not in defs: return None
        op, args = defs[tok]
        if op == "mul":
            c0, c1 = parse_const(args[0]), parse_const(args[1])
            if c0 is not None and c1 is None: return (c0, args[1])
            if c1 is not None and c0 is None: return (c1, args[0])
        return None

    def get_div_const_num(tok):
        if tok not in defs: return None
        op, args = defs[tok]
        if op == "div":
            c0 = parse_const(args[0])
            if c0 is not None and parse_const(args[1]) is None:
                return (c0, args[1])
        return None

    new_ops = []
    next_id = len(ops) + 100
    changed = 0
    for lhs, op, args in ops:
        if op == "mul":
            a, b = args
            ca, cb = parse_const(a), parse_const(b)
            # Case 1: mul a (div 1 x) where div 1 x has single use -> div a x
            d_b = get_div_const_num(b)
            d_a = get_div_const_num(a)
            if d_b is not None and d_b[0] == 1 and uses.get(b, 0) == 1:
                new_ops.append((lhs, "div", [a, d_b[1]])); changed += 1; continue
            if d_a is not None and d_a[0] == 1 and uses.get(a, 0) == 1:
                new_ops.append((lhs, "div", [b, d_a[1]])); changed += 1; continue
            # Case 2: mul c1 (mul c2 x) -> mul (c1*c2) x
            if ca is not None:
                mc = get_mul_const(b)
                if mc is not None and uses.get(b, 0) == 1:
                    new_ops.append((lhs, "mul", [fmt_const(ca * mc[0]), mc[1]])); changed += 1; continue
                dc = get_div_const_num(b)
                if dc is not None and uses.get(b, 0) == 1:
                    new_ops.append((lhs, "div", [fmt_const(ca * dc[0]), dc[1]])); changed += 1; continue
            if cb is not None:
                mc = get_mul_const(a)
                if mc is not None and uses.get(a, 0) == 1:
                    new_ops.append((lhs, "mul", [fmt_const(cb * mc[0]), mc[1]])); changed += 1; continue
                dc = get_div_const_num(a)
                if dc is not None and uses.get(a, 0) == 1:
                    new_ops.append((lhs, "div", [fmt_const(cb * dc[0]), dc[1]])); changed += 1; continue
            # Case 3: mul (mul c1 x) (mul c2 y) where both have single use
            ma = get_mul_const(a); mb = get_mul_const(b)
            if ma is not None and mb is not None and uses.get(a, 0) == 1 and uses.get(b, 0) == 1:
                tmp = f"vp{next_id}"; next_id += 1
                new_ops.append((tmp, "mul", [ma[1], mb[1]]))
                new_ops.append((lhs, "mul", [fmt_const(ma[0] * mb[0]), tmp]))
                changed += 1; continue
        elif op == "div":
            a, b = args
            ca, cb = parse_const(a), parse_const(b)
            if ca is not None:
                mc = get_mul_const(b)
                if mc is not None and uses.get(b, 0) == 1:
                    new_ops.append((lhs, "div", [fmt_const(ca / mc[0]), mc[1]])); changed += 1; continue
            ma = get_mul_const(a); mb = get_mul_const(b)
            if ma is not None and mb is not None and uses.get(a, 0) == 1 and uses.get(b, 0) == 1:
                tmp = f"vp{next_id}"; next_id += 1
                new_ops.append((tmp, "div", [ma[1], mb[1]]))
                new_ops.append((lhs, "mul", [fmt_const(ma[0] / mb[0]), tmp]))
                changed += 1; continue
        new_ops.append((lhs, op, args))
    if changed > 0:
        return dce_renum(new_ops, ret_var)
    return ops, ret_var

def optimize_slp(header, ops, ret_var, seed=12345, verbose=False):
    cur_ops = list(ops); cur_ret = ret_var
    for it in range(15):
        start_n = len(cur_ops)
        vals, envs, inputs = eval_slp_3prime(cur_ops, seed=seed + it * 97)
        sig_to_ref = {}
        zero_sig = (0, 0, 0); one_sig = (1, 1, 1)
        neg_one_sig = tuple(p - 1 for p in PRIMES)
        for inp in inputs:
            sig = tuple(envs[pi][inp] for pi in range(3))
            if sig not in sig_to_ref: sig_to_ref[sig] = (("inp", inp), 1)
        def neg_sig(sig): return tuple((PRIMES[i] - sig[i]) % PRIMES[i] for i in range(3))

        var_map = {}; new_ops = []; next_id = 1
        merges_pos = 0; merges_neg = 0; const_folds = 0
        def resolve(tok):
            if tok in var_map: return var_map[tok]
            c = parse_const(tok)
            if c is not None: return (("const", -c), -1) if c < 0 else (("const", c), 1)
            return (("inp", tok), 1)
        def ref_to_str(ref, sign):
            if ref[0] == "const": return fmt_const(ref[1] if sign == 1 else -ref[1])
            assert sign == 1
            return ref[1]
        def emit_op(op, a_ref, a_sgn, b_ref, b_sgn):
            nonlocal next_id, const_folds
            if a_ref[0] == "const" and b_ref[0] == "const":
                va, vb = a_ref[1] * a_sgn, b_ref[1] * b_sgn
                r = va+vb if op=="add" else va-vb if op=="sub" else va*vb if op=="mul" else va/vb
                const_folds += 1
                return (("const", abs(r)), -1 if r < 0 else 1)
            if op == "add":
                if a_ref[0] == "const" and a_ref[1] == 0: const_folds += 1; return (b_ref, b_sgn)
                if b_ref[0] == "const" and b_ref[1] == 0: const_folds += 1; return (a_ref, a_sgn)
                if a_ref == b_ref and a_sgn == -b_sgn: const_folds += 1; return (("const", Fraction(0)), 1)
                if a_sgn == 1 and b_sgn == 1: out_op, r1, r2, out_sgn = "add", a_ref, b_ref, 1
                elif a_sgn == -1 and b_sgn == -1: out_op, r1, r2, out_sgn = "add", a_ref, b_ref, -1
                elif a_sgn == 1 and b_sgn == -1: out_op, r1, r2, out_sgn = "sub", a_ref, b_ref, 1
                else: out_op, r1, r2, out_sgn = "sub", b_ref, a_ref, 1
            elif op == "sub":
                return emit_op("add", a_ref, a_sgn, b_ref, -b_sgn)
            elif op == "mul":
                out_sgn = a_sgn * b_sgn
                if a_ref[0] == "const":
                    if a_ref[1] == 0: const_folds += 1; return (("const", Fraction(0)), 1)
                    if a_ref[1] == 1: const_folds += 1; return (b_ref, out_sgn)
                if b_ref[0] == "const":
                    if b_ref[1] == 0: const_folds += 1; return (("const", Fraction(0)), 1)
                    if b_ref[1] == 1: const_folds += 1; return (a_ref, out_sgn)
                out_op, r1, r2 = "mul", a_ref, b_ref
            elif op == "div":
                out_sgn = a_sgn * b_sgn
                if a_ref[0] == "const" and a_ref[1] == 0: const_folds += 1; return (("const", Fraction(0)), 1)
                if b_ref[0] == "const" and b_ref[1] == 1: const_folds += 1; return (a_ref, out_sgn)
                if b_ref[0] == "const": return emit_op("mul", a_ref, out_sgn, ("const", Fraction(1)/b_ref[1]), 1)
                out_op, r1, r2 = "div", a_ref, b_ref
            else: raise ValueError(op)
            name = f"v{next_id}"; next_id += 1
            new_ops.append((name, out_op, [ref_to_str(r1, 1), ref_to_str(r2, 1)]))
            return (("var", name), out_sgn)

        for lhs, op, args in cur_ops:
            sig = vals[lhs]
            if sig == zero_sig: var_map[lhs] = (("const", Fraction(0)), 1); const_folds += 1; continue
            if sig == one_sig: var_map[lhs] = (("const", Fraction(1)), 1); const_folds += 1; continue
            if sig == neg_one_sig: var_map[lhs] = (("const", Fraction(1)), -1); const_folds += 1; continue
            if sig in sig_to_ref: var_map[lhs] = sig_to_ref[sig]; merges_pos += 1; continue
            nsig = neg_sig(sig)
            if nsig in sig_to_ref:
                ref, sgn = sig_to_ref[nsig]; var_map[lhs] = (ref, -sgn); merges_neg += 1; continue
            if op == "neg":
                a_ref, a_sgn = resolve(args[0]); res = (a_ref, -a_sgn)
            else:
                a_ref, a_sgn = resolve(args[0]); b_ref, b_sgn = resolve(args[1])
                res = emit_op(op, a_ref, a_sgn, b_ref, b_sgn)
            var_map[lhs] = res; sig_to_ref[sig] = res

        ret_ref, ret_sgn = resolve(cur_ret)
        if ret_sgn == -1:
            name = f"v{next_id}"; next_id += 1
            new_ops.append((name, "mul", ["-1", ret_ref[1]]))
            final_ret = name
        else:
            final_ret = ret_ref[1]

        clean_ops, clean_ret = dce_renum(new_ops, final_ret)
        clean_ops, clean_ret = peephole_pass(clean_ops, clean_ret)
        if verbose:
            print(f"  pass {it}: {start_n} -> {len(clean_ops)} ops (pos={merges_pos}, neg={merges_neg}, const={const_folds})")
        cur_ops, cur_ret = clean_ops, clean_ret
        if len(cur_ops) >= start_n: break
    return header, cur_ops, cur_ret

def write_slp(path, header, ops, ret_var):
    lines = list(header) + [f"{lhs} = {op} {' '.join(args)}" for lhs, op, args in ops] + [f"return {ret_var}"]
    content = "\n".join(lines) + "\n"
    with open(path, "w") as f: f.write(content)
    return hashlib.sha256(content.encode()).hexdigest()

if __name__ == "__main__":
    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else in_path
    header, ops, ret_var = parse_slp(in_path)
    print(f"Input {in_path}: {len(ops)} ops")
    header, opt_ops, opt_ret = optimize_slp(header, ops, ret_var, verbose=True)
    sha = write_slp(out_path, header, opt_ops, opt_ret)
    print(f"Output {out_path}: {len(opt_ops)} ops (saved {len(ops) - len(opt_ops)}), sha256={sha}")
