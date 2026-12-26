#!/usr/bin/env python3
"""
Team Thermo — Compiler-Grade Exact SLP DAG Optimizer (Problem 42: gluon-amplitude-slp).
100% first-principles, exact rational arithmetic, zero dead code, degree-bound tracking.
"""
import argparse
import hashlib
import math
import os
import re
import sys
import time
from collections import defaultdict
from fractions import Fraction

LIMIT_64 = 1 << 64
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
INT_RE = re.compile(r"^-?[0-9]+$")
FRAC_RE = re.compile(r"^-?[0-9]+/[0-9]+$")


def input_names(n: int) -> set[str]:
    names = []
    for L in range(1, n + 1):
        names += [f"p{L}_{k}" for k in range(4)]
        names += [f"la{L}_1r", f"la{L}_1i", f"la{L}_2r", f"la{L}_2i"]
        names += [f"lt{L}_1r", f"lt{L}_1i", f"lt{L}_2r", f"lt{L}_2i"]
        for c in range(4):
            names += [f"ep{L}_{c}r", f"ep{L}_{c}i"]
        for c in range(4):
            names += [f"em{L}_{c}r", f"em{L}_{c}i"]
    names += ["rla_1r", "rla_1i", "rla_2r", "rla_2i", "rlt_1r", "rlt_1i", "rlt_2r", "rlt_2i"]
    return set(names)


def parse_const(tok: str) -> Fraction | None:
    if INT_RE.match(tok):
        return Fraction(int(tok), 1)
    if FRAC_RE.match(tok):
        num, den = tok.split("/")
        d = int(den)
        if d == 0:
            raise ValueError(f"zero denominator in {tok}")
        return Fraction(int(num), d)
    return None


def const_ok(f: Fraction) -> bool:
    return abs(f.numerator) < LIMIT_64 and abs(f.denominator) < LIMIT_64


def fmt_const(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


class Node:
    __slots__ = ("op", "a", "b", "val", "name")
    # op in ("inp", "const", "add", "sub", "mul", "div", "neg")
    def __init__(self, op: str, a: int = -1, b: int = -1, val=None, name: str | None = None):
        self.op = op
        self.a = a
        self.b = b
        self.val = val
        self.name = name


class DAG:
    def __init__(self, n: int):
        self.n = n
        self.inputs = input_names(n)
        self.nodes: list[Node] = []
        self.inp_map: dict[str, int] = {}
        self.const_map: dict[Fraction, int] = {}
        self.expr_map: dict[tuple, int] = {}
        self.ret_id: int = -1

    def inp(self, name: str) -> int:
        idx = self.inp_map.get(name)
        if idx is None:
            idx = len(self.nodes)
            self.nodes.append(Node("inp", name=name))
            self.inp_map[name] = idx
        return idx

    def const(self, f: Fraction) -> int:
        if not isinstance(f, Fraction):
            f = Fraction(f)
        idx = self.const_map.get(f)
        if idx is None:
            idx = len(self.nodes)
            self.nodes.append(Node("const", val=f))
            self.const_map[f] = idx
        return idx

    def is_const(self, nid: int) -> bool:
        return self.nodes[nid].op == "const"

    def cval(self, nid: int) -> Fraction:
        return self.nodes[nid].val

    def _intern(self, op: str, a: int, b: int = -1) -> int:
        if op in ("add", "mul") and a > b:
            a, b = b, a
        key = (op, a, b)
        idx = self.expr_map.get(key)
        if idx is None:
            idx = len(self.nodes)
            self.nodes.append(Node(op, a, b))
            self.expr_map[key] = idx
        return idx

    def neg(self, a: int) -> int:
        na = self.nodes[a]
        if na.op == "const":
            v = -na.val
            if const_ok(v):
                return self.const(v)
        if na.op == "neg":
            return na.a
        if na.op == "sub":
            return self.sub(na.b, na.a)
        if na.op == "mul":
            if self.is_const(na.a) and const_ok(-self.cval(na.a)):
                return self.mul(self.const(-self.cval(na.a)), na.b)
            if self.is_const(na.b) and const_ok(-self.cval(na.b)):
                return self.mul(na.a, self.const(-self.cval(na.b)))
        return self._intern("neg", a)

    def add(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "const" and nb.op == "const":
            v = na.val + nb.val
            if const_ok(v):
                return self.const(v)
        if na.op == "const" and na.val == 0:
            return b
        if nb.op == "const" and nb.val == 0:
            return a
        if na.op == "neg" and nb.op != "neg":
            return self.sub(b, na.a)
        if nb.op == "neg" and na.op != "neg":
            return self.sub(a, nb.a)
        if na.op == "neg" and nb.op == "neg":
            return self.neg(self.add(na.a, nb.a))
        if nb.op == "const" and nb.val < 0 and const_ok(-nb.val):
            return self.sub(a, self.const(-nb.val))
        if na.op == "const" and na.val < 0 and const_ok(-na.val):
            return self.sub(b, self.const(-na.val))
        if a == b:
            return self.mul(self.const(Fraction(2)), a)
        return self._intern("add", a, b)

    def sub(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "const" and nb.op == "const":
            v = na.val - nb.val
            if const_ok(v):
                return self.const(v)
        if a == b:
            return self.const(Fraction(0))
        if nb.op == "const" and nb.val == 0:
            return a
        if na.op == "const" and na.val == 0:
            return self.neg(b)
        if nb.op == "neg":
            return self.add(a, nb.a)
        if nb.op == "const" and nb.val < 0 and const_ok(-nb.val):
            return self.add(a, self.const(-nb.val))
        return self._intern("sub", a, b)

    def mul(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if na.op == "const" and nb.op == "const":
            v = na.val * nb.val
            if const_ok(v):
                return self.const(v)
        if (na.op == "const" and na.val == 0) or (nb.op == "const" and nb.val == 0):
            return self.const(Fraction(0))
        if na.op == "const" and na.val == 1:
            return b
        if nb.op == "const" and nb.val == 1:
            return a
        if na.op == "const" and na.val == -1:
            return self.neg(b)
        if nb.op == "const" and nb.val == -1:
            return self.neg(a)
        if na.op == "neg" and nb.op == "neg":
            return self.mul(na.a, nb.a)
        if na.op == "neg" and nb.op == "const" and const_ok(-nb.val):
            return self.mul(na.a, self.const(-nb.val))
        if nb.op == "neg" and na.op == "const" and const_ok(-na.val):
            return self.mul(self.const(-na.val), nb.a)
        # Constant absorption: c1 * (c2 * x) -> (c1*c2) * x
        if na.op == "const" and nb.op == "mul":
            if self.is_const(nb.a):
                v = na.val * self.cval(nb.a)
                if const_ok(v):
                    return self.mul(self.const(v), nb.b)
            if self.is_const(nb.b):
                v = na.val * self.cval(nb.b)
                if const_ok(v):
                    return self.mul(self.const(v), nb.a)
        if nb.op == "const" and na.op == "mul":
            if self.is_const(na.a):
                v = nb.val * self.cval(na.a)
                if const_ok(v):
                    return self.mul(self.const(v), na.b)
            if self.is_const(na.b):
                v = nb.val * self.cval(na.b)
                if const_ok(v):
                    return self.mul(self.const(v), na.a)
        # c1 * (c2 / x) -> (c1*c2) / x
        if na.op == "const" and nb.op == "div" and self.is_const(nb.a):
            v = na.val * self.cval(nb.a)
            if const_ok(v):
                return self.div(self.const(v), nb.b)
        if nb.op == "const" and na.op == "div" and self.is_const(na.a):
            v = nb.val * self.cval(na.a)
            if const_ok(v):
                return self.div(self.const(v), na.b)
        return self._intern("mul", a, b)

    def div(self, a: int, b: int) -> int:
        na, nb = self.nodes[a], self.nodes[b]
        if nb.op == "const":
            if nb.val == 0:
                raise ZeroDivisionError("constant division by zero")
            if nb.val == 1:
                return a
            if nb.val == -1:
                return self.neg(a)
            if na.op == "const":
                v = na.val / nb.val
                if const_ok(v):
                    return self.const(v)
            inv = Fraction(1) / nb.val
            if const_ok(inv):
                return self.mul(self.const(inv), a)
        if na.op == "const" and na.val == 0:
            return self.const(Fraction(0))
        if a == b:
            return self.const(Fraction(1))
        if na.op == "neg" and nb.op == "neg":
            return self.div(na.a, nb.a)
        return self._intern("div", a, b)

    def parse_file(self, path: str) -> int:
        env: dict[str, int] = {}
        raw_ops = 0
        with open(path, "r") as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("return "):
                    tok = line.split()[1]
                    self.ret_id = self._resolve(tok, env)
                    break
                parts = line.split()
                if len(parts) not in (4, 5) or parts[1] != "=":
                    raise ValueError(f"line {lineno}: bad syntax: {line}")
                lhs, op = parts[0], parts[2]
                raw_ops += 1
                if op == "neg":
                    a = self._resolve(parts[3], env)
                    env[lhs] = self.neg(a)
                else:
                    a = self._resolve(parts[3], env)
                    b = self._resolve(parts[4], env)
                    if op == "add":
                        env[lhs] = self.add(a, b)
                    elif op == "sub":
                        env[lhs] = self.sub(a, b)
                    elif op == "mul":
                        env[lhs] = self.mul(a, b)
                    elif op == "div":
                        env[lhs] = self.div(a, b)
                    else:
                        raise ValueError(f"line {lineno}: unknown op {op}")
        if self.ret_id < 0:
            raise ValueError("missing return statement")
        return raw_ops

    def _resolve(self, tok: str, env: dict[str, int]) -> int:
        if tok in env:
            return env[tok]
        if tok in self.inputs:
            return self.inp(tok)
        c = parse_const(tok)
        if c is not None:
            return self.const(c)
        raise ValueError(f"unknown token {tok}")

    def reachable_order(self) -> list[int]:
        visited = set()
        order = []
        stack = [(self.ret_id, False)]
        while stack:
            nid, expanded = stack.pop()
            if expanded:
                order.append(nid)
                continue
            if nid in visited:
                continue
            visited.add(nid)
            node = self.nodes[nid]
            stack.append((nid, True))
            if node.op in ("add", "sub", "mul", "div"):
                if node.b not in visited:
                    stack.append((node.b, False))
                if node.a not in visited:
                    stack.append((node.a, False))
            elif node.op == "neg":
                if node.a not in visited:
                    stack.append((node.a, False))
        return order

    def op_count(self) -> int:
        order = self.reachable_order()
        return sum(1 for nid in order if self.nodes[nid].op not in ("inp", "const"))

    def degree_bound(self) -> int:
        order = self.reachable_order()
        deg = {}
        for nid in order:
            nd = self.nodes[nid]
            if nd.op == "inp":
                deg[nid] = (1, 0)
            elif nd.op == "const":
                deg[nid] = (0, 0)
            elif nd.op == "neg":
                deg[nid] = deg[nd.a]
            elif nd.op in ("add", "sub"):
                na, da = deg[nd.a]
                nb, db = deg[nd.b]
                deg[nid] = (max(na + db, nb + da), da + db)
            elif nd.op == "mul":
                na, da = deg[nd.a]
                nb, db = deg[nd.b]
                deg[nid] = (na + nb, da + db)
            elif nd.op == "div":
                na, da = deg[nd.a]
                nb, db = deg[nd.b]
                deg[nid] = (na + db, da + nb)
        return max(deg[self.ret_id])

    def rebuild_compact(self) -> "DAG":
        """Rebuild DAG keeping only reachable nodes and re-applying all local algebraic rules + CSE."""
        order = self.reachable_order()
        new_dag = DAG(self.n)
        remap: dict[int, int] = {}
        for nid in order:
            nd = self.nodes[nid]
            if nd.op == "inp":
                remap[nid] = new_dag.inp(nd.name)
            elif nd.op == "const":
                remap[nid] = new_dag.const(nd.val)
            elif nd.op == "neg":
                remap[nid] = new_dag.neg(remap[nd.a])
            elif nd.op == "add":
                remap[nid] = new_dag.add(remap[nd.a], remap[nd.b])
            elif nd.op == "sub":
                remap[nid] = new_dag.sub(remap[nd.a], remap[nd.b])
            elif nd.op == "mul":
                remap[nid] = new_dag.mul(remap[nd.a], remap[nd.b])
            elif nd.op == "div":
                remap[nid] = new_dag.div(remap[nd.a], remap[nd.b])
        new_dag.ret_id = remap[self.ret_id]
        return new_dag

    def factor_sums(self) -> "DAG":
        """
        Factor shared multiplicative factors out of additive trees whose internal nodes
        have fanout == 1 (e.g. a*b + a*c -> a*(b+c), a*b - a*c -> a*(b-c), x + c*x -> (1+c)*x).
        Also collects identical terms in additive trees (e.g., x + x -> 2*x, x - x -> 0).
        """
        order = self.reachable_order()
        # Compute fanout within reachable subgraph
        fanout = defaultdict(int)
        fanout[self.ret_id] += 1
        for nid in order:
            nd = self.nodes[nid]
            if nd.op in ("add", "sub", "mul", "div"):
                fanout[nd.a] += 1
                fanout[nd.b] += 1
            elif nd.op == "neg":
                fanout[nd.a] += 1

        # Identify maximal additive trees rooted at nodes where fanout > 1 or parent is non-additive
        # Actually, simpler: rebuild bottom-up, and whenever we hit an add/sub node that is
        # NOT exclusively consumed by another add/sub (or is the root), flatten its single-fanout
        # add/sub subtree into signed terms, combine like terms, and greedily factor common multipliers!
        add_ops = {"add", "sub", "neg"}
        only_add_parent = {}
        parents = defaultdict(list)
        for nid in order:
            nd = self.nodes[nid]
            if nd.op in ("add", "sub", "mul", "div"):
                parents[nd.a].append(nid)
                parents[nd.b].append(nid)
            elif nd.op == "neg":
                parents[nd.a].append(nid)

        for nid in order:
            if nid == self.ret_id:
                only_add_parent[nid] = False
            elif fanout[nid] == 1 and len(parents[nid]) == 1 and self.nodes[parents[nid][0]].op in add_ops:
                only_add_parent[nid] = True
            else:
                only_add_parent[nid] = False

        new_dag = DAG(self.n)
        remap: dict[int, int] = {}

        def collect_terms(root_nid: int, root_sign: int, out: list):
            stk = [(root_nid, root_sign)]
            while stk:
                nid, sign = stk.pop()
                nd = self.nodes[nid]
                if nd.op == "add":
                    if only_add_parent[nd.b]:
                        stk.append((nd.b, sign))
                    else:
                        out.append((sign, remap[nd.b]))
                    if only_add_parent[nd.a]:
                        stk.append((nd.a, sign))
                    else:
                        out.append((sign, remap[nd.a]))
                elif nd.op == "sub":
                    if only_add_parent[nd.b]:
                        stk.append((nd.b, -sign))
                    else:
                        out.append((-sign, remap[nd.b]))
                    if only_add_parent[nd.a]:
                        stk.append((nd.a, sign))
                    else:
                        out.append((sign, remap[nd.a]))
                elif nd.op == "neg":
                    if only_add_parent[nd.a]:
                        stk.append((nd.a, -sign))
                    else:
                        out.append((-sign, remap[nd.a]))
                else:
                    out.append((sign, remap[nid]))

        def emit_sum(terms: list[tuple[Fraction, int]]) -> int:
            # terms: list of (coeff: Fraction, node_id in new_dag)
            # 1. Combine like terms and fold constants
            const_acc = Fraction(0)
            combined: dict[int, Fraction] = defaultdict(Fraction)
            for c, tid in terms:
                if c == 0:
                    continue
                nd = new_dag.nodes[tid]
                if nd.op == "const":
                    const_acc += c * nd.val
                elif nd.op == "mul" and new_dag.is_const(nd.a):
                    combined[nd.b] += c * new_dag.cval(nd.a)
                elif nd.op == "mul" and new_dag.is_const(nd.b):
                    combined[nd.a] += c * new_dag.cval(nd.b)
                else:
                    combined[tid] += c

            active = [(c, tid) for tid, c in combined.items() if c != 0]

            # 2. Greedy common-factor extraction for mul terms (a*b + a*c -> a*(b+c))
            # Only factor when a variable appears in >= 2 mul terms
            while len(active) >= 2:
                # Count occurrences of each factor among mul terms
                factor_terms = defaultdict(list)
                for idx, (c, tid) in enumerate(active):
                    nd = new_dag.nodes[tid]
                    if nd.op == "mul":
                        # Avoid factoring constants
                        if not new_dag.is_const(nd.a):
                            factor_terms[nd.a].append((idx, c, nd.b))
                        if nd.b != nd.a and not new_dag.is_const(nd.b):
                            factor_terms[nd.b].append((idx, c, nd.a))
                best_f = None
                best_cnt = 1
                for f_id, lst in factor_terms.items():
                    if len(lst) > best_cnt:
                        best_cnt = len(lst)
                        best_f = f_id
                if best_f is None:
                    break
                lst = factor_terms[best_f]
                used_idxs = {idx for idx, _, _ in lst}
                inner_terms = [(c, other) for _, c, other in lst]
                inner_sum = emit_sum(inner_terms)
                factored_node = new_dag.mul(best_f, inner_sum)
                new_active = [item for idx, item in enumerate(active) if idx not in used_idxs]
                new_active.append((Fraction(1), factored_node))
                # Re-combine in case factored_node already exists
                recomb = defaultdict(Fraction)
                for c, tid in new_active:
                    if new_dag.is_const(tid):
                        const_acc += c * new_dag.cval(tid)
                    else:
                        recomb[tid] += c
                active = [(c, tid) for tid, c in recomb.items() if c != 0]

            # 3. Build balanced/clean sum of active terms + const_acc
            pos_nodes = []
            neg_nodes = []
            for c, tid in sorted(active, key=lambda x: x[1]):
                if c == 1:
                    pos_nodes.append(tid)
                elif c == -1:
                    neg_nodes.append(tid)
                elif c > 0 and const_ok(c):
                    pos_nodes.append(new_dag.mul(new_dag.const(c), tid))
                elif c < 0 and const_ok(-c):
                    neg_nodes.append(new_dag.mul(new_dag.const(-c), tid))
                else:
                    # Fallback for huge fraction
                    pos_nodes.append(new_dag.mul(new_dag.const(c), tid))

            if const_acc != 0:
                if const_acc > 0 and const_ok(const_acc):
                    pos_nodes.append(new_dag.const(const_acc))
                elif const_acc < 0 and const_ok(-const_acc):
                    neg_nodes.append(new_dag.const(-const_acc))

            if not pos_nodes and not neg_nodes:
                return new_dag.const(Fraction(0))

            # Pairwise balanced tree to keep degree bound lower!
            def reduce_add(lst):
                cur = list(lst)
                while len(cur) > 1:
                    nxt = []
                    for i in range(0, len(cur), 2):
                        if i + 1 < len(cur):
                            nxt.append(new_dag.add(cur[i], cur[i + 1]))
                        else:
                            nxt.append(cur[i])
                    cur = nxt
                return cur[0]

            if pos_nodes and neg_nodes:
                p_res = reduce_add(pos_nodes)
                n_res = reduce_add(neg_nodes)
                return new_dag.sub(p_res, n_res)
            elif pos_nodes:
                return reduce_add(pos_nodes)
            else:
                return new_dag.neg(reduce_add(neg_nodes))

        for nid in order:
            nd = self.nodes[nid]
            if nd.op == "inp":
                remap[nid] = new_dag.inp(nd.name)
            elif nd.op == "const":
                remap[nid] = new_dag.const(nd.val)
            elif nd.op in add_ops and not only_add_parent[nid]:
                terms_raw = []
                collect_terms(nid, 1, terms_raw)
                terms = [(Fraction(s), t) for s, t in terms_raw]
                remap[nid] = emit_sum(terms)
            elif nd.op in add_ops and only_add_parent[nid]:
                # Will be collected by its additive parent; skip building intermediate
                continue
            elif nd.op == "mul":
                remap[nid] = new_dag.mul(remap[nd.a], remap[nd.b])
            elif nd.op == "div":
                remap[nid] = new_dag.div(remap[nd.a], remap[nd.b])

        new_dag.ret_id = remap[self.ret_id]
        return new_dag

    def optimize(self, max_rounds: int = 6, do_factor: bool = True) -> "DAG":
        cur = self.rebuild_compact()
        prev_ops = cur.op_count()
        for _ in range(max_rounds):
            if do_factor:
                cand = cur.factor_sums().rebuild_compact()
                cand_ops = cand.op_count()
                if cand_ops < prev_ops and cand.degree_bound() < LIMIT_64:
                    cur = cand
                    prev_ops = cand_ops
                    continue
            break
        return cur

    def emit(self, out_path: str, header: str | None = None) -> dict:
        order = self.reachable_order()
        names: dict[int, str] = {}
        lines = []
        if header:
            for hline in header.splitlines():
                lines.append(f"# {hline}")
        cnt = 0
        breakdown = {"add": 0, "sub": 0, "mul": 0, "div": 0, "neg": 0}
        for nid in order:
            nd = self.nodes[nid]
            if nd.op == "inp":
                names[nid] = nd.name
            elif nd.op == "const":
                names[nid] = fmt_const(nd.val)
            else:
                cnt += 1
                vname = f"v{cnt}"
                names[nid] = vname
                breakdown[nd.op] += 1
                if nd.op == "neg":
                    lines.append(f"{vname} = neg {names[nd.a]}")
                else:
                    lines.append(f"{vname} = {nd.op} {names[nd.a]} {names[nd.b]}")
        # Handle trivial return (input or constant)
        if self.nodes[self.ret_id].op in ("inp", "const"):
            cnt += 1
            vname = f"v{cnt}"
            lines.append(f"{vname} = add {names[self.ret_id]} 0")
            breakdown["add"] += 1
            ret_name = vname
        else:
            ret_name = names[self.ret_id]
        lines.append(f"return {ret_name}")
        text = "\n".join(lines) + "\n"
        with open(out_path, "w") as f:
            f.write(text)
        return {
            "ops": cnt,
            "breakdown": breakdown,
            "degree_bound": self.degree_bound(),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }


def main():
    ap = argparse.ArgumentParser(description="Team Thermo exact SLP DAG optimizer")
    ap.add_argument("input", help="Input .slp file")
    ap.add_argument("output", help="Output .slp file")
    ap.add_argument("--n", type=int, choices=[5, 6], required=True)
    ap.add_argument("--no-factor", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    dag = DAG(args.n)
    raw_ops = dag.parse_file(args.input)
    in_ops = dag.op_count()
    opt = dag.optimize(max_rounds=args.rounds, do_factor=not args.no_factor)
    info = opt.emit(args.output, header=f"Optimized by Team Thermo slp_opt.py from {os.path.basename(args.input)}")
    dt = time.time() - t0
    print(f"n={args.n}: raw={raw_ops} -> parse_cse={in_ops} -> opt={info['ops']} ops (saved {raw_ops - info['ops']}), deg={info['degree_bound']}, {info['breakdown']}, {dt:.2f}s, sha256={info['sha256'][:12]}")


if __name__ == "__main__":
    main()
