#!/usr/bin/env python3
"""
verify_p42.py - local exact verifier for Physics Commons Problem 42 (gluon-amplitude-slp).

Checks a straight-line program (submission/n5.slp or submission/n6.slp) that claims to compute
S_n = sum_{colours} sum_{helicities} |M(g g -> (n-2) g)|^2   (tree level, SU(3), g_s = 1,
Tr(t^a t^b) = delta^{ab}/2, no initial-state averaging, no identical-particle factor).

This is NOT the official checker (tasks/gluon-amplitude-slp/tests/check.py, gated on Hugging Face).
It re-implements the published rules recovered from the public task statement and from the
official checker's verdict messages, and compares against an independent first-principles
reference (Berends-Giele recursion + Del Duca-Dixon-Maltoni colour decomposition with an SU(3)
colour matrix built from colour traces).  See p42_brief.md for the rule sources and the
remaining ambiguities.

Usage:
  verify_p42.py FILE.slp --n {5,6} [--points 20] [--primes 3] [--seed S] [--no-crosscheck] [--json]
  verify_p42.py --submission DIR [--points 20] [--primes 3] [--seed S] [--json]
  verify_p42.py --selftest [--quick]

Exit status: 0 if valid, 1 if invalid, 2 on usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT_64 = 1 << 64
MAX_OPS = {6: 3_000_000, 5: 1_000_000}
MAX_BYTES = 200 * 1024 * 1024
MAX_LINE = 400
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
INT_RE = re.compile(r"^-?[0-9]+$")
FRAC_RE = re.compile(r"^(-?[0-9]+)/([0-9]+)$")
BINARY = ("add", "sub", "mul", "div")

# Scoring lines from the task statement (built-in records) and the pre-registered strong targets.
SCORE = {
    6: {"B": 1552103, "R": 4323, "T": 1080},
    5: {"B": 86036, "R": 113, "T": 80},
}
# Current community bar to beat (accepted #930, 2026-12-15).
COMMUNITY_BEST = {6: 2227, 5: 83}


class Bad(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# Input names (task.md "Inputs of the program"): 28 n + 8 real inputs
# ---------------------------------------------------------------------------------------------
def input_names(n: int) -> list[str]:
    names = []
    for L in range(1, n + 1):
        for mu in range(4):
            names.append(f"p{L}_{mu}")
        for tag in ("la", "lt"):
            for comp in ("1", "2"):
                for ri in ("r", "i"):
                    names.append(f"{tag}{L}_{comp}{ri}")
        for tag in ("ep", "em"):
            for mu in range(4):
                for ri in ("r", "i"):
                    names.append(f"{tag}{L}_{mu}{ri}")
    for tag in ("rla", "rlt"):
        for comp in ("1", "2"):
            for ri in ("r", "i"):
                names.append(f"{tag}_{comp}{ri}")
    assert len(names) == 28 * n + 8
    return names


def parse_const(tok: str):
    """Return (num, den) for an integer or fraction literal, else None. Raises Bad if out of range."""
    if INT_RE.match(tok):
        num = int(tok)
        if abs(num) >= LIMIT_64:
            raise Bad(f"constant numerator >= 2^64: {tok}")
        return (num, 1)
    m = FRAC_RE.match(tok)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den == 0:
            raise Bad(f"constant with zero denominator: {tok}")
        if abs(num) >= LIMIT_64 or den >= LIMIT_64:
            raise Bad(f"constant numerator or denominator >= 2^64: {tok}")
        return (num, den)
    return None


# ---------------------------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------------------------
def parse_slp(path: str, n: int) -> dict:
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise Bad(f"file larger than 200 MB ({size} bytes)")
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise Bad("file is not ASCII text")
    inputs = set(input_names(n))
    defined: dict[str, int] = {}
    used: set[str] = set()
    prog = []  # (lhs, op, a, b)
    breakdown = {"add": 0, "sub": 0, "mul": 0, "div": 0, "neg": 0}
    deg_n = {k: 1 for k in inputs}
    deg_d = {k: 0 for k in inputs}
    ret = None
    max_deg = 1
    warnings = []

    def operand_deg(tok: str, lineno: int):
        c = parse_const(tok)
        if c is not None:
            return (0, 0)
        if tok in defined:
            used.add(tok)
            return (deg_n[tok], deg_d[tok])
        if tok in inputs:
            return (1, 0)
        if IDENT_RE.match(tok):
            raise Bad(f"line {lineno}: undefined operand {tok!r} (not an input, constant, or earlier name)")
        raise Bad(f"line {lineno}: invalid operand {tok!r}")

    for lineno, line in enumerate(text.split("\n"), 1):
        if line.endswith("\r"):
            line = line[:-1]
        if len(line) > MAX_LINE:
            raise Bad(f"line {lineno}: longer than 400 characters")
        code = line.split("#", 1)[0].strip()
        if not code:
            continue
        if ret is not None:
            raise Bad(f"line {lineno}: statement after 'return'")
        parts = code.split()
        if parts[0] == "return":
            if len(parts) != 2:
                raise Bad(f"line {lineno}: malformed return")
            ret = parts[1]
            if ret in defined:
                used.add(ret)
            elif ret not in inputs and parse_const(ret) is None:
                raise Bad(f"line {lineno}: undefined return value {ret!r}")
            continue
        if len(parts) < 4 or parts[1] != "=":
            raise Bad(f"line {lineno}: malformed statement {code!r}")
        lhs, op = parts[0], parts[2]
        if not IDENT_RE.match(lhs):
            raise Bad(f"line {lineno}: invalid name {lhs!r}")
        if lhs in inputs:
            raise Bad(f"line {lineno}: redefines input {lhs!r}")
        if lhs in defined:
            raise Bad(f"line {lineno}: duplicate assignment to {lhs!r}")
        if op == "neg":
            if len(parts) != 4:
                raise Bad(f"line {lineno}: 'neg' takes exactly 1 operand")
            a, b = parts[3], None
            dn, dd = operand_deg(a, lineno)
        elif op in BINARY:
            if len(parts) != 5:
                raise Bad(f"line {lineno}: '{op}' takes exactly 2 operands")
            a, b = parts[3], parts[4]
            na, da = operand_deg(a, lineno)
            nb, db = operand_deg(b, lineno)
            if op in ("add", "sub"):
                dn, dd = max(na + db, nb + da), da + db
            elif op == "mul":
                dn, dd = na + nb, da + db
            else:
                dn, dd = na + db, da + nb
        else:
            raise Bad(f"line {lineno}: forbidden or unknown operation {op!r} (allowed: add, sub, mul, div, neg)")
        if dn > LIMIT_64 or dd > LIMIT_64:
            raise Bad(f"line {lineno}: formal degree bound exceeds 2^64")
        max_deg = max(max_deg, dn, dd)
        deg_n[lhs], deg_d[lhs] = dn, dd
        defined[lhs] = lineno
        breakdown[op] += 1
        prog.append((lhs, op, a, b))
        if len(prog) > MAX_OPS[n]:
            raise Bad(f"more than {MAX_OPS[n]} operations")
    if ret is None:
        raise Bad("missing 'return <name>' line")
    dead = sorted(set(defined) - used)
    if dead:
        warnings.append(f"{len(dead)} unused (dead) operation line(s), counted in the cost, e.g. {dead[:5]}")
    if ret in inputs or parse_const(ret) is not None:
        warnings.append("return value is an input or a constant")
    ret_deg = max(deg_n.get(ret, 0), deg_d.get(ret, 0))
    return {
        "prog": prog, "ret": ret, "ops": len(prog), "breakdown": breakdown, "sha256": sha,
        "degree_bound": ret_deg, "dead": len(dead), "warnings": warnings, "bytes": size,
    }


def compile_prog(parsed: dict, p: int):
    """Map names to slots for fast modular evaluation."""
    slot = {}
    for k in input_names_cache(parsed["n"]):
        slot[k] = len(slot)
    nin = len(slot)
    consts = {}
    code = []
    for lhs, op, a, b in parsed["prog"]:
        idx = []
        for tok in (a, b):
            if tok is None:
                continue
            if tok in slot:
                idx.append(slot[tok])
            else:
                c = parse_const(tok)
                key = (c[0] % p) * pow(c[1] % p, -1, p) % p
                if key not in consts:
                    consts[key] = len(slot)
                    slot[key] = len(slot)
                idx.append(consts[key])
        if lhs not in slot:
            slot[lhs] = len(slot)
        code.append((op, slot[lhs], idx[0], idx[1] if len(idx) > 1 else -1))
    ret = parsed["ret"]
    if ret in slot:
        rslot = slot[ret]
    else:
        c = parse_const(ret)
        rslot = len(slot)
        consts_extra = (c[0] % p) * pow(c[1] % p, -1, p) % p
        slot[("retconst",)] = rslot
    const_init = [(s, v) for v, s in consts.items()]
    if ret not in slot or ("retconst",) in slot:
        if ret not in input_names_cache(parsed["n"]) and parse_const(ret) is not None:
            c = parse_const(ret)
            const_init.append((rslot, (c[0] % p) * pow(c[1] % p, -1, p) % p))
    return {"code": code, "nslots": len(slot), "nin": nin, "const_init": const_init, "ret": rslot, "slot": slot}


_INPUT_CACHE = {}


def input_names_cache(n):
    if n not in _INPUT_CACHE:
        _INPUT_CACHE[n] = input_names(n)
    return _INPUT_CACHE[n]


def eval_compiled(cp, env_vec, p):
    vals = [0] * cp["nslots"]
    vals[: cp["nin"]] = env_vec
    for s, v in cp["const_init"]:
        vals[s] = v
    for op, dst, ia, ib in cp["code"]:
        x = vals[ia]
        if op == "neg":
            vals[dst] = (-x) % p
            continue
        y = vals[ib]
        if op == "add":
            vals[dst] = (x + y) % p
        elif op == "sub":
            vals[dst] = (x - y) % p
        elif op == "mul":
            vals[dst] = x * y % p
        else:
            if y == 0:
                raise ZeroDivisionError("division by zero in submitted program")
            vals[dst] = x * pow(y, -1, p) % p
    return vals[cp["ret"]]


# ---------------------------------------------------------------------------------------------
# Finite-field arithmetic in F_p[i], p = 7 (mod 8)
# ---------------------------------------------------------------------------------------------
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    for q in small:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def random_prime(bits: int, rng: random.Random) -> int:
    while True:
        p = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        p = p - (p % 8) + 7
        if p.bit_length() == bits and is_prime(p):
            return p


class FP:
    """Complex arithmetic over F_p[i] with p = 7 mod 8 (-1 is a non-residue, 2 is a residue)."""
    __slots__ = ("p", "inv2")

    def __init__(self, p):
        assert p % 8 == 7
        self.p = p
        self.inv2 = (p + 1) // 2

    def mul(self, a, b):
        p = self.p
        return ((a[0] * b[0] - a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0]) % p)

    def add(self, a, b):
        p = self.p
        return ((a[0] + b[0]) % p, (a[1] + b[1]) % p)

    def sub(self, a, b):
        p = self.p
        return ((a[0] - b[0]) % p, (a[1] - b[1]) % p)

    def neg(self, a):
        p = self.p
        return ((-a[0]) % p, (-a[1]) % p)

    def conj(self, a):
        return (a[0], (-a[1]) % self.p)

    def scale(self, a, k):
        p = self.p
        return (a[0] * k % p, a[1] * k % p)

    def inv(self, a):
        p = self.p
        nrm = (a[0] * a[0] + a[1] * a[1]) % p
        if nrm == 0:
            raise ZeroDivisionError
        ni = pow(nrm, -1, p)
        return (a[0] * ni % p, (-a[1]) * ni % p)

    def div(self, a, b):
        return self.mul(a, self.inv(b))

    def sqrt(self, a):
        p = self.p
        a %= p
        r = pow(a, (p + 1) // 4, p)
        return r if r * r % p == a else None

    def zero(self, a):
        return a[0] == 0 and a[1] == 0


def bispinor_to_vec(F: FP, X):
    """X = x_mu sigma^mu = [[x0+x3, x1 - i x2], [x1 + i x2, x0 - x3]] -> (x0, x1, x2, x3)."""
    h = F.inv2
    (a, b), (c, d) = X
    return (F.scale(F.add(a, d), h), F.scale(F.add(b, c), h),
            F.scale(F.mul((0, 1), F.sub(b, c)), h), F.scale(F.sub(a, d), h))


def outer(F: FP, l, lt):
    return ((F.mul(l[0], lt[0]), F.mul(l[0], lt[1])), (F.mul(l[1], lt[0]), F.mul(l[1], lt[1])))


def mdot(p, a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]) % p


def dotc(F: FP, a, b):
    """Minkowski dot product of two complex 4-vectors."""
    r = F.sub(F.sub(F.sub(F.mul(a[0], b[0]), F.mul(a[1], b[1])), F.mul(a[2], b[2])), F.mul(a[3], b[3]))
    return r


def dotc_real(F: FP, a, pv):
    p = F.p
    return ((a[0][0] * pv[0] - a[1][0] * pv[1] - a[2][0] * pv[2] - a[3][0] * pv[3]) % p,
            (a[0][1] * pv[0] - a[1][1] * pv[1] - a[2][1] * pv[2] - a[3][1] * pv[3]) % p)


# ---------------------------------------------------------------------------------------------
# Phase-space points on the real slice (task.md conventions)
# ---------------------------------------------------------------------------------------------
def sample_point(n: int, p: int, rng: random.Random) -> dict:
    """Random massless, momentum-conserving point over F_p on the real slice:
    legs 1,2 incoming (lambdatilde = -conj(lambda)), legs 3..n outgoing (lambdatilde = conj(lambda)),
    all momenta outgoing, sum p_L = 0.  Reference spinor r with rtilde = conj(r)."""
    F = FP(p)
    rc = lambda: (rng.randrange(p), rng.randrange(p))
    for _attempt in range(10000):
        lam, lamt, mom = [], [], []
        for i in range(n - 2):
            l = (rc(), rc())
            sg = p - 1 if i < 2 else 1
            lt = (F.scale(F.conj(l[0]), sg), F.scale(F.conj(l[1]), sg))
            v = bispinor_to_vec(F, outer(F, l, lt))
            if any(c[1] != 0 for c in v):
                continue
            lam.append(l)
            lamt.append(lt)
            mom.append(tuple(c[0] for c in v))
        if len(lam) != n - 2:
            continue
        Q = tuple((-sum(m[k] for m in mom)) % p for k in range(4))
        Q2 = mdot(p, Q, Q)
        if Q2 == 0:
            continue
        u = (rc(), rc())
        um_c = bispinor_to_vec(F, outer(F, u, (F.conj(u[0]), F.conj(u[1]))))
        um = tuple(c[0] for c in um_c)
        uQ = mdot(p, um, Q)
        if uQ == 0:
            continue
        c = Q2 * pow(2 * uQ % p, -1, p) % p
        sc = F.sqrt(c)  # need sqrt(c) in F_p so that k1 = c*u_mom is lambda conj(lambda)
        if sc is None or sc == 0:
            continue
        ln2 = (F.scale(u[0], sc), F.scale(u[1], sc))
        ltn2 = (F.conj(ln2[0]), F.conj(ln2[1]))
        k1 = tuple(um[k] * c % p for k in range(4))
        k2 = tuple((Q[k] - k1[k]) % p for k in range(4))
        a11 = (k2[0] + k2[3]) % p
        if a11 == 0:
            continue
        x = rng.randrange(p)
        y = F.sqrt((a11 - x * x) % p)
        if y is None:
            continue
        l1 = (x, y)
        X12 = (k2[1], (-k2[2]) % p)
        l2 = F.conj(F.div(X12, l1))
        ln1 = (l1, l2)
        ltn1 = (F.conj(l1), F.conj(l2))
        lam += [ln2, ln1]
        lamt += [ltn2, ltn1]
        mom += [k1, k2]
        # sanity: every leg satisfies p = lambda lambdatilde^T with the reality rule, on shell, conserved
        ok = True
        for i in range(n):
            v = bispinor_to_vec(F, outer(F, lam[i], lamt[i]))
            if tuple(cc[0] for cc in v) != tuple(mom[i]) or any(cc[1] != 0 for cc in v):
                ok = False
            if mdot(p, mom[i], mom[i]) != 0:
                ok = False
            if mom[i] == (0, 0, 0, 0):
                ok = False
        if any(sum(m[k] for m in mom) % p for k in range(4)):
            ok = False
        if not ok:
            continue
        r = (rc(), rc())
        rt = (F.conj(r[0]), F.conj(r[1]))
        s2 = F.sqrt(2)
        ep, em = [], []
        bad = False
        for i in range(n):
            ang = F.sub(F.mul(r[0], lam[i][1]), F.mul(r[1], lam[i][0]))        # <r L>
            sq = F.sub(F.mul(rt[0], lamt[i][1]), F.mul(rt[1], lamt[i][0]))     # [r L]
            if F.zero(ang) or F.zero(sq):
                bad = True
                break
            vp = bispinor_to_vec(F, outer(F, r, lamt[i]))
            vm = bispinor_to_vec(F, outer(F, lam[i], rt))
            ep.append(tuple(F.scale(F.div(v, ang), s2) for v in vp))
            em.append(tuple(F.scale(F.div(v, sq), s2) for v in vm))
        if bad:
            continue
        return dict(n=n, p=p, lam=lam, lamt=lamt, mom=mom, r=r, rt=rt, ep=ep, em=em)
    raise RuntimeError("failed to sample a phase-space point")


def env_vector(pt: dict) -> list[int]:
    n = pt["n"]
    env = {}
    for i in range(n):
        L = i + 1
        for mu in range(4):
            env[f"p{L}_{mu}"] = pt["mom"][i][mu]
            env[f"ep{L}_{mu}r"], env[f"ep{L}_{mu}i"] = pt["ep"][i][mu]
            env[f"em{L}_{mu}r"], env[f"em{L}_{mu}i"] = pt["em"][i][mu]
        env[f"la{L}_1r"], env[f"la{L}_1i"] = pt["lam"][i][0]
        env[f"la{L}_2r"], env[f"la{L}_2i"] = pt["lam"][i][1]
        env[f"lt{L}_1r"], env[f"lt{L}_1i"] = pt["lamt"][i][0]
        env[f"lt{L}_2r"], env[f"lt{L}_2i"] = pt["lamt"][i][1]
    env["rla_1r"], env["rla_1i"] = pt["r"][0]
    env["rla_2r"], env["rla_2i"] = pt["r"][1]
    env["rlt_1r"], env["rlt_1i"] = pt["rt"][0]
    env["rlt_2r"], env["rlt_2i"] = pt["rt"][1]
    return [env[k] for k in input_names_cache(n)]


def permute_point(pt: dict, perm) -> dict:
    """Relabel legs: new leg k gets the data of old leg perm[k]."""
    out = dict(pt)
    for key in ("lam", "lamt", "mom", "ep", "em"):
        out[key] = [pt[key][perm[k]] for k in range(pt["n"])]
    return out


# ---------------------------------------------------------------------------------------------
# SU(3) DDM colour matrix from colour traces
# ---------------------------------------------------------------------------------------------
def _commutator_expand(perm, n):
    """Expand Tr(t^1 [t^{p1}, [t^{p2}, ... [t^{p_{n-2}}, t^n]...]]) into signed traces."""
    terms = [(1, (n,))]
    for leg in reversed(perm):
        nxt = []
        for sgn, seq in terms:
            nxt.append((sgn, (leg,) + seq))
            nxt.append((-sgn, seq + (leg,)))
        terms = nxt
    return [(sgn, (1,) + seq) for sgn, seq in terms]


def _trace_overlap(seq1, seq2, nc):
    """sum over colours of Tr(T^{seq1}) Tr(T^{seq2})^dagger for U(nc), times 2^n (Fierz loops)."""
    n = len(seq1)
    rev2 = seq2[::-1]
    pos1 = {leg: i for i, leg in enumerate(seq1)}
    pos2 = {leg: i for i, leg in enumerate(rev2)}
    visited = [False] * n
    loops = 0
    for start in range(n):
        if visited[start]:
            continue
        loops += 1
        cur = start
        while not visited[cur]:
            visited[cur] = True
            leg_b = seq1[(cur + 1) % n]
            leg_c = rev2[(pos2[leg_b] + 1) % n]
            cur = pos1[leg_c]
    return nc ** loops


def ddm_orderings(n):
    """(n-2)! orderings (1, sigma(2..n-1), n), sigma in lexicographic order (0-based legs returned)."""
    return [(0,) + tuple(x - 1 for x in perm) + (n - 1,) for perm in itertools.permutations(range(2, n))]


def colour_matrix(n, nc=3):
    perms = list(itertools.permutations(range(2, n)))
    expanded = [_commutator_expand(pm, n) for pm in perms]
    m = len(perms)
    C = [[0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            acc = 0
            for s1, q1 in expanded[i]:
                for s2, q2 in expanded[j]:
                    acc += s1 * s2 * _trace_overlap(q1, q2, nc)
            C[i][j] = C[j][i] = acc
    return C


# Official SU(3) colour matrices printed in the checker (recovered from a public trace of check.py).
# n = 6: the trace showed rows 1..16 of 24; those 16 rows are compared, the rest is fixed by our
# first-principles construction, which reproduces n = 4, n = 5 and these 16 rows exactly.
OFFICIAL_COLOUR_4 = [[288, 144], [144, 288]]
OFFICIAL_COLOUR_5 = [[1728, 864, 864, 432, 432, 0],
                     [864, 1728, 432, 0, 864, 432],
                     [864, 432, 1728, 864, 0, 432],
                     [432, 0, 864, 1728, 432, 864],
                     [432, 864, 0, 432, 1728, 864],
                     [0, 432, 432, 864, 864, 1728]]
OFFICIAL_COLOUR_6_ROWS_1_16 = [
 [10368, 5184, 5184, 2592, 2592, 0, 5184, 2592, 2592, 1296, 1296, 0, 2592, 1296, 0, 0, 3024, 1728, 1296, 0, 0, 1728, 1728, 1728],
 [5184, 10368, 2592, 0, 5184, 2592, 2592, 5184, 1296, 0, 2592, 1296, 1296, 0, 0, 1728, 1728, 1728, 2592, 1296, 0, 0, 3024, 1728],
 [5184, 2592, 10368, 5184, 0, 2592, 2592, 1296, 0, 0, 3024, 1728, 5184, 2592, 2592, 1296, 1296, 0, 0, 1296, 1728, 1728, 0, 1728],
 [2592, 0, 5184, 10368, 2592, 5184, 1296, 0, 0, 1728, 1728, 1728, 2592, 5184, 1296, 0, 2592, 1296, 1296, 2592, 3024, 1728, 0, 0],
 [2592, 5184, 0, 2592, 10368, 5184, 1296, 2592, 3024, 1728, 0, 0, 0, 1296, 1728, 1728, 0, 1728, 5184, 2592, 2592, 1296, 1296, 0],
 [0, 2592, 2592, 5184, 5184, 10368, 0, 1296, 1728, 1728, 0, 1728, 1296, 2592, 3024, 1728, 0, 0, 2592, 5184, 1296, 0, 2592, 1296],
 [5184, 2592, 2592, 1296, 1296, 0, 10368, 5184, 5184, 2592, 2592, 0, 0, 0, 2592, 1296, 1728, 3024, 0, 1728, 1296, 0, 1728, 1728],
 [2592, 5184, 1296, 0, 2592, 1296, 5184, 10368, 2592, 0, 5184, 2592, 0, 1728, 1296, 0, 1728, 1728, 0, 0, 2592, 1296, 1728, 3024],
 [2592, 1296, 0, 0, 3024, 1728, 5184, 2592, 10368, 5184, 0, 2592, 2592, 1296, 5184, 2592, 0, 1296, 1728, 1728, 0, 1296, 1728, 0],
 [1296, 0, 0, 1728, 1728, 1728, 2592, 0, 5184, 10368, 2592, 5184, 1296, 0, 2592, 5184, 1296, 2592, 3024, 1728, 1296, 2592, 0, 0],
 [1296, 2592, 3024, 1728, 0, 0, 2592, 5184, 0, 2592, 10368, 5184, 1728, 1728, 0, 1296, 1728, 0, 2592, 1296, 5184, 2592, 0, 1296],
 [0, 1296, 1728, 1728, 0, 1728, 0, 2592, 2592, 5184, 5184, 10368, 3024, 1728, 1296, 2592, 0, 0, 1296, 0, 2592, 5184, 1296, 2592],
 [2592, 1296, 5184, 2592, 0, 1296, 0, 0, 2592, 1296, 1728, 3024, 10368, 5184, 5184, 2592, 2592, 0, 1728, 0, 1728, 1728, 1296, 0],
 [1296, 0, 2592, 5184, 1296, 2592, 0, 1728, 1296, 0, 1728, 1728, 5184, 10368, 2592, 0, 5184, 2592, 0, 0, 1728, 3024, 2592, 1296],
 [0, 0, 2592, 1296, 1728, 3024, 2592, 1296, 5184, 2592, 0, 1296, 5184, 2592, 10368, 5184, 0, 2592, 1728, 1728, 1728, 0, 0, 1296],
 [0, 1728, 1296, 0, 1728, 1728, 1296, 0, 2592, 5184, 1296, 2592, 2592, 0, 5184, 10368, 2592, 5184, 1728, 3024, 0, 0, 1296, 2592],
]


# ---------------------------------------------------------------------------------------------
# Reference 1: colour-ordered Berends-Giele recursion with polarisation vectors
# ---------------------------------------------------------------------------------------------
def bg_amplitude(pt, order, hel, override=None):
    """Colour-ordered tree amplitude A(order; hel), hel[leg] = +1 (eps_+) or -1 (eps_-).
    override: optional dict leg -> complex 4-vector replacing that leg's polarisation (Ward test)."""
    p = pt["p"]
    F = FP(p)
    n = len(order)
    m = n - 1
    mom = pt["mom"]

    def pol(leg):
        if override is not None and leg in override:
            return override[leg]
        return pt["ep"][leg] if hel[leg] == 1 else pt["em"][leg]

    P, J = {}, {}
    for i in range(m):
        leg = order[i]
        P[(i, i)] = mom[leg]
        J[(i, i)] = pol(leg)
    invs2 = pow(F.sqrt(2), -1, p)
    inv2 = F.inv2
    for length in range(2, m + 1):
        for i in range(m - length + 1):
            j = i + length - 1
            Pij = tuple((P[(i, j - 1)][k] + P[(j, j)][k]) % p for k in range(4))
            P[(i, j)] = Pij
            s = mdot(p, Pij, Pij)
            acc = [(0, 0)] * 4
            # three-gluon vertices, divided by sqrt(2)
            for k in range(i, j):
                J1, P1 = J[(i, k)], P[(i, k)]
                J2, P2 = J[(k + 1, j)], P[(k + 1, j)]
                d12 = dotc(F, J1, J2)
                c2 = F.scale(dotc_real(F, J1, P2), 2)
                c1 = F.scale(dotc_real(F, J2, P1), 2)
                for mu in range(4):
                    dp = (P1[mu] - P2[mu]) % p
                    v = F.add(F.add(F.scale(d12, dp), F.mul(J2[mu], c2)), F.neg(F.mul(J1[mu], c1)))
                    acc[mu] = F.add(acc[mu], F.scale(v, invs2))
            # four-gluon vertices (coefficient 1/2 on the two cross terms)
            for k1 in range(i, j - 1):
                J1 = J[(i, k1)]
                for k2 in range(k1 + 1, j):
                    J2 = J[(k1 + 1, k2)]
                    J3 = J[(k2 + 1, j)]
                    d13 = dotc(F, J1, J3)
                    d12 = F.scale(dotc(F, J1, J2), inv2)
                    d23 = F.scale(dotc(F, J2, J3), inv2)
                    for mu in range(4):
                        v = F.sub(F.sub(F.mul(J2[mu], d13), F.mul(J3[mu], d12)), F.mul(J1[mu], d23))
                        acc[mu] = F.add(acc[mu], v)
            if length < m:
                if s == 0:
                    raise ZeroDivisionError("internal propagator on shell")
                iv = pow(s, -1, p)
                J[(i, j)] = [F.scale(a, iv) for a in acc]
            else:
                return dotc(F, acc, pol(order[m]))
    raise RuntimeError("unreachable")


def sn_berends_giele(pt, C=None):
    """S_n = sum_h sum_{s,t} A_s(h) C[s][t] conj(A_t(h)) via Berends-Giele."""
    p = pt["p"]
    n = pt["n"]
    orders = ddm_orderings(n)
    if C is None:
        C = colour_matrix(n)
    m = len(orders)
    total = 0
    for hels in itertools.product((1, -1), repeat=n):
        hel = dict(enumerate(hels))
        amps = [bg_amplitude(pt, o, hel) for o in orders]
        for s in range(m):
            a = amps[s]
            for t in range(m):
                b = amps[t]
                total += C[s][t] * (a[0] * b[0] + a[1] * b[1])
        total %= p
    return total


# ---------------------------------------------------------------------------------------------
# Reference 2: spinor-helicity formulae (Parke-Taylor MHV / conjugate MHV, BCFW for NMHV)
# ---------------------------------------------------------------------------------------------
class Pole(Exception):
    pass


def _ang(F, legs, i, j):
    a = legs[i][0]
    b = legs[j][0]
    return F.sub(F.mul(a[0], b[1]), F.mul(a[1], b[0]))


def _sqr(F, legs, i, j):
    a = legs[i][1]
    b = legs[j][1]
    return F.sub(F.mul(a[0], b[1]), F.mul(a[1], b[0]))


def _div(F, a, b):
    if F.zero(b):
        raise Pole()
    return F.div(a, b)


def _pow4(F, a):
    a2 = F.mul(a, a)
    return F.mul(a2, a2)


def spinor_amplitude(F, legs, hel):
    """Colour-ordered amplitude from spinor-helicity formulae. legs: list of (lambda, lambdatilde)
    in colour order; hel: list of +-1 (+1 = positive helicity)."""
    p = F.p
    n = len(legs)
    minus = [k for k in range(n) if hel[k] == -1]
    plus = [k for k in range(n) if hel[k] == 1]
    # Three-point amplitudes have one leg of the minority helicity, so the n > 3 vanishing rule
    # (fewer than two legs of either helicity) must not be applied to n = 3.
    if n != 3 and (len(minus) < 2 or len(plus) < 2):
        return (0, 0)
    if n == 3 and (len(minus) == 0 or len(plus) == 0):
        return (0, 0)
    if n == 3:
        if len(minus) == 2:
            i, j = minus
            k = plus[0]
            num3 = F.mul(_ang(F, legs, i, j), F.mul(_ang(F, legs, i, j), _ang(F, legs, i, j)))
            den3 = F.mul(_ang(F, legs, j, k), _ang(F, legs, k, i))
            # Special three-point kinematics with all angle brackets zero: the MHV three-point
            # amplitude vanishes (0/0 resolved by the holomorphic branch being absent).
            if F.zero(den3):
                if F.zero(num3):
                    return (0, 0)
                raise Pole()
            return F.div(num3, den3)
        i, j = plus
        k = minus[0]
        num = F.mul(_sqr(F, legs, i, j), F.mul(_sqr(F, legs, i, j), _sqr(F, legs, i, j)))
        den3 = F.mul(_sqr(F, legs, j, k), _sqr(F, legs, k, i))
        if F.zero(den3):
            if F.zero(num):
                return (0, 0)
            raise Pole()
        return F.div(num, den3)
    if len(minus) == 2:
        i, j = minus
        den = (1, 0)
        for k in range(n):
            den = F.mul(den, _ang(F, legs, k, (k + 1) % n))
        return _div(F, _pow4(F, _ang(F, legs, i, j)), den)
    if len(plus) == 2:
        i, j = plus
        den = (1, 0)
        for k in range(n):
            den = F.mul(den, _sqr(F, legs, (k + 1) % n, k))
        val = _div(F, _pow4(F, _sqr(F, legs, i, j)), den)
        return F.neg(val) if n % 2 == 1 else val
    res = bcfw(F, legs, hel)
    if res is None:
        raise Pole()
    return res


def _valid_shifts(hel):
    """BCFW shifts with vanishing boundary term. [i,j> shift (lamt_i += z lamt_j, lam_j -= z lam_i)
    is valid unless (h_i, h_j) = (+,-); <i,j] shift (lamt_j += z lamt_i, lam_i -= z lam_j) is valid
    unless (h_i, h_j) = (-,+)."""
    n = len(hel)
    out = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if not (hel[i] == 1 and hel[j] == -1):
                out.append((i, j, "sq"))
            if not (hel[i] == -1 and hel[j] == 1):
                out.append((i, j, "an"))
    # prefer shifts of adjacent legs (fewer channels), deterministic order
    out.sort(key=lambda t: (min((t[1] - t[0]) % n, (t[0] - t[1]) % n) != 1, t[0], t[1], t[2]))
    return out


def bcfw(F, legs, hel):
    """NMHV amplitude by BCFW.

    The textbook helicity rule excludes shifts with a non-vanishing boundary term, but for some
    non-adjacent shifts that rule is not sufficient: an allowed-looking shift can return a finite
    wrong value.  Valid shifts agree with each other, so the value returned is the one produced by
    the largest number of shifts (at least two).  If no value is repeated, the recursion is treated
    as unresolved.
    """
    counts = {}
    for (i, j, typ) in _valid_shifts(hel):
        try:
            v = _bcfw_shift(F, legs, hel, i, j, typ)
        except Pole:
            continue
        counts[v] = counts.get(v, 0) + 1
    if not counts:
        return None
    best = max(counts, key=lambda v: counts[v])
    if counts[best] < 2:
        return None
    return best


def _bcfw_shift(F, legs0, hel0, i, j, typ):
    p = F.p
    n = len(legs0)
    idx = [(i + k) % n for k in range(n)]
    legs = [legs0[t] for t in idx]
    hel = [hel0[t] for t in idx]
    jj = idx.index(j)
    total = (0, 0)
    for length in range(2, n - 1):
        for s in range(n):
            block = [(s + t) % n for t in range(length)]
            if 0 not in block or jj in block:
                continue
            Pm = [[(0, 0)] * 2, [(0, 0)] * 2]
            for t in block:
                X = outer(F, legs[t][0], legs[t][1])
                for r in range(2):
                    for c in range(2):
                        Pm[r][c] = F.add(Pm[r][c], X[r][c])
            det = F.sub(F.mul(Pm[0][0], Pm[1][1]), F.mul(Pm[0][1], Pm[1][0]))
            li, lj = legs[0], legs[jj]
            if typ == "sq":
                M = outer(F, li[0], lj[1])            # p_i(z) = p_i + z lambda_i lambdatilde_j
            else:
                M = outer(F, lj[0], li[1])            # p_i(z) = p_i - z lambda_j lambdatilde_i
                M = tuple(tuple(F.neg(x) for x in row) for row in M)
            lin = F.sub(F.add(F.mul(Pm[0][0], M[1][1]), F.mul(M[0][0], Pm[1][1])),
                        F.add(F.mul(Pm[0][1], M[1][0]), F.mul(M[0][1], Pm[1][0])))
            if F.zero(lin):
                raise Pole()
            z = F.neg(F.div(det, lin))
            Ls = list(legs)
            if typ == "sq":
                Ls[0] = (li[0], tuple(F.add(li[1][k], F.mul(z, lj[1][k])) for k in range(2)))
                Ls[jj] = (tuple(F.sub(lj[0][k], F.mul(z, li[0][k])) for k in range(2)), lj[1])
            else:
                Ls[jj] = (lj[0], tuple(F.add(lj[1][k], F.mul(z, li[1][k])) for k in range(2)))
                Ls[0] = (tuple(F.sub(li[0][k], F.mul(z, lj[0][k])) for k in range(2)), li[1])
            Ph = [[(0, 0)] * 2, [(0, 0)] * 2]
            for t in block:
                X = outer(F, Ls[t][0], Ls[t][1])
                for r in range(2):
                    for c in range(2):
                        Ph[r][c] = F.add(Ph[r][c], X[r][c])
            lamP, row = None, None
            for r in range(2):
                if not F.zero(Ph[r][0]) or not F.zero(Ph[r][1]):
                    lamP, row = (Ph[r][0], Ph[r][1]), r
                    break
            if lamP is None:
                raise Pole()
            col = 0 if not F.zero(lamP[0]) else 1
            # P_hat = lambda_P (lambdatilde_P)^T, rank 1: lambda_P is a column, lambdatilde_P a row.
            lamP = (Ph[0][col], Ph[1][col])
            ltP = (F.div(Ph[row][0], Ph[row][col]), F.div(Ph[row][1], Ph[row][col]))
            left_idx = block
            right_idx = [(s + length + t) % n for t in range(n - length)]
            for hP in (1, -1):
                left_legs = [Ls[t] for t in left_idx] + [(lamP, ltP)]
                left_h = [hel[t] for t in left_idx] + [-hP]   # internal leg of the left amplitude: -h_P
                right_legs = [(lamP, ltP)] + [Ls[t] for t in right_idx]
                right_h = [hP] + [hel[t] for t in right_idx]
                AL = spinor_amplitude(F, left_legs, left_h)
                AR = spinor_amplitude(F, right_legs, right_h)
                total = F.add(total, _div(F, F.mul(AL, AR), det))
    return total


def sn_spinor(pt, C=None):
    """S_n from spinor-helicity amplitudes (Parke-Taylor + BCFW) and the DDM colour sum.
    The internal-leg sign convention of the recursion is fixed once by calibration against
    Berends-Giele (see selftest); returns None if a pole could not be resolved."""
    p = pt["p"]
    F = FP(p)
    n = pt["n"]
    orders = ddm_orderings(n)
    if C is None:
        C = colour_matrix(n)
    m = len(orders)
    total = 0
    for hels in itertools.product((1, -1), repeat=n):
        amps = []
        for o in orders:
            legs = [(pt["lam"][l], pt["lamt"][l]) for l in o]
            hh = [hels[l] for l in o]
            try:
                amps.append(spinor_amplitude(F, legs, hh))
            except Pole:
                return None
        for s in range(m):
            a = amps[s]
            for t in range(m):
                b = amps[t]
                total += C[s][t] * (a[0] * b[0] + a[1] * b[1])
        total %= p
    return total


# ---------------------------------------------------------------------------------------------
# Closed analytic checks
# ---------------------------------------------------------------------------------------------
def s4_formula(pt):
    p = pt["p"]
    mom = pt["mom"]
    s = 2 * mdot(p, mom[0], mom[1]) % p
    t = 2 * mdot(p, mom[0], mom[2]) % p
    u = 2 * mdot(p, mom[0], mom[3]) % p
    val = 3 - t * u * pow(s * s % p, -1, p) - u * s * pow(t * t % p, -1, p) - s * t * pow(u * u % p, -1, p)
    return 1152 * val % p


def s5_formula(pt):
    """S_5 = 432 (sum_{i<j} d_ij^4) (sum over the 12 unoriented 5-cycles of prod 1/d_edge), d = p_i.p_j."""
    p = pt["p"]
    mom = pt["mom"]
    d = {}
    for i in range(5):
        for j in range(i + 1, 5):
            d[(i, j)] = mdot(p, mom[i], mom[j])
    sum4 = sum(pow(v, 4, p) for v in d.values()) % p
    cyc = 0
    for perm in itertools.permutations(range(1, 5)):
        seq = (0,) + perm
        prod = 1
        for k in range(5):
            a, b = seq[k], seq[(k + 1) % 5]
            prod = prod * d[(min(a, b), max(a, b))] % p
        cyc += pow(prod, -1, p)
    cyc = cyc % p * ((p + 1) // 2) % p  # each unoriented cycle counted twice
    return 432 * sum4 % p * cyc % p


# ---------------------------------------------------------------------------------------------
# Scoring (task.md)
# ---------------------------------------------------------------------------------------------
def track_score(n, c):
    B, R, T = SCORE[n]["B"], SCORE[n]["R"], SCORE[n]["T"]
    if c is None:
        return 0.0
    if c >= B:
        return 0.0
    if c > R:
        return 30 * math.log(B / c) / math.log(B / R)
    if c == R:
        return 30.0
    return 30 + 70 * min(1.0, math.log(R / c) / math.log(R / T))


# ---------------------------------------------------------------------------------------------
# Verification driver
# ---------------------------------------------------------------------------------------------
def verify_file(path, n, points=20, primes=3, seed=None, crosscheck=True, verbose=False):
    t0 = time.time()
    res = {"file": path, "n": n, "valid": False}
    try:
        parsed = parse_slp(path, n)
    except Bad as e:
        res["error"] = f"syntax/format: {e}"
        res["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.isfile(path) else None
        return res
    res.update({
        "op_count": parsed["ops"], "breakdown": parsed["breakdown"], "sha256": parsed["sha256"],
        "degree_bound": parsed["degree_bound"], "dead_ops": parsed["dead"], "warnings": parsed["warnings"],
    })
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    bit_plan = [61, 64, 160]
    prime_list = [random_prime(bit_plan[k % 3], rng) for k in range(primes)]
    C = colour_matrix(n)
    per_prime = max(1, math.ceil(points / primes))
    tested = 0
    skipped = 0
    mismatches = []
    ratios = set()
    cross = {"checked": 0, "agree": 0, "unresolved": 0}
    pt_checks = {"mhv_amplitudes_checked": 0, "mhv_mismatches": 0}
    for p in prime_list:
        cp = compile_prog(dict(parsed, n=n), p)
        names = input_names_cache(n)
        for _ in range(per_prime):
            for _try in range(20):
                pt = sample_point(n, p, rng)
                try:
                    ref = sn_berends_giele(pt, C)
                    val = eval_compiled(cp, env_vector(pt), p)
                except ZeroDivisionError:
                    skipped += 1
                    continue
                break
            else:
                res["error"] = "could not find a non-singular point"
                return res
            tested += 1
            if val != ref:
                ratio = (val * pow(ref, -1, p) % p) if ref != 0 else None
                mismatches.append({"prime": str(p), "program": str(val), "reference": str(ref),
                                   "ratio_program_over_reference": str(ratio)})
                ratios.add(ratio)
            if crosscheck:
                s2 = sn_spinor(pt, C)
                if s2 is None:
                    cross["unresolved"] += 1
                else:
                    cross["checked"] += 1
                    if s2 == ref:
                        cross["agree"] += 1
                if n == 5:
                    cross.setdefault("analytic_s5", {"checked": 0, "agree": 0})
                    cross["analytic_s5"]["checked"] += 1
                    if s5_formula(pt) == ref:
                        cross["analytic_s5"]["agree"] += 1
    res["primes_tested"] = [str(p) for p in prime_list]
    res["prime_bits"] = [p.bit_length() for p in prime_list]
    res["points_tested"] = tested
    res["points_skipped_singular"] = skipped
    res["mismatches"] = len(mismatches)
    if mismatches:
        res["first_mismatches"] = mismatches[:3]
        if len(ratios) == 1 and None not in ratios:
            r = ratios.pop()
            res["constant_ratio_program_over_reference"] = str(r)
            res["note"] = "program equals a constant multiple of S_n: normalisation is off"
    if crosscheck:
        res["crosscheck_spinor_helicity_vs_berends_giele"] = cross
    ok = tested > 0 and not mismatches
    if crosscheck and cross["checked"] and cross["agree"] != cross["checked"]:
        ok = False
        res["error"] = "internal reference cross-check failed (spinor-helicity vs Berends-Giele)"
    res["valid"] = ok
    if ok:
        c = parsed["ops"]
        res["beats_community_best"] = c < COMMUNITY_BEST[n]
        res["community_best"] = COMMUNITY_BEST[n]
        res["track_score_vs_builtin_records"] = math.floor(track_score(n, c) * 1e4) / 1e4
    res["seconds"] = round(time.time() - t0, 2)
    return res


def verify_submission(d, points=20, primes=3, seed=None, crosscheck=True):
    out = {"submission_dir": d, "tracks": {}}
    found = False
    all_ok = True
    for n in (6, 5):
        f = os.path.join(d, f"n{n}.slp")
        if os.path.isfile(f):
            found = True
            r = verify_file(f, n, points, primes, seed, crosscheck)
            out["tracks"][f"n{n}"] = r
            all_ok = all_ok and r["valid"]
    if not found:
        out["valid"] = False
        out["error"] = f"no n6.slp or n5.slp in {d}"
        return out
    out["valid"] = all_ok
    c6 = out["tracks"].get("n6", {}).get("op_count") if out["tracks"].get("n6", {}).get("valid") else None
    c5 = out["tracks"].get("n5", {}).get("op_count") if out["tracks"].get("n5", {}).get("valid") else None
    V = 0.8 * track_score(6, c6) + 0.2 * track_score(5, c5)
    out["weighted_score_V"] = math.floor(V * 1e4) / 1e4
    return out


def physics_checks(seed=7, perms=8):
    """Independent checks of the reference itself."""
    rng = random.Random(seed)
    out = {"colour": {}, "analytic": {}, "spinor_vs_bg": {}, "permutation": {}, "ward": {}}
    out["colour"]["n4_matches_official"] = colour_matrix(4) == OFFICIAL_COLOUR_4
    out["colour"]["n5_matches_official"] = colour_matrix(5) == OFFICIAL_COLOUR_5
    out["colour"]["n6_rows_1_16_match_official"] = colour_matrix(6)[:16] == OFFICIAL_COLOUR_6_ROWS_1_16
    for bits in (61, 64, 160):
        p = random_prime(bits, rng)
        for n in (4, 5, 6):
            pt = sample_point(n, p, rng)
            C = colour_matrix(n)
            bg = sn_berends_giele(pt, C)
            sp = sn_spinor(pt, C)
            out["spinor_vs_bg"][f"bits{bits}_n{n}"] = (sp == bg and sp is not None)
            if n == 4:
                out["analytic"][f"bits{bits}_S4"] = (bg == s4_formula(pt))
            if n == 5:
                out["analytic"][f"bits{bits}_S5"] = (bg == s5_formula(pt))
            if n in (5, 6):
                bad = 0
                allp = list(itertools.permutations(range(n)))
                rng.shuffle(allp)
                for perm in allp[:perms]:
                    if sn_berends_giele(permute_point(pt, perm), C) != bg:
                        bad += 1
                out["permutation"][f"bits{bits}_n{n}"] = {"checked": perms, "mismatches": bad}
                wbad = 0
                wcnt = 0
                orders = ddm_orderings(n)
                for leg in range(n):
                    mom = tuple((x, 0) for x in pt["mom"][leg])
                    for hels in itertools.product((1, -1), repeat=n):
                        hel = dict(enumerate(hels))
                        for o in orders:
                            a = bg_amplitude(pt, o, hel, override={leg: mom})
                            wcnt += 1
                            if a != (0, 0):
                                wbad += 1
                out["ward"][f"bits{bits}_n{n}"] = {"checked": wcnt, "nonzero": wbad}
    flat = []
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, bool):
            flat.append(x)
    walk(out["colour"])
    walk(out["analytic"])
    walk(out["spinor_vs_bg"])
    ok = all(flat)
    for group in ("permutation", "ward"):
        for v in out[group].values():
            if v.get("mismatches", v.get("nonzero", 0)) != 0:
                ok = False
    out["ok"] = ok
    return out


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def selftest(quick=False):
    import tempfile
    report = {"selftest": True, "cases": []}
    def case(name, ok, detail=None):
        item = {"name": name, "ok": bool(ok)}
        if detail is not None:
            item["detail"] = detail
        report["cases"].append(item)

    phys = physics_checks(seed=7, perms=4 if quick else 8)
    report["physics"] = phys
    case("reference_physics_checks", phys["ok"])

    pts = 3 if quick else 6
    b5 = os.path.join(HERE, "baselines", "baseline_n5.slp")
    b6 = os.path.join(HERE, "baselines", "baseline_n6.slp")
    r5 = verify_file(b5, 5, points=pts, primes=3, seed=11, crosscheck=True)
    case("baseline_n5_valid", r5.get("valid") and r5.get("mismatches") == 0, {"op_count": r5.get("op_count"), "points": r5.get("points_tested")})
    r6 = verify_file(b6, 6, points=3 if quick else 6, primes=3, seed=12, crosscheck=not quick)
    case("baseline_n6_valid", r6.get("valid") and r6.get("mismatches") == 0, {"op_count": r6.get("op_count"), "points": r6.get("points_tested"), "crosscheck": r6.get("crosscheck_spinor_helicity_vs_berends_giele")})

    accepted = [
        (os.path.join(HERE, "sources", "ref930", "submission", "n5.slp"), 5, 83),
        (os.path.join(HERE, "sources", "ref930", "submission", "n6.slp"), 6, 2227),
    ]
    for path, n, expect in accepted:
        if not os.path.isfile(path):
            case(f"accepted_n{n}_present", False, path)
            continue
        rr = verify_file(path, n, points=3, primes=3, seed=13, crosscheck=False)
        case(f"accepted_n{n}_matches_reference", rr.get("valid") and rr.get("op_count") == expect,
             {"op_count": rr.get("op_count"), "degree_bound": rr.get("degree_bound"), "mismatches": rr.get("mismatches")})

    with tempfile.TemporaryDirectory() as td:
        # forbidden operation
        bad = os.path.join(td, "pow.slp")
        _write(bad, "a = pow p1_0 p1_1\nreturn a\n")
        rr = verify_file(bad, 5, points=1, primes=1, seed=1, crosscheck=False)
        case("rejects_forbidden_op", (not rr["valid"]) and "forbidden" in rr.get("error", ""), rr.get("error"))

        bad = os.path.join(td, "syntax.slp")
        _write(bad, "a = add p1_0\nreturn a\n")
        rr = verify_file(bad, 5, points=1, primes=1, seed=1, crosscheck=False)
        case("rejects_bad_syntax", not rr["valid"], rr.get("error"))

        bad = os.path.join(td, "undef.slp")
        _write(bad, "a = add p1_0 missing\nreturn a\n")
        rr = verify_file(bad, 5, points=1, primes=1, seed=1, crosscheck=False)
        case("rejects_undefined_operand", not rr["valid"], rr.get("error"))

        bad = os.path.join(td, "redef.slp")
        _write(bad, "p1_0 = add p1_1 p1_2\nreturn p1_0\n")
        rr = verify_file(bad, 5, points=1, primes=1, seed=1, crosscheck=False)
        case("rejects_input_redefinition", not rr["valid"], rr.get("error"))

        bad = os.path.join(td, "noreturn.slp")
        _write(bad, "a = add p1_0 p1_1\n")
        rr = verify_file(bad, 5, points=1, primes=1, seed=1, crosscheck=False)
        case("rejects_missing_return", not rr["valid"], rr.get("error"))

        # wrong value: baseline plus 1
        wrong = os.path.join(td, "wrong.slp")
        src = open(b5).read().rstrip().splitlines()
        ret = src[-1].split()[1]
        src[-1] = f"wrong = add {ret} 1"
        src.append("return wrong")
        _write(wrong, "\n".join(src) + "\n")
        rr = verify_file(wrong, 5, points=3, primes=3, seed=5, crosscheck=False)
        case("rejects_wrong_value", (not rr["valid"]) and rr.get("mismatches", 0) > 0, {"mismatches": rr.get("mismatches")})

        # normalisation off by constant factor 2
        scaled = os.path.join(td, "scaled.slp")
        src = open(b5).read().rstrip().splitlines()
        ret = src[-1].split()[1]
        src[-1] = f"scaled = mul {ret} 2"
        src.append("return scaled")
        _write(scaled, "\n".join(src) + "\n")
        rr = verify_file(scaled, 5, points=3, primes=3, seed=6, crosscheck=False)
        case("reports_constant_normalisation_ratio",
             (not rr["valid"]) and rr.get("constant_ratio_program_over_reference") == "2",
             {"ratio": rr.get("constant_ratio_program_over_reference")})

        # unary minus counts as one operation
        negp = os.path.join(td, "neg.slp")
        src = open(b5).read().rstrip().splitlines()
        ret = src[-1].split()[1]
        src[-1] = f"n1 = neg {ret}"
        src.append("n2 = neg n1")
        src.append("return n2")
        _write(negp, "\n".join(src) + "\n")
        rr = verify_file(negp, 5, points=3, primes=3, seed=8, crosscheck=False)
        case("double_neg_preserves_value_and_counts_neg",
             rr.get("valid") and rr.get("op_count") == r5.get("op_count") + 2 and rr.get("breakdown", {}).get("neg") == 2,
             {"op_count": rr.get("op_count"), "neg": rr.get("breakdown", {}).get("neg")})

    report["ok"] = all(c["ok"] for c in report["cases"])
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Local exact verifier for Physics Commons Problem 42")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--n", type=int, choices=(5, 6))
    ap.add_argument("--submission")
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--primes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-crosscheck", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        rep = selftest(quick=args.quick)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    if args.submission:
        rep = verify_submission(args.submission, args.points, args.primes, args.seed, not args.no_crosscheck)
        print(json.dumps(rep, indent=1))
        return 0 if rep.get("valid") else 1
    if not args.file or args.n is None:
        ap.print_usage()
        return 2
    rep = verify_file(args.file, args.n, args.points, args.primes, args.seed, not args.no_crosscheck)
    print(json.dumps(rep, indent=1))
    return 0 if rep.get("valid") else 1


if __name__ == "__main__":
    sys.exit(main())
