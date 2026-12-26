#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""
Team Thermo — n = 6 Round 15 Deterministic Generator.
Upgrades over Round 14 (3,247 ops):
  1. Shared V_idx = conj(ang(1, a)) * sand_val(0, 1, a, b) * conj(ang(c_, 5)) == v_klt[bi]
     across dB, dC, and M64_LP (M64_LP: 117 -> 80 ops, -37 ops raw).
  2. Folded conj(ang(1, a)) into dC_base_a and conj(ang(c_, 5)) into dB_base_c via
     cached SuperComplexHelper.csq(ang) (reused by ang4 in nmhv_u) and combined
     1 / (s3 * norm2(1, a)), eliminating inv_ang(1, a), inv_ang(c_, 5), and inv_ang_chain.
  3. Folded c2[0] into base_phi (saving 4 muls across dB_base_c & dC_base_a) and
     optimal (gauge=(0,1,5), bidx=(0,1,2,3), p0=1, ldl_perm=(0,1,2,3)).
  4. Upgraded post-optimizer assoc_opt_v4 (adds multi-term add/sub tree distributive factoring).
"""
import os, sys, itertools
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import semantic_cse as sc
import assoc_opt_v4 as aopt4

def build_r15_module():
    with open(_p42_os.path.join(_P42_REPRO, 'thermo', 'gen_n6_r14_v2.py')) as f:
        src = f.read()

    # 1. Cache csq in SuperComplexHelper
    src = src.replace(
        """    def __init__(self, g):
        super().__init__(g)
        self._sq_cache = {}""",
        """    def __init__(self, g):
        super().__init__(g)
        self._sq_cache = {}
        self._csq_cache = {}""", 1
    ).replace(
        """    def csq(self, a):
        g = self.g
        if a in self._sq_cache:
            r2, i2 = self._sq_cache[a]
            re = g.sub(r2, i2)
        else:
            re = g.mul(g.sub(a[0], a[1]), g.add(a[0], a[1]))
        im = g.mul(g.const(Fraction(2)), g.mul(a[0], a[1]))
        return (re, im)""",
        """    def csq(self, a):
        if a in self._csq_cache:
            return self._csq_cache[a]
        g = self.g
        if a in self._sq_cache:
            r2, i2 = self._sq_cache[a]
            re = g.sub(r2, i2)
        else:
            re = g.mul(g.sub(a[0], a[1]), g.add(a[0], a[1]))
        im = g.mul(g.const(Fraction(2)), g.mul(a[0], a[1]))
        res = (re, im)
        self._csq_cache[a] = res
        return res""", 1
    )

    # 2. Fold c2[0] into inv_dA_pref_real (and compensate by * c4[0] in S_nmhv)
    src = src.replace(
        "    inv_dA_pref_real = g.mul(s3(5, 0, 1), inv_c234_2)",
        "    inv_dA_pref_real = g.mul(g.mul(s3(5, 0, 1), inv_c234_2), c2[0])", 1
    ).replace(
        "    c02_c52 = g.mul(c2[0], c2[5])\n    c02_c12 = g.mul(c2[0], c2[1])",
        "    c02_c52 = c2[5]\n    c02_c12 = c2[1]", 1
    ).replace(
        "    S_nmhv = g.mul(g.const(Fraction(432) * d_scale / Fraction(4)), g.mul(g.mul(inv_nmhv_scale, dA0_norm2), S_nmhv_inner))",
        "    S_nmhv = g.mul(g.const(Fraction(432) * d_scale / Fraction(4)), g.mul(g.mul(g.mul(inv_nmhv_scale, c4[0]), dA0_norm2), S_nmhv_inner))", 1
    )

    # 3. Fold conj(ang(c_, 5)) into dB_base_c and conj(ang(1, a_)) into dC_base_a
    src = src.replace(
        """    dB_base_c = {}
    for c_ in used_c:
        fac = g.neg(g.mul(g.mul(inv_s3(c_, 5, 0), c02_c52), c2[c_]))
        ia = cmul_u(inv_ang(c_, 5), inv_50_neg)
        if c_ == c0:
            base = cmul_u(phi_no_c0, ia)
        else:
            # phi_full * inv_sand_raw(c_,5,0,1) = phi_no_c0 * rat_c(c_) !!
            base = cmul_u(phi_no_c0, cmul_u(rat_c(c_), ia))
        dB_base_c[c_] = ch.cscale(base, fac)""",
        """    dB_base_c = {}
    for c_ in used_c:
        if is_unit_ang(c_, 5):
            fac = g.neg(g.mul(g.mul(inv_s3(c_, 5, 0), c02_c52), c2[c_]))
            ia = inv_50_neg
        else:
            fac = g.neg(g.mul(g.mul(g.mul(inv_s3(c_, 5, 0), inv_n2(c_, 5)), c02_c52), c2[c_]))
            angc5_sq_conj = ch.cconj(ch.csq(ang_cache[(c_, 5)]))
            ia = cmul_u(angc5_sq_conj, inv_50_neg)
        if c_ == c0:
            base = cmul_u(phi_no_c0, ia)
        else:
            base = cmul_u(phi_no_c0, cmul_u(rat_c(c_), ia))
        dB_base_c[c_] = ch.cscale(base, fac)""", 1
    ).replace(
        """    inv_01 = inv_ang(0, 1)
    dC_base_a = {}
    for a_ in used_a:
        fac = g.mul(g.mul(inv_s3(0, 1, a_), c02_c12), c2[a_])
        ia = cmul_u(inv_ang(1, a_), inv_01)
        if a_ == a0:
            base = cmul_u(ia, phi_no_a0)
        else:
            # phi_full * inv_sand_raw(a_,0,1,5) = phi_no_a0 * rat_a(a_) !!
            base = cmul_u(ia, cmul_u(rat_a(a_), phi_no_a0))
        dC_base_a[a_] = ch.cscale(base, fac)""",
        """    inv_01 = inv_ang(0, 1)
    dC_base_a = {}
    for a_ in used_a:
        if is_unit_ang(1, a_):
            fac = g.mul(g.mul(inv_s3(0, 1, a_), c02_c12), c2[a_])
            ia = inv_01
        else:
            inv_s3_n1a = g.div(ch.one, g.mul(s3(0, 1, a_), norm2(1, a_)))
            fac = g.mul(g.mul(inv_s3_n1a, c02_c12), c2[a_])
            ang1a_sq_conj = ch.cconj(ch.csq(ang_cache[(1, a_)]))
            ia = cmul_u(ang1a_sq_conj, inv_01)
        if a_ == a0:
            base = cmul_u(ia, phi_no_a0)
        else:
            base = cmul_u(ia, cmul_u(rat_a(a_), phi_no_a0))
        dC_base_a[a_] = ch.cscale(base, fac)""", 1
    ).replace(
        '    dA_list = []; dB_list = []; dC_list = []',
        '    dA_list = []; dB_list = []; dC_list = []; V_basis_map = {}', 1
    ).replace(
        """        if c_ in tB_shared_c:
            tb = tB_shared_c[c_] if a < b else ch.cneg(tB_shared_c[c_])
            dB = ch.cmul(tb, ch.cmul(ch.cconj(inv_ang(1, a)), inv_sand_raw(0, c_, 5, b)))
        else:
            dB = ch.cmul(dB_base_c[c_], ch.cmul(ch.cconj(inv_ang_chain(1, a, b)), inv_sand_raw(0, c_, 5, b)))
        dB_list.append((c_, dB))

        if a in tC_shared_a:
            tc = tC_shared_a[a] if b < c_ else ch.cneg(tC_shared_a[a])
            dC = ch.cmul(tc, ch.cmul(ch.cconj(inv_ang(c_, 5)), inv_sand_raw(0, 1, a, b)))
        else:
            dC = ch.cmul(dC_base_a[a], ch.cmul(ch.cconj(inv_ang_chain(b, c_, 5)), inv_sand_raw(0, 1, a, b)))
        dC_list.append((a, dC))""",
        """        s_01ab = sand_val(0, 1, a, b)
        V_idx = cmul_u(ch.cconj(ang(1, a)), s_01ab)
        V_idx = cmul_u(V_idx, ch.cconj(ang(c_, 5)))
        V_basis_map[(a, b, c_)] = V_idx
        inv_V_idx = ch.cinv(V_idx)
        neg_inv_V_idx = ch.cneg(inv_V_idx)

        if c_ in tB_shared_c:
            tb = tB_shared_c[c_] if a < b else ch.cneg(tB_shared_c[c_])
            dB = ch.cmul(tb, neg_inv_V_idx)
        else:
            dB = ch.cmul(ch.cmul(dB_base_c[c_], ch.cconj(inv_ang(a, b))), neg_inv_V_idx)
        dB_list.append((c_, dB))

        if a in tC_shared_a:
            tc = tC_shared_a[a] if b < c_ else ch.cneg(tC_shared_a[a])
            dC = ch.cmul(tc, inv_V_idx)
        else:
            dC = ch.cmul(ch.cmul(dC_base_a[a], ch.cconj(inv_ang(b, c_))), inv_V_idx)
        dC_list.append((a, dC))""", 1
    ).replace(
        """    v_klt = []
    for a, b, c_ in ALL_PERMS:
        inner = sand_val(0, 1, a, b)
        v = ch.cmul(ch.cconj(ang(1, a)), inner)
        if not is_unit_ang(c_, 5): v = ch.cmul(v, ch.cconj(ang(c_, 5)))
        elif ang(c_, 5)[0] != ch.one: v = ch.cneg(v)
        v_klt.append(v)""",
        """    v_klt = []
    for a, b, c_ in ALL_PERMS:
        if (a, b, c_) in V_basis_map:
            v = V_basis_map[(a, b, c_)]
        else:
            inner = sand_val(0, 1, a, b)
            v = cmul_u(ch.cconj(ang(1, a)), inner)
            v = cmul_u(v, ch.cconj(ang(c_, 5)))
        v_klt.append(v)""", 1
    )

    ns = {"__file__": _p42_os.path.join(_P42_REPRO, 'thermo', 'gen_n6_r14_v2.py')}
    exec(compile(src, "gen_n6_r15_core.py", "exec"), ns)
    return ns

def main():
    ns = build_r15_module()
    gauge = (0, 1, 5)
    bidx = (0, 1, 2, 3)
    p0 = 1
    perm = (1, 2, 0, 3)

    dag, counts = ns["build_n6_r12_phi"](*gauge, basis_idx=bidx, ldl_perm=perm, p0=p0, hel_mask=0)
    raw_path = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r15_raw.slp')
    out_r15 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r15.slp')
    out_n6 = _p42_os.path.join(_P42_REPRO, 'thermo', 'n6.slp')

    info = dag.optimize().emit(raw_path, header=f"Team Thermo n=6 R15 {gauge} {bidx} p0={p0} {perm}")
    print(f"Raw DAG: {info['ops']} ops, stage_counts={counts}")

    hdr, ops, ret = sc.parse_slp(raw_path)
    hdr, opt_ops, opt_ret = aopt4.full_opt_v4(hdr, ops, ret, verbose=True)
    sha1 = sc.write_slp(out_r15, hdr, opt_ops, opt_ret)
    sha2 = sc.write_slp(out_n6, hdr, opt_ops, opt_ret)
    assert sha1 == sha2
    print(f"Emitted {out_n6}: {len(opt_ops)} ops, sha256={sha2}")

if __name__ == "__main__":
    main()
