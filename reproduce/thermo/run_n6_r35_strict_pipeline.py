#!/usr/bin/env python3
import os as _p42_os
_P42_REPRO = _p42_os.path.dirname(_p42_os.path.abspath(__file__))
_P42_REPRO = _p42_os.path.dirname(_P42_REPRO)
"""Reproducible Round 35 STRICT #930-parity pipeline: gen_n6_r35(strict=True) -> v3 -> v6b -> v7 -> mitm3_expanded -> v3/v6b/v7."""
import sys
sys.path.insert(0, _p42_os.path.join(_P42_REPRO, 'thermo'))
import gen_n6_r35 as g35
import run_n6_r34_pipeline as p34

def run_pipeline(out_p, strict=True):
    p34.gen = type("M", (), {"build_n6_r34": staticmethod(g35.build_n6_r35)})
    return p34.run_pipeline(out_p, strict=strict)

if __name__ == "__main__":
    out_p = sys.argv[1] if len(sys.argv) > 1 else _p42_os.path.join(_P42_REPRO, 'thermo', 'n6_r35_strict.slp')
    run_pipeline(out_p, strict=True)
