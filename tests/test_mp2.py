"""Conventional MP2's (ia|jb) build (I3).

``electrolites/fastmp2.py`` replaces ``int4c2e.get_int4c2e_ovov`` with a
blocked half transformation. Test three batch layouts using identical
GPU4PySCF integrals (bar 1e-12) and with the production s/p and Hermite corrections
(bar 1e-12 across layouts). Compare the latter to independent CPU libcint
integrals (bar 1e-11) and check water RMP2 against CPU MP2 (bar 1e-10 Eh).

    python tests/test_mp2.py
"""
import os
import sys
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import cupy as cp
import numpy as np
import electrolites
electrolites.patch_all()
from electrolites import fastmp2
from pyscf import ao2mo, gto
from pyscf import scf as cpu_scf
from pyscf.mp import mp2 as cpu_mp2
from gpu4pyscf import scf
from gpu4pyscf.mp import mp2
from gpu4pyscf.scf import int4c2e

GLY = os.path.join(HERE, 'benchmarks', 'molecules', 'glycine.xyz')


def check_ovov():
    mol = gto.M(atom=GLY, basis='def2-tzvp', verbose=0)
    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.kernel()
    nocc = mol.nelectron // 2
    co = cp.asarray(mf.mo_coeff[:, :nocc])
    cv = cp.asarray(mf.mo_coeff[:, nocc:])
    ref = int4c2e._get_int4c2e_ovov_orig(mol, co, cv)
    coeff = (cp.asnumpy(co), cp.asnumpy(cv))
    cpu = cp.asarray(ao2mo.general(mol, coeff*2, compact=False)).reshape(ref.shape)
    print(f'glycine/def2-tzvp ovov: max|stock - libcint| = {float(abs(ref-cpu).max()):.2e}')

    def build():
        return cp.asarray(int4c2e.get_int4c2e_ovov(mol, co, cv)).reshape(ref.shape)

    ok = True
    auto = None
    for label, env in (('auto batch', {}), ('5 per batch', {'FASTMP2_BATCH': '5'}),
                       ('host result', {'FASTMP2_HOST': '1', 'FASTMP2_BATCH': '7'})):
        with patch.dict(os.environ, env):
            # Isolate transformation errors from the single-root quadrature
            # change. A recording Mock would retain every AO tile in memory.
            with (patch('electrolites._eri_sp.Coulomb.fill', lambda *args: None),
                  patch.dict(os.environ, {'FASTMP2_MD_MIN_L': 'off'})):
                stock_err = float(abs(build() - ref).max())
            corrected = build()
        if auto is None:
            auto = corrected
        batch_err = float(abs(corrected - auto).max())
        cpu_err = float(abs(corrected - cpu).max())
        good = stock_err < 1.e-12 and batch_err < 1.e-12 and cpu_err < 1.e-11
        ok &= good
        print(f'glycine/def2-tzvp ovov, {label}: same-integral stock {stock_err:.2e}, '
              f'batch {batch_err:.2e}, libcint {cpu_err:.2e}  {"ok" if good else "FAIL"}')
    return ok


def check_energy():
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467',
                basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    e_gpu = mp2.MP2(mf).kernel()[0]
    mfc = cpu_scf.RHF(mol)
    mfc.conv_tol = 1e-12
    mfc.kernel()
    e_cpu = cpu_mp2.MP2(mfc).kernel()[0]
    err = abs(float(e_gpu) - e_cpu)
    good = err < 1e-10 and fastmp2.STATS['calls'] > 0
    print(f'water/cc-pvdz RMP2 e_corr: GPU {float(e_gpu):.12f} CPU {e_cpu:.12f}'
          f'  |diff| {err:.1e}  {"ok" if good else "FAIL"}')
    return good


if __name__ == '__main__':
    ok = check_ovov()
    ok &= check_energy()
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)
