"""GPU CVS-EOM roots against independent CPU PySCF right actions.

Run python tests/test_cvs_gpu.py. Tiny cases diagonalize the entire
projected matrix. Larger ones use independent CPU residuals.
"""
import os
from unittest.mock import patch

import cupy as cp
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import df, gto, scf
from pyscf.cc import dfccsd, dfuccsd, eom_rccsd, eom_uccsd

from electrolites import cvs
from electrolites.dfccsd import DFCCSD
from electrolites.dfuccsd import DFUCCSD


WATER = 'O 0 0 0; H 0 .757 .587; H .015 -.757 .587'
NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
H2CO = 'C 0 0 0; O 0 0 1.21; H 0 .94 -.59; H 0 -.94 -.59'


def _reference(mf, mc, uhf):
    if uhf:
        ref = dfuccsd.UCCSD(mf.to_uhf(), frozen=mc.frozen, mo_coeff=mc.mo_coeff,
                            mo_occ=mc.mo_occ)
        ref.t1, ref.t2 = mc.t1, mc.t2
    else:
        ref = dfccsd.RCCSD(mf, frozen=mc.frozen)
        ref.t1, ref.t2 = cp.asnumpy(mc.t1), cp.asnumpy(mc.t2)
    ref.with_df = df.DF(mf.mol, auxbasis=df.make_auxbasis(mf.mol, mp2fit=True))
    ref.e_corr = mc.e_corr
    return ref


def check(mc, obj, kind, n, dense, core=0, spin=None):
    imds = obj.make_imds(obj._cc.ao2mo())
    roots = cvs.solve(mc, core, kind, nroots=n, spin=spin)
    assert roots.converged.all()
    p = roots.space
    assert p.full_size == obj.vector_size()
    assert roots.vectors.shape == (n, p.full_size)
    assert_allclose(roots.vectors, p.expand(p.restrict(roots.vectors)), atol=0)
    res = []
    for w, v in zip(roots.energies, roots.vectors):
        sigma = obj.matvec(v, imds)
        res.append(np.linalg.norm(p.restrict(sigma - w*v)))
        # At least one discarded coupling is nonzero: this is a projection
        # of the operator, not simply a change of the initial guess.
        assert np.linalg.norm(sigma - w*v) > 1e-6
    if dense:
        matrix = np.column_stack([p.restrict(obj.matvec(p.expand(x), imds))
                                  for x in np.eye(p.size)])
        vals = np.linalg.eigvals(matrix)
        target = np.sort(vals.real[abs(vals.imag) < 1e-9])[:n]
        assert_allclose(roots.energies, target, atol=1e-8, rtol=0)
        with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1'}):
            left = cvs.solve(mc, core, kind, nroots=n, left=True, spin=spin,
                             guess=roots.vectors)
        assert left.converged.all()
        assert_allclose(left.energies, target, atol=1e-8, rtol=0)
        dual = left.vectors
        if kind == 'EE' and np.isscalar(mc.nocc):
            dual = cvs._singlet_dual(dual, mc.nocc, mc.nmo-mc.nocc)
        for w, lv in zip(left.energies, p.restrict(dual)):
            res.append(np.linalg.norm(matrix.T @ lv - w*lv) / np.linalg.norm(lv))
    print(kind, spin, f'{p.size}/{p.full_size}', roots.energies, 'residual', max(res))
    assert max(res) < 1e-8
    return roots


def run(method, basis, frozen=None):
    uhf = method != 'RHF'
    atom = H2CO if frozen else (NH2 if uhf else WATER)
    mol = gto.M(atom=atom, basis=basis, spin=int(uhf), verbose=0)
    mf = getattr(scf, method)(mol).run(conv_tol=1e-12)
    mc = (DFUCCSD if uhf else DFCCSD)(mf.to_gpu(), frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 150
    assert_raises(RuntimeError, cvs.solve, mc, 0)
    mc.kernel()
    assert mf.converged and mc.converged
    ref = _reference(mf, mc, uhf)
    ip = (eom_uccsd if uhf else eom_rccsd).EOMIP(ref)
    ee = eom_uccsd.EOMEESpinKeep(ref) if uhf else eom_rccsd.EOMEESinglet(ref)
    dense = basis == 'sto-3g'
    print(method, basis, 'frozen', frozen)
    if frozen:
        # H2CO with O 1s frozen. C 1s is full column 1, active column 0.
        assert_raises(ValueError, cvs.solve, mc, 0)
        check(mc, ip, 'IP', 1, dense, core=1)
        check(mc, ee, 'EE', 2, dense, core=1)
        return
    roots = check(mc, ip, 'IP', 2 if uhf else 1, dense)
    check(mc, ee, 'EE', 3, dense)
    if uhf:
        assert_raises(ValueError, cvs.absorption, mc, None)
        assert_raises(ValueError, mc.dyson_orbitals, 'EA', core=0)
        assert_raises(ValueError, mc.dyson_orbitals, spin='beta')
        d = mc.dyson_orbitals('IP', nroots=2, core=0)
        assert_allclose(d.energies, roots.energies, rtol=0, atol=1e-8)
        assert_allclose(d.left @ d.right.T, np.eye(2), atol=1e-7)
        assert_allclose(d.left, roots.space.expand(roots.space.restrict(d.left)), atol=0)
        for s in (0, 1):
            ao = np.einsum('pi,ij,pj->p', d.charged_ao[s], mf.get_ovlp(), d.ground_ao[s])
            assert_allclose(ao, d.spin_residue[:, s], atol=1e-10)
        assert np.all((d.pole_strength > .5) & (d.pole_strength < 1.1))
        print('Dyson strengths', d.pole_strength)
        if dense:
            for s, spin in enumerate(('alpha', 'beta')):
                selected = check(mc, ip, 'IP', 1, True, {spin: 0}, spin)
                dx = mc.dyson_orbitals(core={spin: 0}, spin=spin, koopmans=True)
                assert_allclose(dx.energies, selected.energies, atol=1e-8, rtol=0)
                assert_allclose(dx.spin_residue[:, 1-s], 0., atol=1e-12)
                assert abs(dx.charged_mo[s][0, 0]) > .5
    else:
        assert_raises(ValueError, cvs.solve, mc, 0, nroots=2, koopmans=True)
        assert_raises(ValueError, cvs.solve, mc, 0, guess=[np.zeros(ip.vector_size())])
        assert_raises(ValueError, cvs.solve, mc, 0, nroots=2, guess=[roots.vectors[0]]*2)
        assert_raises(ValueError, cvs.solve, mc, 0, nroots=0)
    if dense:
        a, spec = cvs.absorption(mc, 0, 3, with_density=True)
        assert a.converged.all() and np.isfinite(spec['f']).all()
        for key in ('dm_0k', 'dm_k0'):
            for block in spec[key]:
                assert block.shape[0] == 3
                assert_allclose(block.trace(axis1=1, axis2=2), 0., atol=1e-10)


if __name__ == '__main__':
    run('RHF', 'sto-3g')
    run('UHF', 'sto-3g')
    run('UHF', 'cc-pvdz')
    run('ROHF', 'cc-pvdz')
    run('RHF', 'cc-pvdz')
    run('RHF', 'sto-3g', frozen=1)
    print('all passed')
