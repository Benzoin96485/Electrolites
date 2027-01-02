"""Quadratic non-normal-ordered FIC-MRCC against dense determinant matrices."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks.fic_mrcc import CASES, check, reference
from electrolites.fic_mrcc import fic_mrcc


def _check(name, fitted, backend):
    r, errors = check(name, fitted, backend)
    assert max(errors) < 1.e-8, errors
    assert r.dimension == sum(r.class_dimensions.values())
    assert r.converged and r.residual <= 1.e-10
    assert r.e_corr == r.e_linear+r.e_quadratic
    assert r.e_tot == r.e_ref+r.e_corr
    dm = r.linearized_rdm1()
    ne = gto.M(atom=CASES[name][0], charge=CASES[name][1], spin=CASES[name][2],
               basis='sto-3g', unit='Bohr', verbose=0).nelectron
    assert abs(dm.trace()-ne) < 1.e-11
    assert_allclose(dm, dm.T, atol=1.e-12, rtol=0.)
    if name == 'h4':
        assert abs(r.e_quadratic) > 1.e-4
    if name == 'lih-fc':
        assert abs(dm[0, 0]-2.) < 1.e-12
    return r


@pytest.mark.parametrize('name, fitted', [
    ('h4', False), ('h4-3', True), ('h5', False),
    ('lih', False), ('lih-fc', True), ('lih-ion', False),
])
def test_commutators(name, fitted):
    _check(name, fitted, 'cpu')


@pytest.mark.parametrize('name', ['h4', 'h5'])
def test_active_rotation(name):
    mc, nf = reference(name)
    r = fic_mrcc(mc, nfrozen=nf, conv_tol=1.e-10)
    mo = mc.mo_coeff.copy()
    a = slice(mc.ncore, mc.ncore+mc.ncas)
    q, _ = np.linalg.qr(np.random.default_rng(23).normal(size=(mc.ncas, mc.ncas)))
    mo[:, a] = mo[:, a] @ q
    mc.kernel(mo)
    t = fic_mrcc(mc, nfrozen=nf, conv_tol=1.e-10)
    assert r.converged and t.converged and r.class_dimensions == t.class_dimensions
    assert_allclose(t.e_tot, r.e_tot, atol=1.e-9, rtol=0.)
    assert_allclose(t.linearized_rdm1(True), r.linearized_rdm1(True), atol=1.e-9, rtol=0.)


def test_guards():
    mc, _ = reference('h4')
    for key, val in [('nfrozen', -1), ('root', 1), ('max_cycle', -1), ('conv_tol', 0.),
                     ('thresh', np.nan), ('max_memory', 0.), ('backend', 'other')]:
        with pytest.raises(ValueError, match=key):
            fic_mrcc(mc, **{key: val})
    with pytest.raises(MemoryError, match='max_memory'):
        fic_mrcc(mc, max_memory=.0001)
    r = fic_mrcc(mc, max_cycle=0)
    assert not r.converged and r.residual > 1.e-4 and r.iterations == 0
    with pytest.raises(ValueError, match='converge'):
        r.linearized_rdm1()
    mc.converged = False
    with pytest.raises(ValueError, match='converge'):
        fic_mrcc(mc)
    fitted, _ = reference('h4', True)
    with pytest.raises(ValueError, match='explicit fit'):
        fic_mrcc(fitted)


def test_no_excitations():
    mol = gto.M(atom='H 0 0 0; H 0 0 .8', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2).run()
    r = fic_mrcc(mc)
    assert r.converged and r.residual == r.e_corr == 0.
    assert r.dimension == r.iterations == 0
    assert_allclose(r.linearized_rdm1(True), mc.make_rdm1(), atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('name, fitted', [('h4', False), ('h5', True), ('lih-fc', True)])
def test_gpu(name, fitted):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    assert isinstance(_check(name, fitted, 'gpu')._x, cp.ndarray)


@pytest.mark.parametrize('name', [
    'ch2-natural', 'ch2-fc', 'ch2-triplet', 'nh2-fc', 'lih2', 'h4', 'h4open', 'h4-triplet',
    'h4-ghost', 'h4open-ghost', 'h4-321', 'lih-24', 'beh2-23',
])
def test_archive(name):
    """Check fixed ORCA orbitals even if the native AUTOCI stage aborted."""
    import json

    from benchmarks.fic_mrcc_orca import DATA, replay

    entry = json.loads(DATA.read_text())[name]
    rows = list(replay(name, entry))
    assert len(rows) == (2 if name == 'lih2' else 1)
    for row in rows:
        assert row['residual'] < 1.e-10
        assert abs(row['dref']) < 1.e-8
        if entry['normal']:
            assert abs(row['dtot']) < 1.e-8
            assert abs(row['dcorr']) < 1.e-8
            assert abs(row['dwref']) < 1.e-7
            if name == 'ch2-natural':
                assert abs(row['dnative_dm']) < 1.e-8
        else:
            assert entry['returncode'] == 0 and 'e_tot' not in entry
            assert 'FilePointer' in row['native_failure']
            assert abs(row['ddense']) < 1.e-9
            assert row['ddensity'] < 1.e-8
