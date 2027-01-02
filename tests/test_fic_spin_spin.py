"""Rank-two spin transitions compared with an all-M Pauli contraction."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist

from benchmarks.fic_spin_spin import check, references, solve
from electrolites import fic_spin_spin as spin


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _compare(name, fit, model, backend, **kwargs):
    roots, z, both, target, errors = check(name, fit, model, backend, **kwargs)
    assert np.max(errors[:3]) < 1.e-12 and errors[3] < 1.e-10, errors
    assert both.metadata['contracted_spin_tensors']
    assert both.metadata['contracted_spin_spin']
    assert not both.metadata['all_electron_vectors']
    assert both.metadata['ssc_coupling'] == 'full'
    assert_allclose(both.ssc, both.ssc.conj().T, atol=1.e-14, rtol=0.)
    assert np.max(abs(target)) > 1.e-8
    if name == 'h5':
        assert target.shape == (6, 6)
        assert np.max(abs(target[:2, 2:])) > 1.e-9
    else:
        assert target.shape == (9, 9)
        assert_allclose(target[0, :4], 0., atol=1.e-14, rtol=0.)
        assert np.max(abs(target[0, 4:])) > 1.e-9
        assert np.max(abs(target[1:4, 4:])) > 1.e-9
    with pytest.raises(ValueError, match='already'):
        both.with_spin_spin()
    return roots, z, both


@pytest.mark.parametrize('name, fit, method', [
    ('h5', True, 'ddci3'), ('h6', False, 'mrci'), ('lih3', False, 'nevpt4'),
])
def test_pauli(name, fit, method):
    roots, z, so = _compare(name, fit, method, 'cpu', davidson=method == 'mrci')
    labels = np.array([s for _, s, _ in so.labels])
    equal = labels[:, None] == labels
    same = spin.state_interaction(roots, z, davidson=method == 'mrci')
    assert_allclose(same.ssc, np.where(equal, so.ssc, 0.), atol=1.e-13, rtol=0.)
    assert_allclose(same.soc, so.soc, atol=1.e-13, rtol=0.)
    if name == 'h6':
        assert so.metadata['davidson']
        assert so.spin_spin_zfs(1).residual_cm < 1.e-9
    if name == 'lih3':
        assert so.metadata['order'] == 4
        # A phase-sensitive element with a single lowering step and
        # a frozen inactive pair. Reverse the spin sectors as well.
        rev = spin.state_interaction(roots[::-1], z, coupling='full', g_factor=2.)
        ids = [4, 5, 6, 7, 8, 1, 2, 3, 0]
        assert_allclose(rev.ssc, so.ssc[np.ix_(ids, ids)]*(2./nist.G_ELECTRON)**2,
                        atol=1.e-13, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, method', [('h5', False, 'mrci'), ('h6', True, 'nevpt4')])
def test_gpu(name, fit, method):
    _compare(name, fit, method, 'gpu', integral_backend='gpu')


def test_guards():
    refs, nf = references('h6', False)
    roots = solve(refs, nf, 'nevpt4', 'cpu')
    z = np.zeros((3, 6, 6))
    run = spin.state_interaction
    with pytest.raises(ValueError, match='orthogonal'):
        run([roots[1], roots[1]], z, coupling='full')
    with pytest.raises(ValueError, match='common FIC-NEVPT'):
        run([roots[0], replace(roots[1], renormalize=False)], z)
    with pytest.raises(ValueError, match='MRCI'):
        run(roots, z, davidson=True)
    with pytest.raises(ValueError, match='coupling'):
        run(roots, z, coupling='all')
    with pytest.raises(MemoryError, match='max_memory'):
        run(roots, z, max_memory=10.)
    with pytest.raises(ValueError, match='at least'):
        run([], z)
    with pytest.raises(ValueError, match='antisymmetric'):
        run(roots, z+1.)
    with pytest.raises(ValueError, match='g_factor'):
        run(roots, z, g_factor=-1.)
    with pytest.raises(ValueError, match='backend'):
        run(roots, z, backend='cuda')


def test_distinct_nonorthogonal_roots():
    from electrolites import fic_nevpt_spin as pt
    from electrolites.fic_nevpt import fic_nevpt

    refs, nfrozen = references('h6', False)
    mc = refs[1]
    mc.fcisolver.nroots = 2
    mc.kernel(mc.mo_coeff)
    a, b = [fic_nevpt(mc, order=3, root=i, nfrozen=nfrozen) for i in (0, 1)]
    assert abs(pt.transition(a, b).overlap) > 1.e-6
    with pytest.raises(ValueError, match='orthogonal'):
        spin.state_interaction([a, b], np.zeros((3, 6, 6)), coupling='full')
