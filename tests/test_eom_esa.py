"""Direct determinant and exact two-electron checks of EE pair densities."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import fci
from pyscf.cc import uccsd

from benchmarks import eom_ops as bench
from electrolites import eom_ops
from electrolites._population import host


def _determinants(mc, p, s):
    from test_ueom_properties import direct

    def pack(t1, t2):
        return uccsd.amplitudes_to_vector(tuple(map(host, t1)), tuple(map(host, t2)))

    t, lam = pack(mc.t1, mc.t2), pack(mc.l1, mc.l2)
    pairs = s['initial']-1, s['final']-1
    r0, g, h = direct(mc.nmo, mc.nocc, t, lam, p['right'], p['left'], pairs)
    assert_allclose(p['r0'], r0, atol=1.e-13)
    for key, target in [('dm_ij', g), ('dm_ji', h)]:
        for block, expect in zip(s[key], target):
            assert_allclose(block, expect, atol=2.e-12, rtol=0., err_msg=key)


def _fci(s, singlet):
    mf = bench.reference(2, restricted=True)
    mol, c = mf.mol, mf.mo_coeff
    solver = fci.FCI(mf, singlet=singlet)
    e, vectors = solver.kernel(nroots=len(s['root_energy'])+1)
    assert np.all(solver.converged)
    i, j = s['initial'], s['final']
    dm = np.asarray([c @ fci.direct_spin1.trans_rdm1(vectors[u], vectors[v], c.shape[1], mol.nelec) @ c.T
                     for u, v in zip(i, j)])
    ref = eom_ops.from_ao(mol, e[j]-e[i], dm, dm.transpose(0, 2, 1),
                          semiclassical=True, angular_points=26)
    errors = {}
    for key in ('energy', 'f_length', 'f_velocity', 'R_length', 'R_velocity', 'R_semiclassical',
                'f_second_length', 'f_second_velocity', 'f_semiclassical', 'df_semiclassical'):
        errors[key] = abs(s[key]-ref[key]).max()
        assert_allclose(s[key], ref[key], atol=2.e-8, rtol=0., err_msg=key)
    print('FCI', len(i), errors)


@pytest.mark.parametrize('charge,n', [(0, 3), (1, 3), (2, 6)])
def test_ee_pairs(charge, n):
    mc, p = bench.solve(bench.reference(charge, restricted=False), n=n)
    s = eom_ops.transient(mc, p, 'all', return_density=True, semiclassical=True, angular_points=26)
    _determinants(mc, p, s)
    assert len(s['energy']) == n*(n-1)//2
    assert np.all(np.diff(s['energy']) >= 0.)
    assert s['skipped_pairs'].shape == (0, 2)
    e = p['e']
    assert_allclose(s['energy'], e[s['final']-1]-e[s['initial']-1])
    assert_allclose(s['f_length'], (2./3)*s['energy']*np.sum(s['dipole_ij']*s['dipole_ji'], axis=1))
    if charge == 2:
        _fci(s, False)
    # Reorder and independently rescale each root, including its scalar.
    scale = np.linspace(.5, 4., n)
    scale[0] *= -1
    rescaled = dict(e=e[::-1], right=p['right'][::-1]*scale[:, None],
                    left=p['left'][::-1]/scale[:, None], r0=p['r0'][::-1]*scale)
    single = eom_ops.transient(mc, rescaled, n, semiclassical=True, angular_points=26)
    idx = s['initial'] == 1
    assert np.all(single['initial'] == n)
    assert_allclose(single['final'], n+1-s['final'][idx])
    for key in ('f_length_tensor', 'f_velocity', 'R_length', 'R_semiclassical', 'f_second_velocity'):
        assert_allclose(single[key], s[key][idx], atol=1.e-10)
    assert 'dm_ij' not in single


def test_selection():
    mc, p = bench.solve(bench.reference(1, restricted=False))
    with pytest.raises(ValueError, match='higher'):
        eom_ops.transient(mc, p, 3)
    with pytest.raises(ValueError, match='one-based'):
        eom_ops.transient(mc, p, False)
    with pytest.raises(ValueError, match='paired'):
        eom_ops.transient(mc, {'e': p['e']})
    with pytest.raises(RuntimeError, match='converge'):
        eom_ops.transient(mc, dict(p, converged=[True, False, True]))
    for options, message in ((dict(r0=0.), 'scalar'), (dict(left=p['left']*2), 'biorthonormal'),
                             (dict(right=p['right'][:, :-1], left=p['left'][:, :-1]), 'dimension'),
                             (dict(e=[0., 1., 2.]), 'positive'), (dict(right=p['right']*np.nan), 'finite')):
        with pytest.raises(ValueError, match=message):
            eom_ops.transient(mc, dict(p, **options))
    with pytest.raises(NotImplementedError, match='real'):
        eom_ops.transient(mc, dict(p, right=p['right']+1j))
    s = eom_ops.transient(mc, dict(p, e=[1., 1.+1.e-9, 2.]), 'all', multipoles=False)
    np.testing.assert_array_equal(s['skipped_pairs'], [[1, 2]])
    assert 'R_length' not in s and 'f_length' in s


def test_unequal_frozen_spaces():
    mf = bench.reference(1, restricted=False)
    mc, p = bench.solve(mf, frozen=[[], [3]])
    assert tuple(mc.nmo) == (4, 3)
    s = eom_ops.transient(mc, p, 'all', return_density=True)
    _determinants(mc, p, s)
    moment = 0.
    overlap = mf.mol.intor_symmetric('int1e_ovlp')
    for d, c, mask in zip(s['dm_ij'], mc.mo_coeff, mc.get_frozen_mask()):
        u = c[:, mask]
        ao = u @ d @ u.T
        assert_allclose(np.einsum('nij,ji->n', ao, overlap), 0., atol=2.e-12)
        moment += np.einsum('xij,nji->nx', mf.mol.intor_symmetric('int1e_r'), ao)
    assert_allclose(s['dipole_ij'], moment, atol=1.e-11)


def test_unequal_nonhermitian():
    from types import SimpleNamespace
    # Every sector is populated, including both same-spin doubles.
    rng = np.random.default_rng(404)
    nmo, nocc = (5, 4), (3, 2)
    size = 38
    t, lam = rng.normal(scale=.18, size=(2, size))
    t1, t2 = uccsd.vector_to_amplitudes(t, nmo, nocc)
    l1, l2 = uccsd.vector_to_amplitudes(lam, nmo, nocc)
    mc = SimpleNamespace(nmo=nmo, nocc=nocc, t1=t1, t2=t2, l1=l1, l2=l2)
    matrix = rng.standard_normal((size, size))
    right, left = matrix[:5], np.linalg.inv(matrix).T[:5]
    p = dict(right=right, left=left, r0=-right @ lam)
    i, j = np.triu_indices(5, 1)
    g, h = eom_ops._pair_densities(mc, p, 5, i, j, np)
    _determinants(mc, p, dict(initial=i+1, final=j+1, dm_ij=g, dm_ji=h))
    # An eigensolver may leave a small overlap between distinct roots.
    # Keep the near-biorthogonal states, without mixing the eigenvectors.
    p['left'] = left.copy()
    p['left'][2] += 3.e-9*left[0]
    g, h = eom_ops._pair_densities(mc, p, 5, i, j, np)
    _determinants(mc, p, dict(initial=i+1, final=j+1, dm_ij=g, dm_ji=h))
