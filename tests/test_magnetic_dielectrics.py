"""All-electron magnetic response for equilibrium Gaussian PCM fields."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

from benchmarks import magnetic_pcm as bench
from electrolites import _vcd, magnetizability as mag, nmr
from electrolites.ncs import ncs


@pytest.mark.parametrize('method,fit,spin', bench.CASES)
def test_complex_energies_currents_moments(method, fit, spin):
    row = bench.check(method, fit, spin)
    assert row['zero'] < 1.e-9
    assert row['shielding'] < 1.5e-5
    assert max(row['spin_rotation'], row['rotational']) < 1.e-7
    assert max(row['total'], row['explicit'], row['response']) < 2.e-6
    assert max(row[t] for t in bench.TERMS) < 2.e-6
    if method == 'COSMO':
        assert row['charge'] < 1.e-10
    else:
        assert row['charge'] > 1.e-4


def _wet(method, eps=7., xc=None):
    m = gto.M(atom=bench.nmr_ri.NH2, spin=1, basis='sto-3g', unit='Bohr', verbose=0)
    if xc:
        base = dft.UKS(m, xc=xc)
        base.grids.atom_grid, base.grids.prune = (25, 74), None
    else:
        base = scf.UHF(m)
    mf = base.PCM()
    mf.with_solvent.set(method=method, eps=eps, lebedev_order=11)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert mf.converged
    return mf


@pytest.mark.parametrize('method', bench.METHODS)
def test_unit_dielectric(method):
    mf = _wet(method, eps=1.)
    dry = mf.undo_solvent()
    for calculate in (nmr.shielding, mag.magnetizability, mag.rotational_g, mag.spin_rotation):
        assert_allclose(calculate(mf)['total'], calculate(dry)['total'], atol=1.e-9, rtol=0.)
    wet = nmr.spin_spin(mf, [(0, 1)])
    vacuum = nmr.spin_spin(dry, [(1, 0)])
    for term in wet['K']:
        assert_allclose(wet['K'][term][0], vacuum['K'][term][0].T, atol=1.e-7, rtol=0.)


@pytest.mark.parametrize('method,xc', [('COSMO', 'pbe0'), ('IEFPCM', 'camb3lyp'),
                                       ('SS(V)PE', 'tpssh')])
def test_response_and_decomposition(method, xc):
    mf = _wet(method, xc=xc)
    pcm = mf.with_solvent
    q = pcm._intermediates['q_sym'].copy()
    x = nmr.nics(mf, range(3), heights=[0., .5])
    pts = np.vstack((mf.mol.atom_coords(), x['coords']))
    ref = np.vstack((nmr.shielding(mf)['total'], -x['tensor']))
    assert_allclose(ncs(mf, points=pts).total, ref, atol=1.e-7, rtol=0.)
    parts = nmr.orbital_shielding(mf, points=pts)['total'].sum(axis=(0, -3))
    assert_allclose(parts, ref, atol=1.e-7, rtol=0.)
    a = nmr.spin_spin(mf, [(0, 1), (1, 0)], max_rhs=2)
    for t in a['K'].values():
        assert_allclose(t[0], t[1].T, atol=2.e-7, rtol=0.)
    np.testing.assert_array_equal(pcm._intermediates['q_sym'], q)


@pytest.mark.parametrize('method,other', [('IEF-PCM', 'SS(V)PE'), ('SS(V)PE', 'IEFPCM')])
def test_stale(method, other):
    mf = _wet(method)
    pcm = mf.with_solvent
    pcm.method = other
    with pytest.raises(ValueError, match='method'):
        mag.magnetizability(mf)
    pcm.method = method
    pcm.lebedev_order = 13
    with pytest.raises(ValueError, match='surface'):
        nmr.shielding(mf)
    pcm.lebedev_order = 11
    pcm.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        nmr.spin_spin(mf, [(0, 1)])
    pcm.frozen = False
    # VCD also needs the displacement derivatives of the cavity.
    with pytest.raises(NotImplementedError, match='C-PCM'):
        _vcd.response(mf, False, 1.e-10, 80)


def test_scope(monkeypatch):
    mf = _wet('IEF-PCM')
    with monkeypatch.context() as patch:
        patch.setattr(mf.mol, 'has_ecp', lambda: True)
        with pytest.raises(NotImplementedError, match='all-electron'):
            mag.magnetizability(mf, ecp_path='center')
    monkeypatch.setattr(mf.with_solvent, 'lowmem_intermediate_storage', True, raising=False)
    with pytest.raises(NotImplementedError, match='K factorization'):
        nmr.shielding(mf)
