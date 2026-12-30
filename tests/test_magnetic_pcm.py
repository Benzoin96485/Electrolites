"""Independent controls for magnetic response with a static C-PCM cavity."""

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import _magnetic_pcm, td_point_potential
from electrolites.magnetizability import magnetizability, rotational_g, spin_rotation

ATOM = 'O .21 -.15 .12; H .6 .53 .8; H -.5 .4 -.3'


@pytest.mark.parametrize('cart', [False, True])
def test_blocked_integrals_and_nuclear_limit(cart):
    mol = gto.M(atom=ATOM, basis='6-31g*', cart=cart, verbose=0)
    x = mol.atom_coords()
    q = mol.atom_charges().astype(float)
    dm = np.random.default_rng(63).normal(size=(mol.nao, mol.nao))
    dm = dm+dm.T
    _, potential, f1, e2 = _magnetic_pcm._integrals(mol, dm, x, None, q, block=1)
    np.testing.assert_allclose(potential, mol.intor('int1e_nuc'), atol=5e-12, rtol=0.)
    np.testing.assert_allclose(f1, -mol.intor('int1e_ignuc', 3), atol=5e-12, rtol=0.)
    native = np.einsum('xij,ji->x', mol.intor('int1e_ggnuc', 9), dm)
    np.testing.assert_allclose(e2.ravel(), native, atol=5e-12, rtol=0.)
    args = mol, dm, x+.25, np.array([.3, .4, 2.]), np.array([.2, -.3, -.4])
    whole = _magnetic_pcm._integrals(*args)
    for a, b in zip(whole, _magnetic_pcm._integrals(*args, block=2)):
        np.testing.assert_allclose(a, b, atol=3e-13, rtol=0.)
    np.testing.assert_allclose(whole[2]+whole[2].transpose(0, 2, 1), 0., atol=2.e-14)


def _wet(mol, eps=4., point=False):
    mf = scf.RHF(mol)
    kw = dict(eps=eps, lebedev_order=11)
    if point:
        mf = td_point_potential.attach(mf, **kw)
    else:
        mf = mf.PCM()
        mf.with_solvent.set(**kw)
    return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)


@pytest.mark.parametrize('point', [False, True])
def test_pcm_translation_origin_and_dielectric_limit(point):
    mol = gto.M(atom=ATOM, basis='6-31g', verbose=0)
    mf = _wet(mol, point=point)
    m = magnetizability(mf)
    moved = mol.set_geom_(mol.atom_coords()+[2.1, -3.3, -.56], unit='Bohr', inplace=False)
    other = magnetizability(_wet(moved, point=point))
    for key in ('diamagnetic', 'paramagnetic', 'total'):
        np.testing.assert_allclose(m[key], other[key], rtol=0., atol=3.e-7)
    shifted = magnetizability(mf, origin=[5., 1., 3.])
    np.testing.assert_allclose(shifted['total'], m['total'], rtol=0., atol=3.e-10)
    assert np.max(abs(shifted['diamagnetic']-m['diamagnetic'])) > 1.
    vac = magnetizability(scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8))
    limit = magnetizability(_wet(mol, eps=1., point=point))
    np.testing.assert_allclose(vac['total'], limit['total'], rtol=0., atol=5.e-8)
    assert np.max(abs(m['total']-vac['total'])) > .001
    for spin_property in (spin_rotation, rotational_g):
        with pytest.raises(NotImplementedError):
            spin_property(mf)


def test_reject_frozen_unconverged_and_inconsistent_fields():
    mol = gto.M(atom=ATOM, basis='sto-3g', verbose=0)
    mf = _wet(mol)
    pcm = mf.with_solvent
    pcm.method = 'IEF-PCM'
    with pytest.raises(NotImplementedError):
        magnetizability(mf)
    pcm.method = 'C-PCM'
    pcm.frozen = True
    with pytest.raises(NotImplementedError):
        magnetizability(mf)
    pcm.frozen = False
    pcm.eps = 8.
    with pytest.raises(ValueError, match='dielectric'):
        magnetizability(mf)
    pcm.eps = 4.
    pcm.v[0, 0] += .01
    with pytest.raises(ValueError, match='charges'):
        magnetizability(mf)
    pcm.kernel(.8*mf.make_rdm1())
    with pytest.raises(ValueError, match='energy'):
        magnetizability(mf)
    with pytest.raises(ValueError, match='C-PCM'):
        magnetizability(scf.RHF(mol).run().PCM())
    point = _wet(mol, point=True)
    point.with_solvent.reset()
    with pytest.raises(ValueError, match='point'):
        magnetizability(point)


def test_orca_grids_and_replay():
    import json
    from benchmarks import magnetizability_pcm as benchmark

    cases = json.loads(benchmark.DATA.read_text())['cases']
    assert len(cases) == 24
    assert {name: row['input'] for name, row in cases.items()} == dict(benchmark.inputs())
    for name, row in cases.items():
        assert row['num_leb'] == int(name.rsplit('_', 1)[1])
        assert row['points'] > 0 and row['dielectric_energy'] < 0
        assert np.shape(row['magnetizability']) == (3, 3)
    for label, tol in [('h2o_hf', 1.e-6), ('ho2_hf', 5.e-6)]:
        r = benchmark.compare(cases[label+'_110'])
        assert abs(r['energy']) < 1.e-9
        assert r['tensor_error'] < tol
