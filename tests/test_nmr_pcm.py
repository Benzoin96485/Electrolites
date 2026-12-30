"""Equilibrium magnetic response and shielding analysis of solvated references."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks import nmr_pcm
from electrolites import nmr, td_point_potential
from electrolites.ncs import ncs

ATOM = 'O .17 .15 -.2; H 0 .73 .5; H .11 -.78 .45'


def wet(spin, xc, point, eps=5., shift=None):
    mol = gto.M(atom=ATOM, basis='6-31g', charge=spin, spin=spin, verbose=0)
    if shift is not None:
        mol.set_geom_(mol.atom_coords()+shift, unit='Bohr')
    if xc:
        base = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        base.grids.level = 1
    else:
        base = (scf.UHF if spin else scf.RHF)(mol)
    options = dict(eps=eps, lebedev_order=11)
    if point:
        mf = td_point_potential.attach(base, **options)
    else:
        mf = base.PCM()
        mf.with_solvent.set(**options)
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


@pytest.mark.parametrize('spin, xc, point', [
    (0, None, False), (1, None, True), (0, 'camb3lyp', True), (1, 'tpss', False)])
def test_decompositions_and_probes(spin, xc, point):
    mf = wet(spin, xc, point)
    q = mf.with_solvent._intermediates['q_sym'].copy()
    probe = nmr.nics(mf, range(3), heights=[0., .45])
    s = nmr.shielding(mf)
    coords = np.vstack((mf.mol.atom_coords(), probe['coords']))
    ref = np.vstack((s['total'], -probe['tensor']))
    assert probe['iso'][0] == pytest.approx(probe['tensor'][0].trace()/3)
    c = nmr.orbital_shielding(mf, points=coords, origin=[1., 2., 3.])
    pair = c['pairs'].sum(axis=(-4, -3))
    summed = c['total'].sum(axis=-3)
    if spin:
        summed, pair = summed.sum(axis=0), pair.sum(axis=0)
    np.testing.assert_allclose(summed, ref, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(pair, ref, atol=1.e-7, rtol=0.)
    natural = ncs(mf, points=coords)
    np.testing.assert_allclose(natural.total, ref, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(natural.lewis()+natural.non_lewis(), ref, atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(mf.with_solvent._intermediates['q_sym'], q)
    assert s['orbital_gradient'] < 1.e-6 and s['residual'] < 1.e-8


@pytest.mark.parametrize('point', [False, True])
def test_translation_and_unit_dielectric(point):
    shift = np.array([1.6, -2.7, 1.3])
    positions = np.array([[1., 2., 1.], [-1., .5, .2]])
    a = wet(0, None, point)
    b = wet(0, None, point, shift=shift)
    u = nmr.shielding(a, points=positions)
    v = nmr.shielding(b, points=positions+shift)
    np.testing.assert_allclose(u['total'], v['total'], atol=1.e-6, rtol=0.)
    limit = wet(0, None, point, eps=1.)
    dry = limit.undo_solvent()
    np.testing.assert_allclose(nmr.shielding(limit)['total'], nmr.shielding(dry)['total'],
                               atol=1.e-7, rtol=0.)
    assert np.max(abs(nmr.shielding(a)['total']-nmr.shielding(limit)['total'])) > .1


def test_reject_modified_cavity_and_unsupported_spin_coupling():
    mf = wet(0, None, False)
    with pytest.raises(NotImplementedError):
        nmr.spin_spin(mf, [(0, 1)])
    mf.with_solvent.eps += .1
    for f in (nmr.shielding, nmr.orbital_shielding, ncs):
        with pytest.raises(ValueError, match='dielectric'):
            f(mf)


def test_native_inputs_and_ghost_cavity():
    cases = json.loads(nmr_pcm.DATA.read_text())['cases']
    assert len(cases) == 28 and {n: r['input'] for n, r in cases.items()} == dict(nmr_pcm.decks())
    for name in ('benzene-pbe0', 'benzene-cam-b3lyp'):
        assert cases[name]['points'] == 711
        a, b = cases[name+'-0.01'], cases[name+'-0.0001']
        assert cases[name+'-bare']['points'] == a['points'] == b['points'] == 698
        assert abs(a['dielectric']-b['dielectric']) < 1.e-11
        assert abs(a['dielectric']-cases[name]['dielectric']) > 5.e-5
        for part in ('dia', 'para'):
            np.testing.assert_allclose(a[part], b[part], atol=2.e-6, rtol=0.)
    for name in ('water-hf', 'nh2-hf'):
        err = nmr_pcm.compare(name, cases)
        assert err['points'] == err['orca_points']
        assert err['shielding'] < 3.e-4 and abs(err['energy']) < 1.e-9
