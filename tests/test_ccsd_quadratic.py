"""Quadratic response against CI, independent CC multipliers and finite fields."""
import itertools

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks._ccsd_quadratic_determinants import Determinants, hydrogen
from benchmarks.ccsd_quadratic import differences, exact, model, reference, two_electrons
from electrolites.ccsd_quadratic import hyperpolarizability as beta


def test_fci_dispersive_and_shg_pole():
    mc, fci = two_electrons()
    widths = np.array([.02, .01, .005])
    at_pole = (fci.root+1j*widths)/2
    pairs = [(0., 0.), (.16, .16), (.1, .18), (.2, -.2), (.15j, .11j),
             (.18+.02j, 0.), (.18+.02j, .11+.03j), *[(z, z) for z in at_pole]]
    value = beta(mc, pairs, tol=1.e-10)
    assert value['backend'] == 'cpu'
    assert max(value['first_residual'], value['second_residual']) < 1.e-10
    assert value['lambda_error'] < 1.e-8
    assert np.array_equal(value['frequency'], pairs)
    assert np.allclose(value['output_frequency'], np.sum(pairs, axis=1))
    a = value['beta']
    target = np.stack([exact(fci, u, v) for u, v in pairs])
    assert a.shape == (len(pairs), 3, 3, 3)
    assert abs(a[:-3]-target[:-3]).max() < 2.e-8
    assert abs(a[-3:]-target[-3:]).max() < 1.e-6
    assert abs(a[-1]).max() > 200
    assert abs(a[1]-a[1].swapaxes(1, 2)).max() < 1.e-11
    assert np.isrealobj(beta(mc, (.15j, .11j))['beta'])


def test_anisotropic_fci():
    # With s functions only, HeH+ cannot respond transverse to its axis.
    mc, fci = two_electrons('6-31g**')
    pairs = [(.15, .15), (.1+.02j, .18+.03j)]
    a = beta(mc, pairs, tol=1.e-10)['beta']
    target = np.stack([exact(fci, *p) for p in pairs])
    assert abs(a-target).max() < 1.e-7
    assert abs(a[1]-a[1].swapaxes(1, 2)).max() > 1.e-4
    assert abs(a[0]-a[0].swapaxes(0, 1)).max() > 1.e-4
    assert abs(a[0]-a[0].swapaxes(1, 2)).max() < 1.e-10


@pytest.mark.parametrize('spin', [0, 1])
def test_determinant_multipliers(spin):
    mf, _ = hydrogen(spin)
    d = Determinants(mf)
    mc = model(mf, frozen=0, tight=True)
    assert abs(mc.e_tot-d.energy) < 1.e-10
    # Triple excitations exist. The all-electron calculation is not FCI.
    assert len(d.a)+1 < len(d.h)
    assert abs(d.h-d.h.T).max() < 1.e-13
    assert abs(np.linalg.eigvalsh(d.h)[0]+mf.mol.energy_nuc()-d.energy) > 1.e-6
    points = [(0., 0.), (.03, .08), (.08+.021j, .057+.027j), (.03+.01j, 0.)]
    t = beta(mc, points, tol=1.e-10)
    for a, pair in zip(t['beta'], points):
        assert abs(a-d.beta(*pair)).max() < 2.e-7
    assert abs(t['beta'][2].imag).max() > .01
    assert t['amplitude_residual'] < 1.e-9


def test_pair_permutations_and_origin():
    mf, rot = hydrogen()
    mc = model(mf, frozen=0)
    # Exactly representable frequencies test the permutation cache.
    u, v = .125+.03125j, .0625+.015625j
    triple = np.array([-u-v, u, v])
    orders = list(itertools.permutations(range(3)))
    points = [triple[list(p)][1:] for p in orders]
    answer = beta(mc, [*points, -points[0], points[0].conj(), -points[0].conj()])
    assert answer['unique_triples'] == 1
    a = answer['beta']
    for k, p in enumerate(orders):
        assert np.array_equal(a[k], a[0].transpose(p))
    assert np.array_equal(a[-3], a[0])
    assert np.array_equal(a[-2], a[0].conj())
    assert np.array_equal(a[-1], a[0].conj())
    # A separate solve cannot reuse a permuted cached tensor.
    assert abs(beta(mc, (v, u))['beta']-a[0].swapaxes(1, 2)).max() < 3.e-7
    shifted, _ = hydrogen(displaced=True)
    b = beta(model(shifted, frozen=0), (u, v))['beta']
    assert abs(b-np.einsum('ia,jb,kc,abc->ijk', rot, rot, rot, a[0])).max() < 3.e-6


@pytest.mark.parametrize('kind,fit', [('rhf', False), ('uhf', False), ('rhf', True)])
def test_energy_and_polarizability_fields(kind, fit):
    q = differences(kind, fit=fit, full=False)
    err = np.asarray(q['field_error'])
    assert np.all(err[1] < .32*err[0])
    assert err[-1].max() < 5.e-6
    assert q['energy_error'][-1] < 2.e-5


def test_inversion_dark_sources_and_singular_input_or_sum():
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 1.3', basis='sto-3g', verbose=0)).run()
    mc = model(mf, frozen=0)
    pole = mc.eomee_ccsd_singlet(nroots=1)[0]
    # The molecule has zero beta by inversion. Its individual linear
    # responses still have to exist before the quadratic contraction.
    for pair in ((pole, 0.), (pole/2, pole/2)):
        with pytest.raises(RuntimeError, match='singular|pole|stagnated'):
            beta(mc, pair)
    assert abs(beta(mc, [(0., 0.), (pole+.002j, .01)])['beta']).max() < 1.e-8
    atom = scf.RHF(gto.M(atom='He 0 0 0', basis='6-31g', verbose=0)).run()
    assert not beta(model(atom, frozen=0), (.1j, .2j))['beta'].any()


def test_restart_and_guards():
    mc = model(reference('rhf'))
    pairs = [(0., 0.), (.07+.02j, 0.)]
    a = beta(mc, pairs)
    b = beta(mc, pairs, max_space=24, max_cycle=120)
    assert abs(a['beta']-b['beta']).max() < 2.e-6
    assert b['max_space'] == 24
    assert a['beta'].shape == (2, 3, 3, 3)
    scalar = beta(mc)
    assert np.isrealobj(scalar['beta']) and scalar['beta'].shape == (3, 3, 3)
    assert abs(a['beta'][0]-scalar['beta']).max() < 3.e-7
    for pair in ([], True, 'ab', .2, [.1], [[.1]], [.2, np.inf], [np.nan, 0.],
                 [.1j, .2, .1], [1.e308, 1.e308]):
        with pytest.raises(ValueError, match='frequencies'):
            beta(mc, pair)
    for opts in (dict(max_memory=.001), dict(max_memory=np.inf), dict(max_space=10),
                 dict(max_cycle=True), dict(tol=1.)):
        with pytest.raises(ValueError):
            beta(mc, **opts)
    with pytest.raises(RuntimeError, match='not converged'):
        beta(mc, max_cycle=1)
    wrong = mc.copy()
    wrong.t2 = mc.t2*1.01
    with pytest.raises(ValueError, match='amplitudes'):
        beta(wrong)
    wrong = mc.copy()
    wrong.l2 = mc.l2*1.1
    with pytest.raises(ValueError, match='Lambda'):
        beta(wrong)
    wrong = mc.copy()
    wrong.mo_coeff = mc.mo_coeff.astype(complex)
    with pytest.raises(ValueError, match='real orbitals'):
        beta(wrong)


def test_complex_mixed_source_recombination():
    from pyscf.lib import logger
    from electrolites import cc_polarizability as lr, ccsd_quadratic as qr

    mc = model(reference('rhf'))
    c, _, _ = lr._setup(mc, None)
    rng = np.random.default_rng(67)

    def sample(t):
        return rng.normal(size=t.shape)+1j*rng.normal(size=t.shape)

    b = (sample(c.t1), c.symmetrize(sample(c.t2)))
    z = .13+.021j
    (x,), err, defect = qr._solve(c, [b], z, (1.e-9, 90, 40, logger.new_logger(mc)))
    vec = lr._Vector(c)
    rr = vec.pack(lr._jacobian(c, tuple(a.real for a in x)))
    ri = vec.pack(lr._jacobian(c, tuple(a.imag for a in x)))
    r = rr+1j*ri-z*vec.pack(x)+vec.pack(b)
    relative = np.linalg.norm(r)/np.linalg.norm(vec.pack(b))
    assert relative <= err+1.e-13
    assert err < 1.e-9 and defect < 1.e-7
