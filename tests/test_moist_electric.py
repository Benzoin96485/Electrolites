"""Independent field and geometry controls for fixed-radius MOIST."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.moist_hessian import RADICAL, WATER, build
from electrolites import moist, moist_electric as electric, multipole
from electrolites import _equilibrium_hessian as equilibrium


def molecule(spin=0):
    return gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)


def displaced(mf, field):
    bare = equilibrium.bare(mf)
    obj = multipole.with_field(bare, efield=field)
    obj = moist.attach(obj, **mf.with_solvent.settings())
    if hasattr(mf, 'with_pressure'):
        obj = mf._moved(obj)
    obj.run(conv_tol=1.e-13, conv_tol_grad=2.e-11, max_cycle=350)
    assert obj.converged
    return obj


def centered(function, step):
    values = []
    center = function(0.)
    for h in (step, step/2):
        p, m = function(h), function(-h)
        values.append(np.stack(((p-m)/(2*h), (p+m-2*center)/h**2)))
    return (4*values[1]-values[0])/3


@pytest.mark.parametrize('spin,options', [
    (0, dict(model='iefpcm', point=True)), (0, dict(model='ssvpe', cavity='ISWIG')),
    (1, dict(model='dpcm', cavity='SWIG')), (0, dict(model='slic', cavity='DROP')),
    (1, dict(model='slic', point=True, xc='pbe', fit=True)),
    (0, dict(model='nle', xc='pbe0', cavity='ISWIG', fit=True)),
    (0, dict(model='lpb', point=True)), (0, dict(model='mix', cavity='DROP')),
])
def test_field_response(spin, options):
    mf = build(molecule(spin), **options)
    solvent = mf.with_solvent
    before = solvent._fields, solvent.model, solvent.surface, mf.mo_coeff
    out = electric.analyze(mf)
    assert out['field_residual'] < 1.e-8
    assert out['reciprocity_error'] < 1.e-8
    assert all(a is b for a, b in zip(before, (solvent._fields, solvent.model,
                                              solvent.surface, mf.mo_coeff)))
    a, b = out['polarizability'], out['hyperpolarizability']
    np.testing.assert_allclose(sum(out['beta_terms'].values()), b, atol=1.e-13)
    np.testing.assert_allclose(b, b.transpose(1, 2, 0), atol=1.e-9)
    if options['model'] in ('slic', 'mix'):
        label = 'slic' if options['model'] == 'slic' else 'gostshyp'
        assert np.max(abs(out['beta_terms'][label])) > 1.e-5
    u = np.array([.3, -.4, .5])

    def value(t):
        obj = displaced(mf, t*u)
        return np.r_[obj.e_tot, obj.dip_moment(unit='AU', verbose=0)]

    first, second = centered(value, .004)
    assert abs(first[0]+out['dipole']@u) < 1.e-8
    assert abs(second[0]+u@a@u) < 3.e-6
    np.testing.assert_allclose(first[1:], a@u, rtol=0., atol=2.e-7)
    np.testing.assert_allclose(second[1:], np.einsum('ijk,j,k->i', b, u, u), rtol=0., atol=1.e-4)


def test_linear_medium_and_vacuum():
    mol = molecule()
    mf = build(mol, model='iefpcm', eps=1.)
    bare = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    ref = multipole.polarizability(bare, velocity=False)['dipole_dipole']
    np.testing.assert_allclose(electric.polarizability(mf), ref, atol=1.e-8)
    np.testing.assert_allclose(electric.hyperpolarizability(mf),
                               multipole.hyperpolarizability(bare), atol=1.e-8)
    with pytest.raises(NotImplementedError):
        electric.analyze(bare)
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError):
        electric.analyze(mf)


def test_slic_invariance():
    mol = gto.M(atom='O .1 .21 .03; H 0 .7 -.5; H .1 -.9 -.7; H 0 0 1',
                basis='sto-3g', charge=1, verbose=0)
    mf = build(mol, model='slic', point=True)
    o = np.array([-.3, .25, .8])
    a, b = electric.analyze(mf), electric.analyze(mf, origin=o)
    np.testing.assert_allclose(a['dipole']-b['dipole'], mol.charge*o, atol=1.e-11)
    for key in ('polarizability', 'hyperpolarizability'):
        np.testing.assert_allclose(a[key], b[key], atol=1.e-8)
    with pytest.raises(ValueError):
        electric.analyze(mf, block_size=0)
    with pytest.raises(ValueError):
        electric.analyze(mf, origin=[1, 2])
    with pytest.raises(ValueError):
        electric.analyze(mf, tol=np.nan)


@pytest.mark.parametrize('model,point', [('slic', False), ('slic', True), ('mix', False),
                                         ('dpcm', True)])
def test_medium_cubic(model, point):
    from electrolites import _moist_field as medium
    mf = build(molecule(), model=model, point=point)
    solvent, load = mf.with_solvent, getattr(mf, 'with_pressure', None)
    dm = mf.make_rdm1()
    rng = np.random.default_rng(2027)
    ds = rng.normal(0., .05, (6, *dm.shape))
    first, second = np.split(ds+ds.transpose(0, 2, 1), 2)
    interface = electric._interface(solvent)
    v = medium.nonlinear(mf, interface, dm, first)
    g = medium.gradient(mf, interface, dm, first, second)
    cubic = np.zeros((3, 3, 3))
    if model == 'slic':
        cubic += electric._slic_cubic(solvent, interface, first)
    if load is not None:
        cubic += electric._pressure_cubic(load, dm, first)
    for j in range(3):
        np.testing.assert_allclose(cubic[j, j], np.einsum('ij,kij->k', v[j], first),
                                   atol=1.e-11, rtol=1.e-10)
    for j in (0, 2):
        def value(t):
            p = dm+t*first[j]
            q = p+.5*t**2*second[j]
            fock = solvent.kernel(p)[1]
            grad = solvent.grad(q)
            if load is not None:
                fock = fock+load.kernel(p)[1]
                grad = grad+load.grad(q)
            return np.r_[fock.ravel(), grad.ravel()]
        _, fd = centered(value, .002)
        np.testing.assert_allclose(fd, np.r_[v[j].ravel(), g[j].ravel()], atol=1.e-7, rtol=1.e-6)
