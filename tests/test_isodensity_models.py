"""Joint nuclear and density Hessian of the unrelaxed continuum and pressure."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import isodensity_hessian as iso
from electrolites import moist, nonelectrostatic, pressure
from test_isodensity_surface import WATER, joint


EXTRA = {'LPB': dict(kappa=.2), 'NLE': dict(correlation_length=2., eps_inf=1.9),
         'SLIC': dict(slic=moist.SLIC_WATER)}
MODELS = ['C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE', 'DPCM', 'LPB', 'NLE', 'SLIC']


def build(mol, model, point=False, eps=20., order=11, scheme='DROP'):
    iso_kw = dict(lebedev_order=order, scheme=scheme)
    s = load = None
    if model not in ('pv', 'gh'):
        method = 'C-PCM' if model == 'mix' else model
        opts = dict(nonelectrostatic='water') if model == 'mix' else EXTRA.get(method, {})
        s = moist.Continuum(mol, method, eps, cavity='ISODENSITY', point_potential=point,
                            **iso_kw, **opts)
    if model in ('pv', 'gh', 'mix'):
        load = pressure.Pressure(mol, gostshyp=40.*(model != 'pv'), pv=10.*(model != 'gh'),
                                 surface_discretization_method='ISODENSITY', **iso_kw)
    return s, load


def check(mol, dm, model, point):
    """Perturb all centers and a non-idempotent, nonsymmetric density together."""
    rng = np.random.default_rng(210)
    dp = rng.normal(size=dm.shape)*.04
    dx = rng.normal(size=(mol.natm, 3))*.2

    def sample(t):
        other = mol.set_geom_(mol.atom_coords()+t*dx, unit='Bohr', inplace=False)
        d = dm+t*dp
        g, e, v = 0., 0., 0.
        for part in build(other, model, point):
            if part is not None:
                value, fock = part.kernel(d)
                e += value
                g += part.grad(d)
                v += fock
        return np.r_[e, g.ravel(), v.ravel()]

    s, load = build(mol, model, point)
    out = iso.fixed_derivatives(np.stack([.6*dm, .4*dm]), solvent=s, load=load)
    if s is not None:
        assert s.model is None
    if load is not None:
        if s is None:
            h, fock1 = load.fixed_derivatives(dm)
            np.testing.assert_allclose(h, out['hessian'], atol=1.e-12)
            np.testing.assert_allclose(fock1, out['fock1'], atol=1.e-12)
        assert load.surface is None
    center = sample(0.)
    np.testing.assert_allclose(np.r_[out['energy'], out['gradient'].ravel(), out['fock'].ravel()],
                               center, rtol=1.e-10, atol=2.e-11)
    target = joint(out, dx, dp)
    curvature = np.r_[dx.ravel(), dp.ravel()] @ target
    err = []
    for step in (.002, .001):
        p, m = sample(step), sample(-step)
        err.append(np.r_[(p[1:]-m[1:])/(2.*step)-target,
                         ((p[0]-center[0])+(m[0]-center[0]))/step**2-curvature])
    assert abs(err[1]).max() < .28*abs(err[0]).max()+3.e-10
    assert abs((4.*err[1]-err[0])/3.).max() < 1.e-8
    assert abs(out['hessian'].sum(axis=0)).max() < 1.e-9
    assert abs(out['fock1'].sum(axis=0)).max() < 1.e-9
    assert abs(out['surface_curvature']).max() > 1.e-6


@pytest.mark.parametrize('model', MODELS+['mix'])
@pytest.mark.parametrize('point', [False, True])
def test_potential_hessian(model, point):
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    check(mol, scf.RHF(mol).run().make_rdm1(), model, point)


@pytest.mark.parametrize('model,basis,cart', [('pv', 'sto3g', False), ('gh', '6-31g*', False),
                                              ('gh', '6-31g*', True)])
def test_pressure_hessian(model, basis, cart):
    mol = gto.M(atom=WATER, basis=basis, cart=cart, verbose=0)
    check(mol, scf.RHF(mol).run().make_rdm1(), model, False)


def test_neutral_dielectric_and_model_limits():
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    for model in ('C-PCM', 'IEF-PCM', 'DPCM', 'SLIC'):
        s, _ = build(mol, model, eps=1.)
        empty = iso.fixed_derivatives(dm, solvent=s)
        for k in ('energy', 'gradient', 'fock', 'hessian', 'fock1', 'density_kernel'):
            assert np.max(abs(empty[k])) < 1.e-12
    s, p = build(mol, 'mix')
    p.lebedev_order = 17
    with pytest.raises(ValueError, match='single isodensity'):
        iso.fixed_derivatives(dm, solvent=s, load=p)
    with pytest.raises(NotImplementedError, match='isodensity'):
        iso.fixed_derivatives(dm, load=pressure.Pressure(mol, pv=40.))
    with pytest.raises(NotImplementedError, match='isodensity'):
        iso.fixed_derivatives(dm, solvent=moist.Continuum(mol))
    with pytest.raises(ValueError, match='isodensity'):
        iso.fixed_derivatives(dm)
    with pytest.raises(MemoryError, match='max_memory'):
        iso.fixed_derivatives(dm, solvent=s, max_memory=.00001)
    with pytest.raises(ValueError, match='max_memory'):
        iso.fixed_derivatives(dm, solvent=s, max_memory=np.nan)
    with pytest.raises(ValueError, match='density'):
        iso.fixed_derivatives(np.ones((3, mol.nao, mol.nao)), solvent=s)
    with pytest.raises(NotImplementedError, match='real'):
        iso.fixed_derivatives(dm*1.j, solvent=s)


def test_nonelectrostatic():
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    options = dict(solvent='toluene', density=.0059)
    h = nonelectrostatic.solvation(mol, **options, hessian=True)['hessian']
    direction = np.random.default_rng(793).normal(size=(3, 3))
    def grad(t):
        other = mol.set_geom_(mol.atom_coords()+t*direction, unit='Bohr', inplace=False)
        return nonelectrostatic.solvation(other, **options, gradient=True)['gradient']
    exact = np.einsum('abxy,by->ax', h, direction)
    assert abs((grad(.0001)-grad(-.0001))/.0002-exact).max() < 1.e-9


def test_screened_local_limit():
    """Zero-screening LPB and NLE at equal permittivities have the same reduced system."""
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()

    def data(name, eps, **kwargs):
        model = moist.Continuum(mol, name, eps, cavity='ISODENSITY', lebedev_order=11, **kwargs)
        return iso.fixed_derivatives(dm, solvent=model)

    left = data('LPB', 20., kappa=0.)
    keys = ('energy', 'gradient', 'fock', 'hessian', 'fock1', 'density_kernel')
    for length in (3., 30.):
        right = data('NLE', 20., eps_inf=20., correlation_length=length)
        for key in keys:
            np.testing.assert_allclose(left[key], right[key], atol=3.e-11, rtol=3.e-11)
    transparent = data('NLE', 1., eps_inf=1., correlation_length=3.)
    for key in keys:
        assert np.max(abs(transparent[key])) < 1.e-10
