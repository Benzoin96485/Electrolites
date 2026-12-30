"""Relaxed equilibrium isodensity Hessian, including branch and SCF checks."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.isodensity_hessian import RADICAL, WATER, _case, _values, check, stretch
from electrolites import isodensity_hessian as iso, moist, pressure


def molecule(radical=False):
    return gto.M(atom=RADICAL if radical else WATER, spin=int(radical),
                 basis='sto-3g', verbose=0)


@pytest.mark.parametrize('radical,options', [
    (False, dict(model='cpcm')),
    (False, dict(model='gost', point=True)),
    (True, dict(model='pv', isovalue=.0015)),
    (True, dict(model='iefpcm', fit=True, point=True, scheme='ORCA7')),
    (False, dict(model='mix', xc='pbe0')),
    (True, dict(model='dpcm', xc='pbe', fit=True)),
    (False, dict(model='slic', xc='tpss', scheme='MOIST2')),
])
def test_fresh_scf(radical, options):
    result = check(molecule(radical), options, angular=False)
    assert result['response_residual'] < 1.e-9
    assert result['gradient_check'] < 1.e-9
    assert result['translation'] < 1.e-7
    assert result['dipole_translation'] < 2.e-7
    assert not result['changes']
    for probe in result['direction']:
        assert probe['energy1'] < 2.e-7
        assert probe['energy2'] < 2.e-6
        assert probe['gradient1'] < 3.e-6
        assert probe['dipole1'] < 4.e-6


def test_rotation_and_stencil():
    data = check(molecule(), dict(model='cpcm', point=True), stencil=True)
    assert data['quarter_turn'] < 2.e-7
    assert data['dipole_turn'] < 2.e-7
    assert data['overlap'] > .999
    assert data['full_hessian'] < 2.e-6
    assert data['full_dipole'] < 2.e-6
    assert not data['stencil_changes']
    # Finite Lebedev weights need not give invariance to arbitrary angles.
    assert data['rotation'] > 1.e-6
    assert abs(data['angular_curvature']) > 1.e-7
    for probe in data['angular']:
        assert probe['energy2'] < 2.e-6
        assert probe['gradient1'] < 2.e-6


def test_stationary_diatomic():
    out = stretch(dict(point=True))
    assert out['max_gradient'] < 2.e-7
    assert out['ir'] > 0.
    for k in ('0.004', '0.002'):
        assert out[k]['residual'] < .02


@pytest.mark.parametrize('model', ['mix', 'slic', 'pv'])
def test_independent_drivers(model):
    mf = _case(molecule(), model=model)
    s = getattr(mf, 'with_solvent', None)
    p = getattr(mf, 'with_pressure', None)
    original = [x.surface for x in (s, p) if x is not None]
    params = dict(mf.scf_summary)
    result = iso.analyze(mf)
    assert result['stencil_evaluations'] == 0
    h, mu = result['hessian'], result['dipole_derivative']
    driver = mf.Hessian()
    driver.level_shift = .2
    subset = [2, 0]
    block = driver.kernel(atmlst=subset)
    assert isinstance(block, np.ndarray)
    assert isinstance(driver.dipole_derivative, np.ndarray)
    assert abs(block-h[np.ix_(subset, subset)]).max() < 1.e-8
    assert abs(driver.dipole_derivative-mu[subset]).max() < 1.e-8
    full = driver.hess(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    assert not np.shares_memory(block, full)
    assert abs(full-h).max() < 1.e-8
    assert driver.response_residual < 1.e-9
    assert all(old is new.surface for old, new in
               zip(original, (x for x in (s, p) if x is not None)))
    assert mf.scf_summary == params
    with pytest.raises(ValueError, match='distinct'):
        driver.kernel(atmlst=[1, 1])
    assert driver.de is driver.response_residual is driver.dipole_derivative is None
    with pytest.raises(ValueError, match='converged'):
        driver.kernel(mo_energy=mf.mo_energy+.01)
    with pytest.raises(NotImplementedError):
        mf.gen_response()


def test_zero_contrast_and_charged_translation():
    mol = gto.M(atom='O 0 0 0; H .04 -.07 .97', basis='sto-3g', charge=-1, verbose=0)
    mf = _case(mol, eps=1.)
    bare = scf.RHF(mol).run(conv_tol=1.e-13)
    out = iso.analyze(mf)
    assert abs(out['fixed']['density_kernel']).max() == 0.
    assert abs(out['hessian']-bare.Hessian().kernel()).max() < 1.e-7
    assert out['dipole_translation'] < 1.e-7
    wet = _case(mol, model='nle')
    h = iso.analyze(wet)
    assert h['dipole_translation'] < 1.e-7
    assert abs(out['hessian']-h['hessian']).max() > 1.e-5
    u = np.arange(6).reshape(2, 3)*.1
    step = .001
    direction = np.einsum('abxy,by->ax', h['hessian'], u)

    def grad(t):
        m = mol.set_geom_(mol.atom_coords()+t*u, unit='Bohr', inplace=False)
        return _values(_case(m, model='nle'))[1:7].reshape(2, 3)
    assert abs((grad(step)-grad(-step))/(2.*step)-direction).max() < 1.e-6


def test_guarded_methods():
    mol = molecule()
    mf = _case(mol)
    for bad in (dict(method='fd'), dict(step=0.), dict(order=6), dict(strict_surface=1),
                dict(response_tol=0.), dict(level_shift=-1.), dict(max_cycle=0)):
        with pytest.raises(ValueError):
            iso.kernel(mf, **bad)
    s = mf.with_solvent
    s.equilibrium_solvation = False
    with pytest.raises(NotImplementedError, match='equilibrium'):
        mf.Hessian()
    s.equilibrium_solvation = True
    s.eps = 2.
    with pytest.raises(ValueError, match='stale'):
        iso.kernel(mf)
    s.eps = 78.3553
    mf.mo_energy += .001
    with pytest.raises(ValueError, match='stale'):
        iso.kernel(mf)
    mf.mo_occ[0] = 1.
    with pytest.raises(NotImplementedError, match='integer'):
        iso.kernel(mf)
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        iso.kernel(mf)
    with pytest.raises(NotImplementedError, match='isodensity'):
        iso.kernel(scf.RHF(mol))
    with pytest.raises(NotImplementedError, match='equilibrium'):
        moist.attach(scf.RHF(mol), cavity='ISODENSITY',
                     nonelectrostatic=lambda mol: None).Hessian()
    for ref in (scf.ROHF(molecule(True)), dft.ROKS(molecule(True))):
        with pytest.raises(NotImplementedError, match='RHF'):
            moist.attach(ref, cavity='ISODENSITY').Hessian()
    ks = dft.RKS(mol)
    ks.small_rho_cutoff = .001
    with pytest.raises(NotImplementedError, match='small_rho_cutoff'):
        moist.attach(ks, cavity='ISODENSITY').Hessian()
    p = _case(mol, model='pv')
    p.with_pressure.pv += 1.
    with pytest.raises(ValueError, match='stale'):
        iso.kernel(p)
    with pytest.raises(NotImplementedError):
        iso.kernel(pressure.attach(scf.RHF(mol), pv=10.))


def test_branch_change_at_constant_active_size():
    """The center and a displacement have 220 points but 222 vs 220 roots."""
    def at(t):
        mol = gto.M(atom=f'He 0 0 0; He .1 .32 {5.1595+t}', unit='Bohr',
                    basis={'He': [[0, [.33, 1.]]]}, verbose=0)
        return _case(mol, model='pv', order=17)

    mf, other = at(0.), at(-.001)
    left, right = mf.with_pressure.surface, other.with_pressure.surface
    assert len(left['area']) == len(right['area']) == 220
    assert len(left._state['branches']['anchor']) == 222
    assert len(right._state['branches']['anchor']) == 220
    assert 'stationary' in iso._change(left, right)
    val = iso.analyze(mf)
    local = val['hessian'][1, 1, 2, 2]
    jump = (at(.001).e_tot+other.e_tot-2.*mf.e_tot)/.001**2
    assert abs(local-jump) > 5.
    step = .0001
    p, m = _values(at(step)), _values(at(-step))
    assert abs((p[6]-m[6])/(2.*step)-local) < 2.e-6
    with pytest.raises(ValueError, match='surface changed'):
        iso.analyze(mf, method='gradient')
    with pytest.warns(RuntimeWarning) as caught:
        diagnostic = iso.analyze(mf, method='gradient', strict_surface=False)
    assert any('surface changed' in str(w.message) for w in caught)
    assert diagnostic['surface_changes']
    assert abs(diagnostic['hessian'][1, 1, 2, 2]-local) > .02
