"""Fitted g tensors against explicit Fock, density and spin-orbit perturbations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist

from benchmarks import epr_ri
from benchmarks.epr_ri import AUX, AXIS, SPIN, epr, mag
from tests.test_ump2_ri_shielding import B2PLYP, FittedEnergy, LDA, solve


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('basis', ['sto-3g', '6-31g'])
@pytest.mark.parametrize('fit', ['weigend', 'def2-universal-jkfit'])
def test_fock_and_energies(only, basis, fit):
    r = epr_ri.check(only, basis=basis, fit=fit)
    assert r['fitted_fock'] < 1.e-10
    assert r['fitted_density'] < 3.e-7
    assert r['fitted_soc'] < 3.e-4
    assert r['density_energy'] < 2.e-3
    assert r['soc'] < 3.e-4
    assert r['corr'] < 2.e-4
    assert r['conventional_fock'] > 1000*r['fitted_fock']
    assert r['conventional_soc'] > 5*r['fitted_soc']


def total_soc(x):
    return x.contributions['soc_1e']+x.contributions['soc_2e']


@pytest.mark.parametrize('xc', [B2PLYP, LDA, 'camb3lyp', 'pbe'])
@pytest.mark.parametrize('only', [False, True])
def test_ks_finite_fields(only, xc):
    mf = solve(only, xc)
    opts = dict(frozen=1, c_os=1.2, c_ss=.4)
    ref = FittedEnergy(mf, **opts)
    a = epr.g_tensor(mf, 'giao', conv_tol=1.e-11)
    b = mag.g_tensor(mf, auxbasis=AUX, tol=1.e-11, **opts)
    z = epr._spin_orbit(mf, *epr._densities(mf), 'exact')
    op = 1.e4j*np.einsum('x,sxij->sij', SPIN, z)

    def slopes(size):
        field = AXIS*size
        d = ref.density(field)
        hf = np.einsum('sij,sji->', d, op).real/size
        corr = (ref.e_corr(field, size*op)-ref.e_corr(field, -size*op))/(2*size**2)
        return np.array([hf, corr])*nist.G_ELECTRON*1.e2
    target = (4*slopes(.001)-slopes(.002))/3
    assert_allclose([AXIS @ total_soc(a) @ SPIN,
                     AXIS @ (total_soc(b)-total_soc(a)) @ SPIN], target,
                    atol=5.e-3, rtol=1.e-7)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc', [None, 'camb3lyp'])
def test_scf_limit_and_translation(only, xc):
    mf = solve(only, xc)
    m = mf.mol
    atom = [(m.atom_symbol(i), r+np.array([3., -4., 5.])) for i, r in enumerate(m.atom_coords())]
    moved = solve(only, xc, atom=atom)
    kw = dict(frozen=1, auxbasis=AUX, tol=1.e-11)
    for origin in ('charge', 'giao'):
        zero = mag.g_tensor(mf, origin, c_os=0., c_ss=0., **kw)
        scf = epr.g_tensor(mf, origin, conv_tol=1.e-11)
        for k in scf.contributions:
            assert_allclose(scf.contributions[k], zero.contributions[k], atol=1.e-6, rtol=1.e-8)
    for soc in ('exact', 'spin-resolved'):
        a, b = (epr.g_tensor(ref, 'giao', soc=soc) for ref in (mf, moved))
        assert_allclose(a.shift_ppm, b.shift_ppm, atol=2.e-3, rtol=0.)
    for mean in ('scf', 'relaxed'):
        a, b = (mag.g_tensor(ref, mean_field=mean, **kw) for ref in (mf, moved))
        assert_allclose(a.shift_ppm, b.shift_ppm, atol=2.e-3, rtol=0.)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc', [None, 'camb3lyp', B2PLYP])
def test_soc_hyperfine(only, xc):
    """The SOC and nuclear-moment perturbations do not move the AO basis."""
    mf = solve(only, xc)
    opts = dict(frozen=1, c_os=1.2, c_ss=.4)
    ref = FittedEnergy(mf, **opts)
    a = epr.hyperfine_soc(mf, [0], conv_tol=1.e-11)
    b = mag.hyperfine(mf, [0], auxbasis=AUX, tol=1.e-11, **opts)[0]
    z = epr._spin_orbit(mf, *epr._densities(mf), 'exact')
    soc = 5.e3j*np.einsum('x,sxij->sij', AXIS, z)
    with mf.mol.with_rinv_origin(mf.mol.atom_coord(0)):
        moment = -1j*np.einsum('x,xij->ij', SPIN, mf.mol.intor_asymmetric('int1e_prinvxp', 3))
    unit = nist.G_ELECTRON*.5*nist.ALPHA**2*nist.E_MASS/nist.PROTON_MASS
    unit *= nist.HARTREE2J/nist.PLANCK*1.e-6*a.g_N[0]/mf.mol.spin

    def field(step):
        dm = ref.density(operator=step*soc)
        hf = np.trace(dm.sum(0) @ moment).real/step
        plus = ref.e_corr(operator=step*(soc+moment))
        minus = ref.e_corr(operator=step*(soc-moment))
        return unit*1.e-4*np.array([hf, (plus-minus)/(2*step**2)])
    target = (4*field(.0005)-field(.001))/3
    assert_allclose([AXIS @ a.A[0] @ SPIN, AXIS @ (b['A_orb']-a.A[0]) @ SPIN], target,
                    atol=1.e-5, rtol=1.e-6)
