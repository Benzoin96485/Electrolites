"""Meta-GGA g, SOC and hyperfine gauge response in complex finite fields."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist

from benchmarks.epr_ri import AUX, AXIS, epr, mag
from electrolites import somf
from tests.test_nmr_response import NH2, Perturbed, _run
from tests.test_ump2_ri_shielding import FittedEnergy, TPSS, solve


CASES = [(None, 'tpss'), (None, 'tpssh'), (False, 'r2scan'),
         (True, TPSS), (False, TPSS), (True, 'tpss')]
ORIGIN = np.array([.1, -.3, .2])
GRID = (20, 50)


def reference(only, xc, atom=NH2):
    if only is None:
        return _run(atom, xc, spin=1, basis='sto-3g')
    return solve(only, xc, atom=atom)


def finite(mf, *, step=.0005, atom=0, solver=None):
    """Reoptimize complex orbitals including the full spin current on a grid."""
    m = mf.mol
    if solver is None:
        solver = FittedEnergy(mf) if getattr(mf, 'with_df', None) is not None else Perturbed(mf)
    dm, dms = epr._densities(mf)
    soc = 1j*epr._spin_orbit(mf, dm, dms, 'exact')
    exchange = somf._somf_jk(m, np.ascontiguousarray(dms), device='cpu', with_j=False)[1]
    gauge = -.75j*somf.BP_PREFACTOR*exchange
    with m.with_common_orig(ORIGIN):
        zeeman = -.5j*m.intor('int1e_cg_irxp', comp=3, hermi=2)
    with m.with_rinv_origin(m.atom_coord(atom)):
        moment = -1j*m.intor_asymmetric('int1e_prinvxp', 3)

    def gradient(probe):
        def sample(t):
            args = dict(field=t*AXIS) if probe is None else dict(operator=t*probe)
            return solver.density(**args).imag/t
        # The imaginary part is odd in all four perturbations.
        return 1j*(4*sample(step/2)-sample(step))/3

    def project(a):
        return np.einsum('x,xij->ij', AXIS, a)

    def response(probe):
        d = gradient(probe)
        return 1.e6*nist.G_ELECTRON*np.einsum('sij,sxji->x', d, soc).real/m.spin

    def local(probe):
        d = gradient(1.e4*probe)
        return 1.e-4*np.einsum('sij,xji->x', d, moment).real

    return (response(None), response(project(zeeman)),
            local(.5*np.stack([project(s) for s in soc])), local(project(gauge)))


def check_response(mf, solver=None):
    london, common, orbital, gauge = finite(mf, solver=solver)
    opts = dict(conv_tol=1.e-11, max_cycle=80)
    a = epr.hyperfine_soc(mf, [0], **opts)
    b = epr.hyperfine_gauge(mf, [0], gauge_2e=True, grid=GRID, **opts)
    x = epr.g_tensor(mf, 'giao', **opts)
    y = epr.g_tensor(mf, ORIGIN, **opts)

    def soc(g):
        return AXIS @ (g.contributions['soc_1e']+g.contributions['soc_2e'])

    # Isolate the induced exchange of SOMF by subtracting the explicit
    # two-electron gauge integral at the unperturbed real density.
    direct = epr._hyperfine_gauge_2e(mf.mol, 0, *epr._densities(mf), False, GRID)
    explicit = .5*somf.BP_PREFACTOR*(np.trace(direct)*np.eye(3)-direct.T)
    unit = nist.G_ELECTRON*.5*nist.ALPHA**2*nist.E_MASS/nist.PROTON_MASS
    unit *= nist.HARTREE2J/nist.PLANCK*1.e-6*a.g_N[0]/mf.mol.spin
    induced = AXIS @ (b.contributions['gauge_2e'][0]-unit*explicit)
    return dict(london=abs(london-soc(x)).max(), common=abs(common-soc(y)).max(),
                orbital=abs(unit*orbital-AXIS @ a.A[0]).max(),
                gauge=abs(unit*gauge-induced).max(), induced=abs(induced).max())


@pytest.mark.parametrize('only,xc', CASES)
def test_complex_fields(only, xc):
    r = check_response(reference(only, xc))
    assert r['london'] < 2.e-4
    assert r['common'] < 2.e-4
    assert r['orbital'] < 1.e-5
    assert r['gauge'] < 1.e-5
    assert r['induced'] > 1.e-5


@pytest.mark.parametrize('only,xc', CASES)
def test_translation_and_scf_limit(only, xc):
    mf = reference(only, xc)
    m = mf.mol
    atom = [(m.atom_symbol(i), r+[3., -4., 5.]) for i, r in enumerate(m.atom_coords())]
    moved = reference(only, xc, atom)
    kw = dict(frozen=1, auxbasis=AUX, c_os=0., c_ss=0., tol=1.e-11)
    for origin in (ORIGIN, 'giao'):
        g = epr.g_tensor(mf, origin, conv_tol=1.e-11)
        zero = mag.g_tensor(mf, origin, **kw)
        for k in g.contributions:
            assert_allclose(g.contributions[k], zero.contributions[k], atol=2.e-6, rtol=1.e-8)
    for preset in ('exact', 'spin-resolved'):
        a, b = (epr.g_tensor(z, 'giao', soc=preset) for z in (mf, moved))
        assert_allclose(a.shift_ppm, b.shift_ppm, atol=3.e-3, rtol=0.)
    a = epr.hyperfine_soc(mf, [0], conv_tol=1.e-11)
    b = mag.hyperfine(mf, [0], **kw)[0]
    assert_allclose(a.A[0], b['A_orb'], atol=1.e-7, rtol=0.)


def test_scope(monkeypatch):
    from pyscf.dft import libxc

    mf = reference(None, 'tpss')
    for attr, value, message in [('do_nlc', lambda: True, 'meta-GGA'),
                                 ('with_solvent', object(), 'PCM')]:
        with monkeypatch.context() as p:
            p.setattr(mf, attr, value, raising=False)
            with pytest.raises(NotImplementedError, match=message):
                epr.g_tensor(mf)
    monkeypatch.setattr(libxc, 'needs_laplacian', lambda xc: True)
    with pytest.raises(NotImplementedError, match='meta-GGA'):
        epr.hyperfine_soc(mf)


@pytest.mark.parametrize('only,xc', CASES)
def test_grid_energy(only, xc):
    from benchmarks.epr_current import check as grid_check

    r = grid_check(xc, method={None: 'exact', True: 'ri-j', False: 'ri-jk'}[only])
    assert abs(r['kernel']) > 1.e-3
    assert r['source_error'] < 1.e-7
    assert r['kernel_error'] < 1.e-7
