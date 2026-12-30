"""Restricted CVS-ADC(2) on the GPU against physical spin subspaces."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

cp = pytest.importorskip('cupy')
from benchmarks.radc_cvs import (  # noqa: E402
    CO, RI, WATER, _run, ao_fit, degenerate_ip, errors, independent, reference,
)
from electrolites import adc_population, uadc_cvs, uadc_xas  # noqa: E402
from electrolites.radc_cvs import CVSEE, CVSIP  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def water():
    return reference()


def _check_metric(a):
    """Physical overlap in raw PySCF coordinates, without using _Space."""
    no, nv = a._nocc, a._nvir
    if a.method_type == 'ip':
        one = a.U[:no]
        d = a.U[no:].reshape(nv, no, no, -1)
        g = 2*d - d.swapaxes(1, 2)
    else:
        one = a.U[:no*nv]
        d = a.U[no*nv:].reshape(no, no, nv, nv, -1)
        assert_allclose(d, d.transpose(1, 0, 3, 2, 4), atol=1.e-12, rtol=0.)
        g = d - .5*d.swapaxes(2, 3)
    gram = one.T @ one + d.reshape(-1, len(a.E)).T @ g.reshape(-1, len(a.E))
    assert_allclose(gram, np.eye(len(a.E)), atol=1.e-10, rtol=0.)
    assert not np.delete(a.U, a.configuration_indices, axis=0).any()
    assert a.conv.all() and max(a.residual) < a.tol_residual


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
@pytest.mark.parametrize('corr,both', [(True, True), (False, False), (False, True), (True, False)])
def test_every_root(water, cls, corr, both):
    settings = dict(correlate_core=corr, include_double_core=both)
    a = cls(water, ncvs=1, **settings)
    ref = independent(water, a.method_type, **settings)
    assert a.dimension == len(ref.energy)
    result = _run(a, a.dimension)
    assert max(errors(ref, result).values()) < 1.e-9
    _check_metric(a)
    assert isinstance(a.t2[0], cp.ndarray)
    if not corr:
        assert not a.t2[0][0].any() and not a.t2[0][:, 0].any()
        assert not a.t1[0][0].any()
    if cls is CVSIP:
        assert_allclose(a.one_hole_weights().sum(), 1., atol=2.e-12)
        dyson = a.compute_dyson_mo()
        s = water.get_ovlp()
        assert_allclose(2*np.diag(dyson.T @ s @ dyson), a.P, atol=1.e-11)
    else:
        assert_allclose(a.single_weights().sum(), a._nvir, atol=2.e-12)
        state, = adc_population.solve(a)
        assert state.method == 'CVS-EE-ADC(2)'
        ao = a.transition_density_ao()
        assert_allclose(ao, result.x, atol=1.e-11, rtol=0.)
        assert_allclose(ao[0], state.dm_0k.sum(axis=0).get(), atol=1.e-11, rtol=0.)
        mu = -np.einsum('nij,xji->nx', ao, water.mol.intor('int1e_r', comp=3))
        assert_allclose(a.transition_dipole(), mu, atol=1.e-11, rtol=0.)
        delta = (state.excited - state.ground).get()
        assert_allclose(delta, ref.difference[:, 0], atol=1.e-9, rtol=0.)
        assert_allclose(state.f, a.P[0], atol=1.e-11)


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
@pytest.mark.parametrize('fit', [False, True])
def test_selected_frozen_co(cls, fit):
    mf = reference(CO)
    frozen, core = (0, 9), (1,)
    a = cls(mf.to_gpu(), core_orbitals=core, frozen=frozen)
    if fit:
        a.density_fit(RI)
    ref = independent(mf, a.method_type, core=core, frozen=frozen,
                      eri=ao_fit(mf.mol) if fit else None)
    result = _run(a, a.dimension)
    _check_metric(a)
    assert max(errors(ref, result).values()) < 1.e-8
    assert a.core_orbitals == (1,) and a.ncvs is None
    assert_allclose(a.kernel_gs()[0], ref.mp2, atol=1.e-11)
    assert a._adc_es is a.P is a.E is None


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
def test_reference_fit_independent(water, cls):
    mf = scf.RHF(water.mol).density_fit('cc-pvdz-jkfit').run(conv_tol=1.e-13)
    a = cls(mf, ncvs=1)
    assert a.with_df is None
    initial = _run(a, 4)
    assert max(errors(independent(mf, a.method_type, nroots=4), initial).values()) < 1.e-9
    a.density_fit(RI)
    fitted = _run(a, 4)
    ref = independent(mf, a.method_type, nroots=4, eri=ao_fit(mf.mol))
    assert max(errors(ref, fitted).values()) < 1.e-9
    assert abs(fitted.energy[0]-initial.energy[0]) > 1.e-9
    assert_allclose(a.mo_energy, mf.mo_energy, atol=0., rtol=0.)
    assert mf.with_df.auxbasis == 'cc-pvdz-jkfit'


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
def test_noncontiguous_selection(water, cls):
    # A synthetic set probes two selected holes, including exchanges
    # between distinct selected orbitals and both fixed (ii,aa) pairs.
    kw = dict(include_double_core=True, correlate_core=False)
    a = cls(water, core_orbitals=[2, 0], **kw).density_fit(RI)
    ref = independent(water, a.method_type, core=(0, 2), eri=ao_fit(water.mol), **kw)
    assert a.core_orbitals == (0, 2) and len(ref.energy) == a.dimension
    result = _run(a, a.dimension)
    assert max(errors(ref, result).values()) < 1.e-8
    _check_metric(a)


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
@pytest.mark.parametrize('approx', [False, True])
def test_closed_shell_limit(water, cls, approx):
    a = cls(water, ncvs=1, approx_trans_moments=approx).density_fit(RI)
    ucls = uadc_cvs.CVSIP if cls is CVSIP else uadc_xas.CVSEE
    u = ucls(water.to_uhf(), ncvs=1, approx_trans_moments=approx).density_fit(RI)
    _run(a, 4)
    u.kernel(nroots=len(u.configuration_indices))
    assert_allclose(a.e_corr, u.e_corr, atol=1.e-11)
    # Each IP doublet is represented by both removal spins in UADC.
    # UADC-EE also contains triplets, including interleaved dark roots.
    for e in np.unique(np.round(a.E, 8)):
        i = abs(a.E-e) < 1.e-8
        j = abs(u.E-e) < 1.e-8
        assert j.any()
        assert_allclose(sum(a.P[i]), sum(u.P[j]), atol=1.e-10, rtol=0.)
    if cls is CVSIP:
        assert_allclose(u.P[:2], a.P[0]/2, atol=1.e-10, rtol=0.)
    else:
        assert u.E[0] < a.E[0] and u.P[0] < 1.e-12


def test_degenerate_pair():
    mf = reference(WATER, 'cc-pvdz')
    ref, raw = degenerate_ip(mf)
    a = CVSIP(mf, ncvs=1)
    actual = _run(a, 4)
    _check_metric(a)
    assert max(errors(ref, actual).values()) < 1.e-9
    assert_allclose(sum(a.P[1:3]), raw['orthogonal_pair_strength'], atol=1.e-11, rtol=0.)
    assert_allclose(a.E[1], a.E[2], atol=1.e-11, rtol=0.)
    assert a.truncated_multiplet is False
    with pytest.warns(RuntimeWarning, match='degenerate CVS'):
        a.kernel(nroots=2)
    assert a.truncated_multiplet and len(a.E) == 2


def test_single_component_is_not_an_isolated_state():
    a = CVSEE(reference(CO), ncvs=1)
    with pytest.warns(RuntimeWarning, match='degenerate CVS'):
        a.kernel(nroots=1)
    assert a.truncated_multiplet
    with pytest.raises(ValueError, match='isolated'):
        adc_population.solve(a)
    a.kernel(nroots=2)
    assert not a.truncated_multiplet
    assert_allclose(a.E[0], a.E[1], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('cls', (CVSIP, CVSEE))
def test_absorption_and_spectra(water, cls):
    a = cls(water, ncvs=1)
    _run(a, 3)
    grid = np.linspace(500., 620., 500)
    gamma = .15
    de = grid[:, None] - a.E*HARTREE2EV
    shape = (gamma/np.pi) / (de**2 + gamma**2)
    assert_allclose(a.spectrum(grid, 2*gamma), shape @ a.P, atol=2.e-14)
    if cls is CVSEE:
        p = [a.oscillator_strengths(polarization=d) for d in np.eye(3)]
        assert_allclose(np.mean(p, axis=0), a.P, atol=1.e-13)
        assert_allclose(a.spectrum(grid, 2*gamma, polarization=[0, 0, 2.]),
                        shape @ p[2], atol=2.e-14)
        for bad in ([0, 0, 0], [1, 0], [1, np.inf, 0]):
            with pytest.raises(ValueError, match='polarization'):
                a.oscillator_strengths(polarization=bad)
    for bad in (0., -1., np.inf, [1.]):
        with pytest.raises(ValueError, match='FWHM'):
            a.spectrum(grid, bad)
    with pytest.raises(ValueError, match='grid'):
        a.spectrum([np.nan], .1)


@pytest.mark.parametrize('cls', (CVSIP, CVSEE))
def test_guess_and_energy_only(water, cls, monkeypatch):
    a = cls(water, ncvs=1)
    ref = _run(a, 3)
    guess = a.U.copy()
    a.compute_properties = False
    e, _, p, x = a.kernel(nroots=3, guess=guess)
    assert_allclose(e, ref.energy, atol=2.e-10)
    assert p is x is None
    with pytest.raises(ValueError, match='compute_properties'):
        a.spectrum([500.], 1.)
    # Force the iterative path and check a restart with full coordinates.
    from electrolites import uadc_gpu
    monkeypatch.setattr(uadc_gpu, '_DENSE_LIMIT', 0)
    a.compute_properties = True
    a.approx_trans_moments = True
    e, _, _, _ = a.kernel(nroots=3, guess=guess.T)
    assert_allclose(e, ref.energy, atol=2.e-10)
    _check_metric(a)
    assert a.t1[0] is None
    zero = np.zeros(len(guess))
    zero[len(a._space.singles)] = 1.
    with pytest.raises(ValueError, match='independent'):
        a.kernel(guess=zero)
    assert a.E is a._adc_es is None


@pytest.mark.parametrize('cls', (CVSIP, CVSEE))
def test_one_pair_and_strict_integrals(water, cls, monkeypatch):
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)).run()
    s = cls(mf, ncvs=1, include_double_core=False)
    assert s.dimension == 1
    _run(s, 1)
    _check_metric(s)
    monkeypatch.setenv('FASTMP2_HOST', '1')
    a = cls(water, ncvs=1)
    with pytest.raises(RuntimeError, match='FASTMP2_HOST'):
        a.kernel()
    _run(a.density_fit(RI), 3)
    a.density_fit()
    assert a.E is a.U is a.X is None
