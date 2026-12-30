"""GPU correlation fitting against independent real molecule controls."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, scf

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.adc_df import (  # noqa: E402
    CH2, JK, KINDS, RI, WATER, ao_fit, fitted_reference, independent,
    independent_errors, reference, restricted_errors, restricted_reference, transition_error,
)
from electrolites import _adc_df, dfuccsd  # noqa: E402
from electrolites.adc_gpu import RADC, UADC  # noqa: E402
from electrolites.uadc_cvs import CVSIP  # noqa: E402
from electrolites.uadc_population import solve  # noqa: E402
from electrolites.uadc_xas import CVSEE  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def nh2():
    return reference()


@pytest.fixture(scope='module')
def water():
    return scf.RHF(gto.M(atom=WATER, basis='sto-3g', verbose=0)).run(conv_tol=1.e-12)


def run(solver, nroots=3):
    solver.conv_tol, solver.tol_residual = 1.e-12, 1.e-9
    solver.max_space, solver.max_cycle = 64, 150
    result = solver.kernel(nroots=nroots)
    assert bool(solver._adc_es.conv.all())
    return result


@pytest.mark.parametrize('restricted', (False, True))
def test_device_blocks_and_sliced_ladders(nh2, water, restricted, monkeypatch):
    # Frozen NH2 gives the ambiguous (3,3,3) packed OVvv of CPU PySCF 2.13.
    solver = (RADC(water, frozen=1) if restricted else UADC(nh2, frozen=1)).density_fit(RI)
    eri = ao_fit(solver.mol)
    blocks = _adc_df.build(solver)
    assert blocks.naux == solver.with_df.auxmol.nao
    assert blocks.vvvv is blocks.vvvv_p is blocks.vVvV_p is blocks.VVVV_p is None
    coeff = (solver.mo_coeff,) if restricted else solver.mo_coeff
    occ = (solver._nocc,) if restricted else solver._nocc
    # Force one row per ladder slab after the MO transform.
    monkeypatch.setattr(dfuccsd, '_avail', lambda: 1)
    rng = np.random.default_rng(257)
    for p, q in product(range(len(coeff)), repeat=2):
        (o, v), (s, t) = [('OV' if x else 'ov') for x in (p, q)]
        c, d = coeff[p], coeff[q]
        i, j = occ[p], occ[q]
        g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, c, c, d, d, optimize=True)
        parts = {o+v+s+s: g[:i, i:, :j, :j], o+v+t+s: g[:i, i:, j:, :j],
                 o+o+t+t: g[:i, :i, j:, j:]}
        if p <= q:
            parts[o+o+s+s] = g[:i, :i, :j, :j]
        for name, expected in parts.items():
            x = getattr(blocks, name)
            assert isinstance(x, cp.ndarray) and x.flags.c_contiguous
            assert_allclose(x.get(), expected, atol=2.e-11, rtol=0.)
        assert getattr(blocks, o+v+t+t) is None
        ov, vv = getattr(blocks, 'L'+o+v), getattr(blocks, 'L'+t+t)
        rows = [_adc_df.get_ovvv_df(solver, ov, vv, start, 2) for start in range(0, i, 2)]
        assert_allclose(cp.concatenate(rows).get(), g[:i, i:, j:, j:], atol=2.e-11, rtol=0.)
        tau = rng.normal(size=(i, j, c.shape[1]-i, d.shape[1]-j))
        if not restricted and p == q:
            tau -= tau.swapaxes(0, 1).copy()
            tau -= tau.swapaxes(2, 3).copy()
        ladder = vv if restricted else (getattr(blocks, 'L'+v+v), vv)
        actual = _adc_df.contract_ladder(solver, cp.asarray(tau), ladder)
        expected = np.einsum('ijef,aebf->ijab', tau, g[i:, i:, j:, j:])
        assert_allclose(actual.get(), expected, atol=2.e-11, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('triplet', [False, True])
def test_open_shell_full(nh2, kind, triplet, monkeypatch):
    mf, frozen = (reference(CH2, 2), ([0], [0, 1, 6])) if triplet else (nh2, ([0], [0]))
    expected = independent(mf, ao_fit(mf.mol), kind, frozen)
    solver = UADC(mf, frozen=frozen, method_type=kind, compute_properties=True).density_fit(RI)
    monkeypatch.setattr(dfuccsd, '_oblk', lambda *args: 1)
    run(solver)
    assert all(isinstance(t, cp.ndarray) for t in solver.t2[0])
    assert max(independent_errors(expected, solver).values()) < 1.e-9
    state, = solve(solver)
    if kind == 'ee':
        assert_allclose(state.difference.get(), expected.difference[:, 0], atol=2.e-10, rtol=0.)
        assert_allclose(state.f, expected.f[0], atol=1.e-10, rtol=0.)
    else:
        assert_allclose(state.pole_strength, expected.p[0], atol=1.e-10, rtol=0.)
        dyson = solver.compute_dyson_mo()
        overlap = mf.mol.intor_symmetric('int1e_ovlp')
        assert_allclose(sum(np.diag(x.T @ overlap @ x) for x in dyson),
                        expected.p, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('approx', (False, True))
def test_restricted_full_and_approx(water, kind, approx, monkeypatch):
    host = fitted_reference(water, ao_fit(water.mol))
    ref, sigma = restricted_reference(host, kind, 1, approximate=approx)
    solver = RADC(water, frozen=1, method_type=kind, compute_properties=True,
                  approx_trans_moments=True if approx else None).density_fit(RI)
    monkeypatch.setattr(dfuccsd, '_oblk', lambda *args: 1)
    e, u, p, x = run(solver)
    assert max(restricted_errors(ref, solver, sigma).values()) < 1.e-8
    assert isinstance(solver.t2[0], cp.ndarray)
    if kind == 'ee':
        with pytest.raises(ValueError, match='IP or EA'):
            solver.compute_dyson_mo()
        mu = np.einsum('xqp,nqp->nx', solver.dip_mom, x)
        assert_allclose(4./3 * e * (mu**2).sum(1), p, atol=1.e-12)
        assert (solver.t2[1] is None) == approx
        if not approx:
            from electrolites import adc_population
            state, = adc_population.solve(solver)
            assert_allclose(state.f, p[0], atol=1.e-11)
    else:
        assert_allclose(2.*(x*x).sum(0), p, atol=1.e-12)
        dyson = solver.compute_dyson_mo()
        assert transition_error(ref.compute_dyson_mo(), dyson) < 1.e-8
        overlap = water.mol.intor_symmetric('int1e_ovlp')
        assert_allclose(2*np.diag(dyson.T @ overlap @ dyson), p, atol=1.e-11, rtol=0.)
    if not approx:
        assert_allclose(solver.kernel_gs()[0], ref.e_corr, atol=1.e-11, rtol=0.)
        assert solver._adc_es is None


@pytest.mark.parametrize('cls,options', [
    (CVSIP, {}), (CVSEE, {}), (CVSEE, dict(correlate_core=True, include_double_core=True)),
])
def test_cvs_selection_and_populations(nh2, cls, options):
    from electrolites.uadc_tracking import UADCTracker

    core, frozen = ([1], [1]), ([0], [0, 6])
    a = cls(nh2, core_orbitals=core, frozen=frozen, **options).density_fit(RI)
    run(a)
    ref = independent(nh2, ao_fit(nh2.mol), a.method_type, frozen, core=core, **options)
    assert max(independent_errors(ref, a).values()) < 1.e-9
    assert not np.delete(a.U, a.configuration_indices, axis=0).any()
    tracker = UADCTracker()
    assert tracker.update(a).accepted and tracker.update(a).index == 0
    state, = solve(a)
    if cls is CVSEE:
        assert_allclose(state.difference.get(), ref.difference[:, 0], atol=1.e-10, rtol=0.)
        isotropic = np.mean([a.oscillator_strengths(polarization=d) for d in np.eye(3)], axis=0)
        assert_allclose(isotropic, ref.f, atol=1.e-10, rtol=0.)
    else:
        assert_allclose(state.pole_strength, ref.p[0], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
def test_single_occupied_virtual_and_spin_pairs(kind):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    u = UADC(mf.to_uhf(), method_type=kind, compute_properties=True).density_fit()
    r = RADC(mf, method_type=kind, compute_properties=True).density_fit()
    run(u, 2)
    e, _, p, _ = run(r, 1)
    assert_allclose(u.e_corr, r.e_corr, atol=1.e-12, rtol=0.)
    if kind == 'ee':
        assert_allclose(u.E[1], e[0], atol=1.e-10, rtol=0.)
        assert_allclose(u.P, [0., p[0]], atol=1.e-10, rtol=0.)
    else:
        assert_allclose(u.E, e[0], atol=1.e-10, rtol=0.)
        assert_allclose(u.P, p[0]/2, atol=1.e-10, rtol=0.)


def test_change_to_fit_after_energy_only(water):
    solver = RADC(water)
    run(solver)
    assert solver.t2[1] is None
    solver.compute_properties = True
    solver.density_fit(RI)
    assert solver._adc_es is solver.t2 is None
    run(solver)
    assert solver.t2[1] is not None and solver.approx_trans_moments is None
    ref, sigma = restricted_reference(fitted_reference(water, ao_fit(water.mol)), 'ee', None)
    assert max(restricted_errors(ref, solver, sigma).values()) < 1.e-8


def test_complete_auxiliary_space_on_device():
    mol = gto.M(atom='He 0 0 0', basis=[[0, [2., 1.]], [0, [.4, 1.]]], verbose=0)
    aux = [[0, [4., 1.]], [0, [2.4, 1.]], [0, [.8, 1.]]]
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    for kind in KINDS:
        solver = RADC(mf, method_type=kind, compute_properties=True)
        e0, _, p0, _ = run(solver, 1)
        corr = solver.e_corr
        e, _, p, _ = run(solver.density_fit(aux), 1)
        assert_allclose(solver.e_corr, corr, atol=1.e-12, rtol=0.)
        assert_allclose(e, e0, atol=1.e-11, rtol=0.)
        assert_allclose(p, p0, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('kind', ('ee', 'ea'))
def test_unrestricted_approx_and_energy_only(nh2, kind):
    from benchmarks.uadc import cpu

    host = cpu(nh2, kind, (1, 1), approximate=True).density_fit(auxbasis=RI)
    e0, _, p0, x0 = host.kernel(nroots=3)
    gpu = UADC(nh2, method_type=kind, frozen=1, approx_trans_moments=True,
               compute_properties=True).density_fit(RI)
    e, _, p, x = run(gpu)
    assert_allclose(e, e0, atol=1.e-10, rtol=0.)
    assert_allclose(p, p0, atol=1.e-8, rtol=0.)
    if kind == 'ee':
        x, x0 = (np.stack(t, axis=1) for t in (x, x0))
    assert transition_error(x0, x, ee=kind == 'ee') < 2.e-7
    gpu.compute_properties = False
    only, _, p, x = run(gpu)
    assert p is x is None
    assert_allclose(only, e, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('cls', (UADC, RADC))
def test_fitted_scf_is_independent(nh2, water, cls):
    mf = (scf.UHF(nh2.mol) if cls is UADC else scf.RHF(water.mol))
    mf = mf.density_fit(JK).run(conv_tol=1.e-12)
    solver = cls(mf.to_gpu(), method_type='ip', compute_properties=True)
    ref = cls(mf.undo_df(), method_type='ip', compute_properties=True)
    exact, _, poles, _ = run(ref)
    default, _, default_p, _ = run(solver)
    assert solver.with_df is None
    assert_allclose(default, exact, atol=1.e-11, rtol=0.)
    assert_allclose(default_p, poles, atol=1.e-10, rtol=0.)
    assert solver.density_fit(RI) is solver and solver._adc_es is None
    fitted, _, _, _ = run(solver)
    assert solver.with_df.auxbasis == RI and mf.with_df.auxbasis == JK
    assert np.max(abs(exact-fitted)) > 1.e-6
    assert solver.scf_energy == mf.e_tot
    if cls is UADC:
        expected = independent(mf, ao_fit(mf.mol), 'ip')
        assert max(independent_errors(expected, solver).values()) < 1.e-9
        assert_allclose(solve(solver)[0].pole_strength, expected.p[0], atol=1.e-11)
    else:
        host = fitted_reference(mf, ao_fit(mf.mol))
        expected, sigma = restricted_reference(host, 'ip', None)
        assert max(restricted_errors(expected, solver, sigma).values()) < 1.e-8


def test_short_ip_omits_vv(nh2, monkeypatch):
    from electrolites.dfmp2_grad import _RI

    expected = independent(nh2, ao_fit(nh2.mol), 'ip', approximate=True)
    original = _RI.raw
    sizes = []

    def raw(self, left, right):
        sizes.append((left.shape[1], right.shape[1]))
        return original(self, left, right)

    monkeypatch.setattr(_RI, 'raw', raw)
    solver = UADC(nh2, method_type='ip', compute_properties=True,
                  approx_trans_moments=True).density_fit(RI)
    e, _, _, _ = run(solver)
    assert max(independent_errors(expected, solver).values()) < 1.e-9
    solver.compute_properties = False
    e0, _, p, x = run(solver)
    assert p is x is None
    assert_allclose(e, e0, atol=1.e-11, rtol=0.)
    assert sizes == [(5, 7), (4, 7)] * 2


def test_uhf_and_rhf_no_host_or_conventional_fallback(nh2, water, monkeypatch):
    from pyscf.adc import dfadc, radc_ao2mo, uadc_ao2mo
    from electrolites import fastmp2

    def forbidden(*args, **kwargs):
        raise AssertionError('attempted conventional or CPU ADC path')

    refs = [(UADC, nh2.to_gpu()), (RADC, water.to_gpu())]
    monkeypatch.setattr(fastmp2, 'get_int4c2e_ovpq', forbidden)
    monkeypatch.setattr(df.incore, 'aux_e2', forbidden)
    for module in (radc_ao2mo, uadc_ao2mo):
        for name in ('transform_integrals_incore', 'transform_integrals_outcore',
                     'transform_integrals_df'):
            monkeypatch.setattr(module, name, forbidden)
    for name in ('get_ovvv_df', 'get_ovvv_spin_df', 'get_vvvv_df', 'get_vVvV_df'):
        monkeypatch.setattr(dfadc, name, forbidden)
    for cls, mf in refs:
        solver = cls(mf, frozen=1, compute_properties=True).density_fit(RI)
        run(solver)
        assert solver.t2[1] is not None
        with pytest.raises(NotImplementedError, match='device'):
            solver.kernel(eris=object())
        assert solver._adc_es is None
    with monkeypatch.context() as patch:
        patch.setattr(dfuccsd, '_avail', lambda: 1)
        for cls, mf in refs:
            with pytest.raises(MemoryError, match='DF-ADC'):
                cls(mf).density_fit(RI).kernel()


def test_metric_reduction(nh2, monkeypatch):
    """Duplicate an auxiliary s function to check the GPU metric eigenspace."""
    from gpu4pyscf.df import df as gdf

    basis = [[0, [1., 1.]], [0, [1., 1.]], [1, [.7, 1.]]]
    aux = df.make_auxmol(nh2.mol, basis)
    t = df.incore.aux_e2(nh2.mol, aux, aosym='s1').reshape(-1, aux.nao)
    w, v = np.linalg.eigh(aux.intor_symmetric('int2c2e'))
    kept = w > gdf.LINEAR_DEP_THR
    x = t @ v[:, kept]
    eri = ((x / w[kept]) @ x.T).reshape((nh2.mol.nao,)*4)
    expected = independent(nh2, eri, 'ee')

    def singular(*args):
        raise RuntimeError('singular metric')

    monkeypatch.setattr(gdf, 'cholesky', singular)
    solver = UADC(nh2, compute_properties=True).density_fit(basis)
    rank = _adc_df.build(solver).naux
    assert rank == kept.sum() < aux.nao
    run(solver)
    assert max(independent_errors(expected, solver).values()) < 1.e-9
    monkeypatch.setattr(gdf, 'LINEAR_DEP_THR', 1.e10)
    with pytest.raises(ArithmeticError, match='rank'):
        solver.kernel()
