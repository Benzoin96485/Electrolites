"""Finite-field helicities, numerical plane waves and ORCA 7 comparisons."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from benchmarks.mcd import CASES, build_reference, calculate, compare
from electrolites import mcd, qdpt, soc_td

MU = nist.BOHR_MAGNETON/nist.HARTREE2J


def doublet():
    # Two Cartesian bright levels with an orbital Zeeman splitting.
    r = np.zeros((3, 3, 3))
    r[0, 0, 1] = r[0, 1, 0] = r[1, 0, 2] = r[1, 2, 0] = 1
    z = np.zeros_like(r, complex)
    z[2, 1, 2], z[2, 2, 1] = -1j, 1j
    return mcd.Model([0., .2, .2], r, .2j*(np.triu(r)-np.tril(r)), z)


def test_zeeman_doublet():
    m = doublet()
    grid = np.linspace(5., 6., 3001)
    spectra = {}
    for b in (5., -5.):
        o = mcd.analyze(m, b, direction=[0., 0., 3.])
        de = .2+np.array([[-1, 1]])*abs(b)*MU
        np.testing.assert_allclose(o['energy'], de, atol=1e-15)
        for gauge, f in [('length', de), ('velocity', .04/de)]:
            np.testing.assert_allclose(o['f_'+gauge], f, atol=1e-15)
            np.testing.assert_allclose(o['df_'+gauge], f*[[-1, 1]]*np.sign(b), atol=1e-15)
        spectra[b] = mcd.spectrum(o, grid, fwhm_ev=.015)
        np.testing.assert_allclose(np.trapezoid(spectra[b]['mcd'], grid), 2*b*MU, atol=1e-15)
        np.testing.assert_allclose(np.trapezoid(spectra[b]['absorption'], grid), .4)
    np.testing.assert_allclose(spectra[5]['mcd'], -spectra[-5]['mcd'], atol=1e-13)
    assert max(abs(spectra[5]['mcd'])) > .1
    for points in (6, 14, 26, 50):
        powder = mcd.analyze(m, 0., angular_points=points)
        np.testing.assert_allclose(powder['weights'] @ powder['f_length'], .2*2/3)
        assert not powder['df_length'].any()


def test_polarizations_and_thermodynamics():
    rng = np.random.default_rng(73)
    a = rng.normal(size=(2, 3, 4, 4))+1j*rng.normal(size=(2, 3, 4, 4))
    p, z = a+a.conj().swapaxes(-2, -1)
    e = np.array([0., .00003, .04, .18])
    model = mcd.Model(e, p, p, z)
    d = np.array([1., 2., 2.])/3
    x = np.array([0., -1., 1.])/np.sqrt(2.)
    y = np.cross(d, x)
    b, t = 2.7, 13.
    out = mcd.analyze(model, b, temperature=t, direction=d)
    lev, v = np.linalg.eigh(np.diag(e)+MU*b*np.einsum('a,aij->ij', d, z))
    w = np.exp(-(lev-lev.min())*nist.HARTREE2J/(nist.BOLTZMANN*t))
    w /= w.sum()
    np.testing.assert_allclose(out['populations'][0], w)
    i, j = out['initial'], out['final']
    assert list(i) == [0, 0, 0, 1, 1]
    for sign in (-1., 1.):
        pol = (x-sign*1j*y)/np.sqrt(2.)
        op = v.conj().T @ np.einsum('a,aij->ij', pol, p) @ v
        target = 2*w[i]*abs(op[i, j])**2/(lev[j]-lev[i])
        np.testing.assert_allclose((out['f_velocity']+sign*out['df_velocity'])[0],
                                   target, rtol=1e-10)
    eq = model.magnetic_response(t, b*d)
    np.testing.assert_allclose(eq.levels_eh, lev)
    step = 1e-3
    for k, delta in enumerate(step*np.eye(3)):
        pos, neg = [model.magnetic_response(t, b*d+s*delta) for s in (1, -1)]
        moment = (neg.free_energy_eh-pos.free_energy_eh)/(2*step*MU)
        np.testing.assert_allclose(moment, eq.moment_mu_b[k], atol=1e-7)
        chi = (pos.moment_mu_b-neg.moment_mu_b)/(2*step)*(.1*nist.AVOGADRO*nist.BOHR_MAGNETON)
        np.testing.assert_allclose(chi, eq.susceptibility_cm3_mol[:, k], atol=1e-7)


@pytest.fixture(scope='module')
def hydrogen():
    mol = gto.M(atom='H 0 0 0; H .74 0 .04; H -.2 1.77 .23; H .52 1.87 .57',
                basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


@pytest.mark.parametrize('source', ['tda', 'rpa', 'cas'])
def test_plane_wave_by_real_space_quadrature(hydrogen, source):
    # Independent integration of exp(-ik.r) p between arbitrary complex
    # superpositions, including reference, singlet and triplet components.
    mf = hydrogen
    if source == 'cas':
        r = qdpt.casci(mf, 4, 4, {0: 3, 1: 2})
        model = mcd.from_cas(r)

        def project(ao):
            return r.one_body(r.active.T @ ao @ r.active)
    else:
        channels, _ = soc_td._solve_channels(mf, 2, source == 'tda', 'dense', 1e-9, 200, None)
        model = mcd.from_td(*channels)
        v = soc_td.mix(*channels).vectors
        _, s, _, _ = soc_td._read(channels[0], 2, 2, np)
        _, t, _, _ = soc_td._read(channels[1], 2, 2, np)
        minus = np.sqrt(2.)*np.stack([x-y for x, y in channels[0].xy])

        def project(ao):
            op = mf.mo_coeff.T @ ao @ mf.mo_coeff
            # Apply the Hermitian one-body transformation to both parts.
            re = soc_td._one_body(s, t, minus, 1j*op.real, np)
            im = soc_td._one_body(s, t, minus, 1j*op.imag, np)
            return v.conj().T @ (im-1j*re) @ v

    rng = np.random.default_rng(42)
    n = len(model.energies)
    u, _ = np.linalg.qr(rng.normal(size=(n, n))+1j*rng.normal(size=(n, n)))
    d = np.array([2., -2., 1.])/3.
    a, b = np.array([0, 2]), np.array([1, 4])
    gap = np.array([[.18, 1.3]])
    got = model._wave(u[None], d[None], gap, gap > 0, a, b)
    grid = dft.gen_grid.Grids(mf.mol).set(level=6, prune=None).build()
    ao = dft.numint.eval_ao(mf.mol, grid.coords, deriv=1)
    for idx, (i, j) in enumerate(zip(a, b)):
        w = grid.weights*np.exp(-1j*nist.ALPHA*gap[0, idx]*(grid.coords @ d))
        p = -1j*((ao[0].T*w) @ ao[1:])
        mat = project((p-p.transpose(0, 2, 1))*.5)
        expected = -np.cross(d, (u.conj().T @ mat @ u)[:, i, j])
        np.testing.assert_allclose(got[0, idx], expected, rtol=0, atol=2e-9)


def test_chiral_zero_field_subtraction_and_reversal():
    case = CASES['peroxide-rhf-tda']
    model = calculate(build_reference(case), case, convention='singles')
    grid = np.linspace(4., 16., 600)
    curves = {}
    for b in (0., 5., -5.):
        result = mcd.analyze(model, b, semiclassical=True)
        curves[b] = mcd.spectrum(result, grid, gauge='semiclassical')
    assert np.max(abs(curves[0]['cd'])) > 1e-4
    assert not curves[0]['mcd'].any()
    for b in (5., -5.):
        np.testing.assert_allclose(curves[b]['natural_cd'], curves[0]['cd'], atol=1e-14)
        np.testing.assert_allclose(curves[b]['mcd'], curves[b]['cd']-curves[0]['cd'], atol=1e-14)
    # The field-even change in natural CD is second order in B.
    assert np.max(abs(curves[5]['mcd']+curves[-5]['mcd'])) < 1e-7
    assert np.max(abs(curves[5]['mcd'])) > 1e-6


def test_phase_and_degenerate_manifolds():
    m = doublet()
    u = np.eye(3, dtype=complex)
    u[1:, 1:] = np.array([[1, 1j], [1j, 1]])/np.sqrt(2.)
    ops = [u.conj().T @ op @ u for op in (m.dipole, m.momentum, m.zeeman)]
    grid = np.linspace(5.3, 5.6, 125)
    for b in (0., 5.):
        a, bspec = [mcd.spectrum(mcd.analyze(model, b), grid)
                    for model in (m, mcd.Model(m.energies, *ops))]
        for key in ('absorption', 'mcd'):
            np.testing.assert_allclose(a[key], bspec[key], atol=1e-13)


@pytest.mark.parametrize('name', ['h2o-rhf-tda', 'h2o-rhf-rpa', 'hf-rhf-tda', 'h2cn-low'])
def test_orca_tables_and_mapspc(name):
    case = CASES[name]
    rows = compare(calculate(build_reference(case), case), case)
    for row in rows:
        for gauge in ('length', 'velocity'):
            assert row['errors']['df_'+gauge] < 1e-9
            assert row['errors']['f_'+gauge] < 2e-6
        assert row['errors']['df_semiclassical'] < (1e-10 if name == 'h2cn-low' else 1e-9)
        if 'map_errors' in row:
            assert max(row['map_errors'].values()) < 5e-5


def test_response_conventions():
    case = CASES['h2co-rhf-rpa']
    mf = build_reference(case)
    channels, _ = soc_td._solve_channels(mf, 4, False, 'dense', 1e-9, 200, None)
    singles = mcd.from_td(*channels)
    compat = mcd.from_td(*channels, convention='orca7')
    np.testing.assert_allclose(singles.energies, compat.energies, atol=1e-13)
    # Both models retain the same SOC and spin-free reference transitions.
    u = soc_td.mix(*channels).vectors
    for key in ('dipole', 'momentum', 'zeeman'):
        diff = u @ (getattr(compat, key)-getattr(singles, key)) @ u.conj().T
        np.testing.assert_allclose(diff[:, 0], 0., atol=1e-13)
        assert np.linalg.norm(diff[:, 1:, 1:]) > .01
    assert compare(singles, case)[0]['errors']['df_velocity'] > 1e-6
    assert compare(compat, case)[0]['errors']['df_velocity'] < 1e-9
    with pytest.raises(ValueError, match='convention'):
        mcd.from_td(*channels, convention='unknown')


@pytest.mark.parametrize('options', [
    dict(temperature=0), dict(temperature=np.nan), dict(angular_points=7),
    dict(ninitial=2), dict(ninitial=0), dict(ninitial=4), dict(direction=[0, 0, 0]),
    dict(direction=[1., 0.]), dict(direction=[np.inf, 1, 0]), dict(semiclassical=True),
])
def test_invalid_field_request(options):
    with pytest.raises(ValueError):
        mcd.analyze(doublet(), 0., **options)


def test_invalid_model_and_grid():
    m = doublet()
    with pytest.raises(ValueError):
        mcd.Model([0., 2., 1.], m.dipole, m.momentum, m.zeeman)
    with pytest.raises(ValueError):
        mcd.Model(m.energies, m.dipole, m.momentum, 1j*m.zeeman)
    with pytest.raises(ValueError):
        mcd.analyze(m, np.inf)
    out = mcd.analyze(m, 5.)
    with pytest.raises(ValueError):
        mcd.spectrum(out, [1., np.nan])
    with pytest.raises(ValueError):
        mcd.spectrum(out, [1.], gauge='semiclassical')
    with pytest.raises(ValueError):
        mcd.spectrum(out, [1.], fwhm_ev=-.01)
